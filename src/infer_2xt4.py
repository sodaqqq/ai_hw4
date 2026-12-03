"""2xT4-friendly batched inference runner for Gemma-3-4B / MamayLM-4B (and open teachers).

Supports:
- Data-parallel 2xT4 execution (2 independent worker processes, 1 replica per T4 GPU)
  with 4-bit NF4 + fp32 compute (`--precision nf4_fp32`), avoiding Gemma-3 fp16 NaN overflows on T4.
- Full-precision sharded execution across 2xT4 (`--precision fp32_sharded`) with zero quantization loss.
- Optional PEFT LoRA adapter (`--adapter-path`) for fine-tuned evaluation and test inference.
- All prompting strategies in src/prompts.py, Tool-Use sandbox execution, and Self-Consistency (Maj@k).
"""

from __future__ import annotations

import argparse
import gc
import json
import multiprocessing as mp
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.metrics import evaluate_predictions
from src.normalize import extract_answer_from_text, normalize_answer
from src.prompts import FewShotBank, STRATEGIES, build_prompt
from src.sandbox import execute_model_response


def _default_max_new_tokens(strategy: str) -> int:
    if strategy == "zero_shot":
        return 48
    if strategy in ("tool_use", "tool_use_fewshot"):
        return 320
    return 384


def _load_model_and_tokenizer(
    model_id: str,
    precision: str,
    attn_impl: str,
    adapter_path: str | None = None,
    gpu_local_idx: int = 0,
):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    tokenizer = AutoTokenizer.from_pretrained(model_id, token=hf_token)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Choose appropriate Auto/Gemma3 class
    model_cls = AutoModelForCausalLM
    if "gemma-3" in model_id.lower() or "gemma3" in model_id.lower() or "mamaylm" in model_id.lower():
        try:
            from transformers import Gemma3ForConditionalGeneration

            model_cls = Gemma3ForConditionalGeneration
        except ImportError:
            model_cls = AutoModelForCausalLM

    load_kwargs: dict[str, Any] = {
        "token": hf_token,
        "attn_implementation": attn_impl,
    }

    if precision == "nf4_fp32":
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float32,
        )
        load_kwargs["device_map"] = {"": gpu_local_idx}
        load_kwargs["torch_dtype"] = torch.float32
    elif precision == "nf4_fp16":
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        load_kwargs["device_map"] = {"": gpu_local_idx}
        load_kwargs["torch_dtype"] = torch.float16
    elif precision == "fp32_sharded":
        load_kwargs["device_map"] = "balanced"
        load_kwargs["torch_dtype"] = torch.float32
    elif precision == "bf16":
        load_kwargs["device_map"] = {"": gpu_local_idx}
        load_kwargs["torch_dtype"] = torch.bfloat16
    else:
        raise ValueError(f"Unsupported precision: {precision}")

    model = model_cls.from_pretrained(model_id, **load_kwargs)

    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path, token=hf_token)

    model.eval()
    return model, tokenizer


def _get_eos_token_ids(tokenizer) -> list[int]:
    eos_ids: list[int] = []
    if isinstance(tokenizer.eos_token_id, list):
        eos_ids.extend(tokenizer.eos_token_id)
    elif tokenizer.eos_token_id is not None:
        eos_ids.append(int(tokenizer.eos_token_id))
    for tok in ("<end_of_turn>", "<|im_end|>", "<|eot_id|>"):
        tid = tokenizer.convert_tokens_to_ids(tok)
        if isinstance(tid, int) and tid >= 0 and tid != tokenizer.unk_token_id and tid not in eos_ids:
            eos_ids.append(tid)
    return eos_ids


def _format_chat_prompt(tokenizer, messages: list[dict[str, str]]) -> str:
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


def _select_majority_answer(
    samples: list[dict[str, Any]],
    is_tool_strategy: bool,
) -> tuple[str | None, bool]:
    """Aggregate k candidate samples via majority vote (preferring valid tool executions)."""
    if is_tool_strategy:
        valid_tool = [s["answer"] for s in samples if s["exec_ok"] and s["answer"] is not None]
        if valid_tool:
            counts = Counter(valid_tool)
            max_votes = max(counts.values())
            # Tie-break in favor of earliest valid sample (index 0 is greedy)
            for ans in valid_tool:
                if counts[ans] == max_votes:
                    return ans, True
        # Fallback to text extraction if no code ran cleanly
        fallback = [s["fallback_answer"] for s in samples if s["fallback_answer"] is not None]
        if fallback:
            counts = Counter(fallback)
            max_votes = max(counts.values())
            for ans in fallback:
                if counts[ans] == max_votes:
                    return ans, False
        return None, False

    valid_text = [s["answer"] for s in samples if s["answer"] is not None]
    if not valid_text:
        return None, False
    counts = Counter(valid_text)
    max_votes = max(counts.values())
    for ans in valid_text:
        if counts[ans] == max_votes:
            return ans, False
    return None, False


def _generate_batch(
    model,
    tokenizer,
    prompts: list[str],
    eos_ids: list[int],
    max_new_tokens: int,
    do_sample: bool,
    temperature: float,
    top_p: float,
    num_return_sequences: int = 1,
) -> tuple[list[list[str]], int]:
    """Generate responses for a batch of prompts; returns (per_prompt_texts, total_new_tokens)."""
    import torch

    inputs = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=2048,
    )
    target_device = next(model.parameters()).device
    inputs = {k: v.to(target_device) for k, v in inputs.items()}
    prompt_len = inputs["input_ids"].shape[1]

    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "eos_token_id": eos_ids,
        "pad_token_id": tokenizer.pad_token_id,
        "use_cache": True,
    }
    if do_sample:
        gen_kwargs.update(
            {
                "do_sample": True,
                "temperature": temperature,
                "top_p": top_p,
                "num_return_sequences": num_return_sequences,
            }
        )
    else:
        gen_kwargs["do_sample"] = False

    with torch.inference_mode():
        outputs = model.generate(**inputs, **gen_kwargs)

    gen_tokens = outputs[:, prompt_len:]
    total_new_tokens = int((gen_tokens != tokenizer.pad_token_id).sum().item())
    decoded = tokenizer.batch_decode(gen_tokens, skip_special_tokens=True)

    grouped: list[list[str]] = []
    for i in range(len(prompts)):
        grouped.append(decoded[i * num_return_sequences : (i + 1) * num_return_sequences])
    return grouped, total_new_tokens


def _worker_main(
    worker_id: int,
    gpu_id: int | None,
    items: list[dict[str, Any]],
    cfg: dict[str, Any],
    out_shard_path: str,
) -> None:
    if gpu_id is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    import torch

    t0 = time.time()
    torch.manual_seed(cfg["seed"] + worker_id)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg["seed"] + worker_id)

    print(
        f"[Worker {worker_id} | CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', 'all')}] "
        f"Loading {cfg['model_id']} ({cfg['precision']}, attn={cfg['attn_impl']}) for {len(items)} items...",
        flush=True,
    )
    model, tokenizer = _load_model_and_tokenizer(
        model_id=cfg["model_id"],
        precision=cfg["precision"],
        attn_impl=cfg["attn_impl"],
        adapter_path=cfg["adapter_path"],
        gpu_local_idx=0,
    )
    eos_ids = _get_eos_token_ids(tokenizer)
    load_sec = time.time() - t0
    print(f"[Worker {worker_id}] Model loaded in {load_sec:.1f}s.", flush=True)

    # Format chat prompts and sort by length to minimize left-padding waste
    formatted = []
    for it in items:
        prompt_str = _format_chat_prompt(tokenizer, it["messages"])
        formatted.append((len(prompt_str), it, prompt_str))
    formatted.sort(key=lambda x: x[0])

    is_tool = cfg["strategy"] in ("tool_use", "tool_use_fewshot")
    n_samples = cfg["n_samples"]
    batch_size = cfg["batch_size"]
    sample_batch_size = max(1, batch_size // max(1, n_samples - 1)) if n_samples > 1 else batch_size

    gen_t0 = time.time()
    total_tokens = 0
    results: list[dict[str, Any]] = []

    for start in range(0, len(formatted), batch_size):
        chunk = formatted[start : start + batch_size]
        chunk_prompts = [x[2] for x in chunk]

        # Pass 1: Greedy sample (always sample #0)
        greedy_texts, toks = _generate_batch(
            model=model,
            tokenizer=tokenizer,
            prompts=chunk_prompts,
            eos_ids=eos_ids,
            max_new_tokens=cfg["max_new_tokens"],
            do_sample=False,
            temperature=0.0,
            top_p=1.0,
            num_return_sequences=1,
        )
        total_tokens += toks

        # Pass 2 (optional): n_samples - 1 sampled completions for Self-Consistency
        extra_texts: list[list[str]] = [[] for _ in chunk]
        if n_samples > 1:
            n_extra = n_samples - 1
            for sub_start in range(0, len(chunk_prompts), sample_batch_size):
                sub_prompts = chunk_prompts[sub_start : sub_start + sample_batch_size]
                sub_texts, sub_toks = _generate_batch(
                    model=model,
                    tokenizer=tokenizer,
                    prompts=sub_prompts,
                    eos_ids=eos_ids,
                    max_new_tokens=cfg["max_new_tokens"],
                    do_sample=True,
                    temperature=cfg["temperature"],
                    top_p=cfg["top_p"],
                    num_return_sequences=n_extra,
                )
                total_tokens += sub_toks
                for j, txts in enumerate(sub_texts):
                    extra_texts[sub_start + j] = txts

        # Post-process & execute Python code if tool strategy
        for idx_in_chunk, (_, item, _) in enumerate(chunk):
            raw_list = greedy_texts[idx_in_chunk] + extra_texts[idx_in_chunk]
            parsed_samples = []
            for raw_txt in raw_list:
                if is_tool:
                    ex_res = execute_model_response(raw_txt, timeout_seconds=2)
                    fb = extract_answer_from_text(raw_txt)
                    parsed_samples.append(
                        {
                            "text": raw_txt,
                            "answer": ex_res.answer,
                            "exec_ok": ex_res.ok,
                            "exec_error": ex_res.error,
                            "fallback_answer": fb,
                        }
                    )
                else:
                    ans = extract_answer_from_text(raw_txt)
                    parsed_samples.append(
                        {
                            "text": raw_txt,
                            "answer": ans,
                            "exec_ok": False,
                            "exec_error": None,
                            "fallback_answer": ans,
                        }
                    )

            final_ans, used_tool = _select_majority_answer(parsed_samples, is_tool_strategy=is_tool)
            results.append(
                {
                    "row_idx": item["row_idx"],
                    "id": item["id"],
                    "skill": item["skill"],
                    "pred": final_ans,
                    "used_tool": used_tool,
                    "greedy_pred": parsed_samples[0]["answer"] if parsed_samples[0]["answer"] is not None else parsed_samples[0]["fallback_answer"],
                    "greedy_exec_ok": parsed_samples[0]["exec_ok"],
                    "greedy_exec_error": parsed_samples[0]["exec_error"],
                    "raw_outputs": [s["text"] for s in parsed_samples],
                    "sample_answers": [s["answer"] for s in parsed_samples],
                }
            )

        done = min(start + batch_size, len(formatted))
        elapsed = max(1e-6, time.time() - gen_t0)
        if done == len(formatted) or (start // batch_size) % 2 == 0:
            print(
                f"[Worker {worker_id}] {done}/{len(formatted)} done | "
                f"{elapsed:.1f}s | {total_tokens / elapsed:.1f} tok/s",
                flush=True,
            )

    with open(out_shard_path, "w", encoding="utf-8") as f:
        for rec in results:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_inference(
    model_id: str,
    strategy: str,
    input_csv: str | Path,
    train_csv: str | Path | None,
    output_dir: str | Path,
    run_name: str,
    precision: str = "nf4_fp32",
    attn_impl: str = "eager",
    adapter_path: str | None = None,
    batch_size: int = 16,
    max_new_tokens: int | None = None,
    n_samples: int = 1,
    temperature: float = 0.6,
    top_p: float = 0.95,
    k_shot: int = 4,
    num_gpus: int = 2,
    limit: int | None = None,
    seed: int = 42,
    skip_if_exists: bool = False,
    save_submission: str | Path | None = None,
    sample_submission_csv: str | Path | None = None,
) -> dict[str, Any]:
    """Run inference (1-GPU, 2xT4 data-parallel, or 2xT4 sharded) and evaluate if ground truth exists."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / f"{run_name}.jsonl"
    metrics_path = out_dir / f"{run_name}_metrics.json"
    per_skill_path = out_dir / f"{run_name}_per_skill.csv"

    if skip_if_exists and metrics_path.exists() and jsonl_path.exists():
        print(f"[SKIP] Found existing results for {run_name} at {metrics_path}")
        return json.loads(metrics_path.read_text(encoding="utf-8"))

    df = pd.read_csv(input_csv, dtype=str)
    if limit is not None and limit > 0:
        df = df.iloc[:limit].reset_index(drop=True)

    few_shot_bank = None
    if strategy in ("few_shot", "tool_use_fewshot"):
        if train_csv is None:
            raise ValueError(f"--train-csv is required for strategy={strategy}")
        train_df = pd.read_csv(train_csv, dtype=str)
        few_shot_bank = FewShotBank(train_df, seed=seed)

    items: list[dict[str, Any]] = []
    for idx, row in df.iterrows():
        messages = build_prompt(strategy, row, few_shot_bank=few_shot_bank, k_shot=k_shot)
        items.append(
            {
                "row_idx": int(idx),
                "id": str(row["id"]),
                "skill": str(row["skill"]),
                "messages": messages,
            }
        )

    cfg = {
        "model_id": model_id,
        "strategy": strategy,
        "precision": precision,
        "attn_impl": attn_impl,
        "adapter_path": adapter_path,
        "batch_size": batch_size,
        "max_new_tokens": max_new_tokens or _default_max_new_tokens(strategy),
        "n_samples": n_samples,
        "temperature": temperature,
        "top_p": top_p,
        "seed": seed,
    }

    t_start = time.time()

    # Check actual GPU count
    import torch

    avail_gpus = torch.cuda.device_count()
    use_dp = precision != "fp32_sharded" and num_gpus >= 2 and avail_gpus >= 2 and len(items) >= 2

    shard_paths: list[Path] = []
    if use_dp:
        n_workers = min(num_gpus, avail_gpus)
        shards = [items[w::n_workers] for w in range(n_workers)]
        ctx = mp.get_context("spawn")
        procs = []
        for w in range(n_workers):
            sp = out_dir / f".{run_name}_shard{w}.jsonl"
            shard_paths.append(sp)
            p = ctx.Process(target=_worker_main, args=(w, w, shards[w], cfg, str(sp)))
            p.start()
            procs.append(p)
        for p in procs:
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"Worker process exited with code {p.exitcode}")
    else:
        sp = out_dir / f".{run_name}_shard0.jsonl"
        shard_paths.append(sp)
        gpu_arg = None if precision == "fp32_sharded" else (0 if avail_gpus >= 1 else None)
        _worker_main(0, gpu_arg, items, cfg, str(sp))

    # Merge shards in original row order
    all_recs: list[dict[str, Any]] = []
    for sp in shard_paths:
        with open(sp, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    all_recs.append(json.loads(line))
        sp.unlink(missing_ok=True)

    all_recs.sort(key=lambda r: r["row_idx"])
    assert len(all_recs) == len(df), f"Expected {len(df)} predictions, got {len(all_recs)}"

    with open(jsonl_path, "w", encoding="utf-8") as f:
        for rec in all_recs:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    wall_sec = time.time() - t_start
    preds = [r["pred"] for r in all_recs]
    tool_ok_rate = sum(1 for r in all_recs if r["used_tool"]) / max(1, len(all_recs))

    summary: dict[str, Any] = {
        "run_name": run_name,
        "model_id": model_id,
        "adapter_path": adapter_path,
        "strategy": strategy,
        "precision": precision,
        "attn_impl": attn_impl,
        "n_samples": n_samples,
        "n_rows": len(df),
        "wall_seconds": round(wall_sec, 1),
        "tool_exec_rate": round(tool_ok_rate, 4),
        "n_none": sum(1 for p in preds if p is None),
    }

    if "answer" in df.columns:
        eval_res = evaluate_predictions(df, preds)
        summary.update(
            {
                "accuracy": round(eval_res["accuracy"], 5),
                "n_correct": eval_res["n_correct"],
                "n_total": eval_res["n_total"],
                "error_categories": eval_res["error_categories"],
            }
        )
        eval_res["per_skill"].to_csv(per_skill_path, index=False)
        print(
            f"\n=== [{run_name}] Accuracy: {eval_res['accuracy']:.4f} "
            f"({eval_res['n_correct']}/{eval_res['n_total']}) | "
            f"Tool OK: {tool_ok_rate:.1%} | Time: {wall_sec:.1f}s ==="
        )
        print("Error categories:", eval_res["error_categories"])
    else:
        print(
            f"\n=== [{run_name}] Test inference complete ({len(df)} rows) | "
            f"Tool OK: {tool_ok_rate:.1%} | Unparsed: {summary['n_none']} | Time: {wall_sec:.1f}s ==="
        )

    metrics_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    if save_submission:
        sub_df = pd.DataFrame(
            {
                "id": df["id"].astype(str),
                "answer": [normalize_answer(p) or "0" for p in preds],
            }
        )
        if sample_submission_csv:
            sample_sub = pd.read_csv(sample_submission_csv, dtype=str)
            sub_df = sample_sub[["id"]].merge(sub_df, on="id", how="left")
            sub_df["answer"] = sub_df["answer"].fillna("0")
            assert len(sub_df) == len(sample_sub)
            assert (sub_df["id"] == sample_sub["id"]).all()
        sub_path = Path(save_submission)
        sub_path.parent.mkdir(parents=True, exist_ok=True)
        sub_df.to_csv(sub_path, index=False)
        print(f"Saved submission CSV to {sub_path} ({len(sub_df)} rows).")

    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="2xT4 parallel inference runner for UCU AI HW4")
    p.add_argument("--model-id", required=True)
    p.add_argument("--strategy", required=True, choices=STRATEGIES)
    p.add_argument("--input-csv", required=True)
    p.add_argument("--train-csv", default=None)
    p.add_argument("--output-dir", default="outputs/runs")
    p.add_argument("--run-name", required=True)
    p.add_argument("--precision", default="nf4_fp32", choices=("nf4_fp32", "nf4_fp16", "fp32_sharded", "bf16"))
    p.add_argument("--attn-impl", default="eager", choices=("eager", "sdpa"))
    p.add_argument("--adapter-path", default=None)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-new-tokens", type=int, default=None)
    p.add_argument("--n-samples", type=int, default=1)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--k-shot", type=int, default=4)
    p.add_argument("--num-gpus", type=int, default=2)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-if-exists", action="store_true")
    p.add_argument("--save-submission", default=None)
    p.add_argument("--sample-submission-csv", default=None)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_inference(
        model_id=args.model_id,
        strategy=args.strategy,
        input_csv=args.input_csv,
        train_csv=args.train_csv,
        output_dir=args.output_dir,
        run_name=args.run_name,
        precision=args.precision,
        attn_impl=args.attn_impl,
        adapter_path=args.adapter_path,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        n_samples=args.n_samples,
        temperature=args.temperature,
        top_p=args.top_p,
        k_shot=args.k_shot,
        num_gpus=args.num_gpus,
        limit=args.limit,
        seed=args.seed,
        skip_if_exists=args.skip_if_exists,
        save_submission=args.save_submission,
        sample_submission_csv=args.sample_submission_csv,
    )
