"""Aggregate all run metrics, per-skill tables, and error examples from outputs/runs/."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.metrics import evaluate_predictions


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize inference runs and error analysis.")
    parser.add_argument("--runs-dir", default="outputs/runs")
    parser.add_argument("--val-csv", default="data/splits/val_fold.csv")
    parser.add_argument("--show-errors-for", default=None, help="Run name to inspect wrong examples for (defaults to best run).")
    parser.add_argument("--max-errors", type=int, default=20)
    args = parser.parse_args()

    runs_dir = Path(args.runs_dir)
    metric_files = sorted(runs_dir.glob("*_metrics.json"))
    if not metric_files:
        print(f"No *_metrics.json files found in {runs_dir}")
        return

    rows = []
    for mf in metric_files:
        data = json.loads(mf.read_text(encoding="utf-8"))
        if "accuracy" not in data:
            continue
        rows.append(
            {
                "run_name": data["run_name"],
                "model": data["model_id"].split("/")[-1],
                "strategy": data["strategy"],
                "n_samples": data.get("n_samples", 1),
                "n_rows": data["n_rows"],
                "accuracy": data["accuracy"],
                "correct": f"{data['n_correct']}/{data['n_total']}",
                "tool_ok%": round(data.get("tool_exec_rate", 0.0) * 100, 1),
                "unparsed": data.get("n_none", 0),
                "time_s": data["wall_seconds"],
            }
        )

    if not rows:
        print("No validation runs with ground-truth accuracy found.")
        return

    summary_df = pd.DataFrame(rows).sort_values(["n_rows", "accuracy"], ascending=[False, False]).reset_index(drop=True)
    print("\n================ OVERALL RUN COMPARISON ================")
    print(summary_df.to_string(index=False))
    summary_df.to_csv(runs_dir / "summary_overall.csv", index=False)

    # Per-skill pivot for full val runs (largest n_rows)
    max_n = summary_df["n_rows"].max()
    full_runs = summary_df[summary_df["n_rows"] == max_n]["run_name"].tolist()

    skill_frames = []
    for rname in full_runs:
        ps_path = runs_dir / f"{rname}_per_skill.csv"
        if ps_path.exists():
            ps = pd.read_csv(ps_path)
            ps = ps[["skill", "n", "accuracy"]].rename(columns={"accuracy": rname})
            skill_frames.append(ps)

    if skill_frames:
        merged = skill_frames[0]
        for sf in skill_frames[1:]:
            merged = merged.merge(sf.drop(columns=["n"]), on="skill", how="outer")
        best_col = full_runs[0]
        merged = merged.sort_values(best_col, ascending=True).reset_index(drop=True)
        print(f"\n================ PER-SKILL ACCURACY (n_rows={max_n}, sorted by {best_col}) ================")
        print(merged.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
        merged.to_csv(runs_dir / "summary_per_skill.csv", index=False)

    # Inspect wrong examples for target run (default: best full run)
    target_run = args.show_errors_for or full_runs[0]
    jsonl_path = runs_dir / f"{target_run}.jsonl"
    val_path = Path(args.val_csv)
    if jsonl_path.exists() and val_path.exists():
        val_df = pd.read_csv(val_path, dtype=str)
        recs = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(recs) == len(val_df):
            eval_res = evaluate_predictions(val_df, [r["pred"] for r in recs])
            print(f"\n================ ERROR BREAKDOWN: {target_run} ================")
            print("Error categories:", eval_res["error_categories"])
            wrongs = eval_res["wrong_examples"]
            print(f"Showing first {min(len(wrongs), args.max_errors)} of {len(wrongs)} errors:")
            for w in wrongs[: args.max_errors]:
                print(
                    f"  [{w['id']} | {w['skill']} | {w['error_type']}] "
                    f"gt={w['gt']} vs pred={w['pred']} | {w['statement']}"
                )


if __name__ == "__main__":
    main()
