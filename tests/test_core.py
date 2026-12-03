"""Unit tests for canonical normalization, text extraction, sandbox execution, and metrics."""

from __future__ import annotations

import sys
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.metrics import evaluate_predictions
from src.normalize import extract_answer_from_text, normalize_answer
from src.sandbox import execute_model_response, execute_python, round_half_up


def test_train_ground_truth_roundtrip() -> None:
    """Every ground-truth answer in train.csv must normalize identically to itself."""
    df = pd.read_csv(ROOT / "data" / "train.csv", dtype=str)
    mismatches = []
    for _, row in df.iterrows():
        gt = row["answer"]
        norm = normalize_answer(gt)
        if norm != gt:
            mismatches.append((row["id"], row["skill"], gt, norm))
    assert not mismatches, f"Found {len(mismatches)} GT roundtrip mismatches: {mismatches[:5]}"
    print(f"[PASS] All {len(df)} train.csv ground-truth answers round-trip cleanly.")


def test_normalize_edge_cases() -> None:
    cases = [
        ("1 220", "1220"),
        ("1\u00a0220", "1220"),
        ("17,7", "17.7"),
        ("3.50", "3.5"),
        ("9.000", "9"),
        ("0.001012", "0.001012"),
        ("1.012e-3", "0.001012"),
        ("1e-5", "0.00001"),
        ("6/12", "1/2"),
        ("926/1000", "463/500"),
        ("207/10", "207/10"),
        ("6/3", "2"),
        (r"\frac{9}{10}", "9/10"),
        (r"\dfrac{18}{20}", "9/10"),
        (r"\boxed{54 \text{ км}}", "54"),
        ("54 км.", "54"),
        ("600 хв", "600"),
        ("3.0799999999999983", "3.08"),  # float64 artifact for 26.38 - 23.3
        (26.38 - 23.3, "3.08"),
        (Fraction(926, 1000), "463/500"),
        (Fraction(10, 2), "5"),
        (Decimal("0.0010120"), "0.001012"),
        (Decimal("9.0"), "9"),
        ("−15", "-15"),
        ("-0.0", "0"),
        ("1 / 2", "1/2"),
        ("не знаю", None),
        ("1/0", None),
    ]
    for raw, expected in cases:
        got = normalize_answer(raw)
        assert got == expected, f"normalize_answer({raw!r}) = {got!r}, expected {expected!r}"
    print(f"[PASS] All {len(cases)} normalize_answer edge cases passed.")


def test_extract_from_text() -> None:
    cases = [
        ("Крок 1: 27 * 2 = 54.\nВідповідь: 54 км.", "54"),
        ("Обчислимо: 26,38 - 23,3 = 3,08.\nОтже, фінальна відповідь: **3,08**", "3.08"),
        (r"Отже дріб дорівнює $\boxed{\frac{4}{5}}$.", "4/5"),
        ("138 : 10 = 138/10 = 69/5\n#### 69/5", "69/5"),
        ("54", "54"),
        ("Спочатку 10 * 60 = 600.", "600"),
    ]
    for text, expected in cases:
        got = extract_answer_from_text(text)
        assert got == expected, f"extract_answer_from_text({text!r}) = {got!r}, expected {expected!r}"
    print(f"[PASS] All {len(cases)} extract_answer_from_text cases passed.")


def test_sandbox() -> None:
    # 1. Exact decimal arithmetic
    r1 = execute_python("from decimal import Decimal\nprint(Decimal('26.38') - Decimal('23.3'))")
    assert r1.ok and r1.answer == "3.08", r1

    # 2. Float64 arithmetic still normalizes cleanly
    r2 = execute_python("print(26.38 - 23.3)")
    assert r2.ok and r2.answer == "3.08", r2

    # 3. Exact fraction
    r3 = execute_python("print(Fraction(926, 1000))")
    assert r3.ok and r3.answer == "463/500", r3

    # 4. School half-up rounding (vs Python banker's rounding!)
    assert round_half_up(6745, 10) == 6750
    assert round_half_up(6755, 10) == 6760
    assert round_half_up(465501, 1000) == 466000
    r4 = execute_python("print(round_half_up(6745, 10))")
    assert r4.ok and r4.answer == "6750", r4

    # 5. Extract from markdown response with `answer` variable
    resp = "Розв'яжемо задачку кодом:\n```python\na = 128\nb = 144\nanswer = gcd(a, b)\n```"
    r5 = execute_model_response(resp)
    assert r5.ok and r5.answer == "16", r5

    # 5b. REPL-style bare final expression without print()
    r5b = execute_python("Decimal('5.7') + Decimal('9.5')")
    assert r5b.ok and r5b.answer == "15.2", r5b

    # 5c. Decimal passed to isqrt / gcd / lcm
    r5c = execute_python("S = Decimal('144')\nprint(isqrt(S))")
    assert r5c.ok and r5c.answer == "12", r5c
    r5d = execute_python("print(gcd(Decimal('128'), Decimal('144')))")
    assert r5d.ok and r5d.answer == "16", r5d

    # 6. Security: block dangerous imports & builtins
    r6 = execute_python("import os\nprint(1)")
    assert not r6.ok and "Disallowed import" in (r6.error or ""), r6

    r7 = execute_python("open('/etc/passwd')")
    assert not r7.ok and "Disallowed call" in (r7.error or ""), r7

    # 7. Timeout protection on infinite loop
    r8 = execute_python("while True:\n    pass", timeout_seconds=1)
    assert not r8.ok and "Timeout" in (r8.error or ""), r8

    print("[PASS] All sandbox execution, rounding, security, and timeout tests passed.")


def test_metrics() -> None:
    val = pd.read_csv(ROOT / "data" / "splits" / "val_fold.csv", dtype=str)
    # Perfect predictions
    res_perf = evaluate_predictions(val, val["answer"].tolist())
    assert res_perf["accuracy"] == 1.0 and res_perf["n_correct"] == len(val)

    # Deliberate format mismatch test on fraction row
    preds = val["answer"].tolist()
    frac_idx = val.index[val["answer"] == "1/2"].tolist()
    if frac_idx:
        preds[frac_idx[0]] = "0.5"
        res_fmt = evaluate_predictions(val, preds)
        assert res_fmt["error_categories"].get("format_mismatch_numerically_equal", 0) == 1
    print("[PASS] Evaluation metrics & error categorization tests passed.")


if __name__ == "__main__":
    test_train_ground_truth_roundtrip()
    test_normalize_edge_cases()
    test_extract_from_text()
    test_sandbox()
    test_metrics()
    print("\nALL PHASE 0 TESTS PASSED!")
