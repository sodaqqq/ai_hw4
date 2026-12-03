"""Evaluation metrics, per-skill accuracy tables, and typical-error analysis."""

from __future__ import annotations

import json
from collections import Counter
from typing import Any

import pandas as pd

from src.normalize import normalize_answer


def evaluate_predictions(
    df: pd.DataFrame,
    preds: list[str | None],
    pred_col: str = "pred",
) -> dict[str, Any]:
    """Compute overall accuracy, per-skill accuracy, and typical-error breakdown."""
    assert len(df) == len(preds), f"Length mismatch: {len(df)} vs {len(preds)}"

    work = df.copy().reset_index(drop=True)
    work[pred_col] = [normalize_answer(p) if p is not None else None for p in preds]
    work["gt_norm"] = work["answer"].apply(normalize_answer)
    work["correct"] = work[pred_col] == work["gt_norm"]

    overall_acc = float(work["correct"].mean())
    n_correct = int(work["correct"].sum())
    n_total = len(work)
    n_none = int(work[pred_col].isna().sum())

    per_skill = (
        work.groupby(["skill", "skill_title"], as_index=False)
        .agg(
            n=("correct", "size"),
            correct=("correct", "sum"),
            accuracy=("correct", "mean"),
        )
        .sort_values("accuracy", ascending=True)
        .reset_index(drop=True)
    )

    # Match wrong predictions against typical_errors column (if present)
    error_categories: Counter[str] = Counter()
    wrong_rows = []
    for _, row in work[~work["correct"]].iterrows():
        pred_val = row[pred_col]
        gt_val = row["gt_norm"]
        matched_err = None

        if pred_val is None:
            matched_err = "no_answer_parsed"
        elif "typical_errors" in row and pd.notna(row["typical_errors"]):
            try:
                terr_list = json.loads(row["typical_errors"])
            except json.JSONDecodeError:
                terr_list = []
            for te in terr_list:
                if normalize_answer(te.get("value")) == pred_val:
                    matched_err = f"typical:{te.get('id', 'unknown')}"
                    break

        if matched_err is None:
            # Check if numerically equal but wrong format (e.g., 0.5 vs 1/2)
            if _numerically_equal_format_mismatch(pred_val, gt_val):
                matched_err = "format_mismatch_numerically_equal"
            else:
                matched_err = "other_wrong_answer"

        error_categories[matched_err] += 1
        wrong_rows.append(
            {
                "id": row["id"],
                "skill": row["skill"],
                "statement": row["statement"],
                "gt": gt_val,
                "pred": pred_val,
                "error_type": matched_err,
            }
        )

    return {
        "accuracy": overall_acc,
        "n_correct": n_correct,
        "n_total": n_total,
        "n_none": n_none,
        "per_skill": per_skill,
        "error_categories": dict(error_categories.most_common()),
        "wrong_examples": wrong_rows,
    }


def _numerically_equal_format_mismatch(a: str | None, b: str | None) -> bool:
    """Return True if a and b differ as strings (e.g. '0.5' vs '1/2') but have equal value."""
    if not a or not b or a == b:
        return False
    from fractions import Fraction

    try:
        fa = Fraction(a)
        fb = Fraction(b)
        return fa == fb
    except (ValueError, ZeroDivisionError):
        return False
