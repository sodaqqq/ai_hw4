"""Create a fixed, reproducible 80/20 stratified train/val split from data/train.csv."""

from __future__ import annotations

import argparse
import random
import re
from pathlib import Path

import pandas as pd

SEED = 42
VAL_SIZE = 0.20


def classify_answer_type(ans: str) -> str:
    s = str(ans).strip()
    if re.fullmatch(r"-?\d+", s):
        return "int"
    if re.fullmatch(r"-?\d+[.,]\d+", s):
        return "decimal"
    if re.fullmatch(r"-?\d+/\d+", s):
        return "fraction"
    return "other"


def stratified_split(df: pd.DataFrame, strata: pd.Series, val_size: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Deterministic stratified split without external ML library dependencies."""
    rng = random.Random(seed)
    val_indices: list[int] = []
    train_indices: list[int] = []

    for key in sorted(strata.unique()):
        idx = list(df.index[strata == key])
        rng.shuffle(idx)
        n_val = max(1, round(len(idx) * val_size))
        val_indices.extend(idx[:n_val])
        train_indices.extend(idx[n_val:])

    return df.loc[sorted(train_indices)].reset_index(drop=True), df.loc[sorted(val_indices)].reset_index(drop=True)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Create or materialize the fixed stratified train/val split.")
    parser.add_argument("--train-csv", default=str(root / "data" / "train.csv"))
    parser.add_argument("--out-dir", default=str(root / "data" / "splits"))
    parser.add_argument("--ids-dir", default=str(root / "splits"))
    parser.add_argument(
        "--use-saved-ids",
        action="store_true",
        help="Materialize train_fold.csv and val_fold.csv from saved splits/train_ids.txt and splits/val_ids.txt.",
    )
    args = parser.parse_args()

    train_path = Path(args.train_csv)
    split_data_dir = Path(args.out_dir)
    split_ids_dir = Path(args.ids_dir)

    split_data_dir.mkdir(parents=True, exist_ok=True)
    split_ids_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(train_path, dtype=str)

    if args.use_saved_ids:
        train_ids = [x.strip() for x in (split_ids_dir / "train_ids.txt").read_text(encoding="utf-8").splitlines() if x.strip()]
        val_ids = [x.strip() for x in (split_ids_dir / "val_ids.txt").read_text(encoding="utf-8").splitlines() if x.strip()]
        train_id_set = set(train_ids)
        val_id_set = set(val_ids)
        train_df = df[df["id"].isin(train_id_set)].reset_index(drop=True)
        val_df = df[df["id"].isin(val_id_set)].reset_index(drop=True)
        assert len(train_df) == len(train_ids), f"Missing train IDs: {len(train_df)} vs {len(train_ids)}"
        assert len(val_df) == len(val_ids), f"Missing val IDs: {len(val_df)} vs {len(val_ids)}"
    else:
        strata = df["skill"] + "__" + df["answer"].apply(classify_answer_type)
        train_df, val_df = stratified_split(df, strata, val_size=VAL_SIZE, seed=SEED)
        # Persist ID lists in git-tracked splits/ directory for exact reproducibility
        (split_ids_dir / "train_ids.txt").write_text("\n".join(train_df["id"]) + "\n", encoding="utf-8")
        (split_ids_dir / "val_ids.txt").write_text("\n".join(val_df["id"]) + "\n", encoding="utf-8")

    assert len(set(train_df["id"]) & set(val_df["id"])) == 0
    assert len(train_df) + len(val_df) == len(df)
    assert train_df["skill"].nunique() == df["skill"].nunique()
    assert val_df["skill"].nunique() == df["skill"].nunique()

    train_df.to_csv(split_data_dir / "train_fold.csv", index=False)
    val_df.to_csv(split_data_dir / "val_fold.csv", index=False)

    print(f"Split ready (from_saved_ids={args.use_saved_ids}, seed={SEED}, val_size={VAL_SIZE}):")
    print(f"  train_fold: {len(train_df)} rows ({train_df['skill'].nunique()} skills)")
    print(f"  val_fold:   {len(val_df)} rows ({val_df['skill'].nunique()} skills)")
    print("\nAnswer types in train_fold vs val_fold:")
    summary = pd.DataFrame({
        "train": train_df["answer"].apply(classify_answer_type).value_counts(),
        "val": val_df["answer"].apply(classify_answer_type).value_counts(),
    }).fillna(0).astype(int)
    print(summary.to_string())


if __name__ == "__main__":
    main()
