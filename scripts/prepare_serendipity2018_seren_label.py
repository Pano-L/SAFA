from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


SEREN_LABEL_COLUMNS = ["s4", "s5", "s6"]


def add_seren_label(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in SEREN_LABEL_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"answers csv missing seren_label source columns: {missing}")

    out = df.copy()
    source = out[SEREN_LABEL_COLUMNS].apply(pd.to_numeric, errors="coerce")
    out["seren_label"] = source.mean(axis=1, skipna=True).astype("float32")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=str,
        default="data/serendipity-sac2018/answers.csv",
        help="source answers.csv path",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/serendipity-sac2018/answers_with_seren_label.csv",
        help="derived answers csv path with seren_label",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    df = pd.read_csv(input_path)
    out = add_seren_label(df)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"[OK] wrote {output_path} rows={len(out)}")
    print(
        "seren_label stats: "
        f"missing={int(out['seren_label'].isna().sum())} "
        f"min={out['seren_label'].min():.4f} "
        f"mean={out['seren_label'].mean():.4f} "
        f"max={out['seren_label'].max():.4f}"
    )


if __name__ == "__main__":
    main()
