import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd


def z_norm_by_search(df: pd.DataFrame) -> np.ndarray:
    g = df.groupby("search_id")["score"]
    std = g.transform("std").fillna(0.0).replace(0.0, 1.0)
    return ((df["score"] - g.transform("mean")) / std).to_numpy()


def main() -> None:
    cb_strong = pd.read_csv(
        "submission_cb_5_14.csv", dtype={"search_id": str, "item_id": str}
    )
    cb_fast = pd.read_csv(
        "submission_cb.csv", dtype={"search_id": str, "item_id": str}
    )
    lgb_v4 = pd.read_csv(
        "submission_v4.csv", dtype={"search_id": str, "item_id": str}
    )

    for name, df in [("submission_cb.csv", cb_fast), ("submission_v4.csv", lgb_v4)]:
        assert (cb_strong["search_id"].values == df["search_id"].values).all(), (
            f"search_id mismatch: {name}"
        )
        assert (cb_strong["item_id"].values == df["item_id"].values).all(), (
            f"item_id mismatch: {name}"
        )

    blend = cb_strong[["search_id", "item_id"]].copy()
    blend["score"] = (
        0.60 * z_norm_by_search(cb_strong)
        + 0.22 * z_norm_by_search(cb_fast)
        + 0.18 * z_norm_by_search(lgb_v4)
    )
    blend_csv = Path("submission_final_blend.csv")
    blend.to_csv(blend_csv, index=False)

    out_txt = Path("submission-top10-final-blend.txt")
    if out_txt.exists():
        out_txt.unlink()

    subprocess.run(
        [
            sys.executable,
            "pack_submission.py",
            str(blend_csv),
            "--candidates",
            "test.csv.gz",
            "--output",
            str(out_txt),
        ],
        check=True,
    )
    print(f"Готов файл для отправки: {out_txt}")


if __name__ == "__main__":
    main()
