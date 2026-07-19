from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


# 评测结果仍读原仓库 eval_outputs；聚合结果写在当前实验文件夹的 rounds/。
EXP = Path(__file__).resolve().parents[2]
DATA_ROOT = EXP / "long_text_consistency"


def score(row: dict) -> float:
    ced = float(row["CED_down"])
    ced_score = 1 / (1 + ced / 100)
    # 已移除 ConStory_Bench：原论文（Lost in Stories）没有该覆盖分，且它与 CED 同源、
    # 属于重复计数。一致性只保留忠实原指标的 CED_score（errors/万字→归一），权重 0.40。
    return (
        0.2 * float(row["Entity_Recall_up"])
        + 0.2 * float(row["SummaC_style_up"])
        + 0.2 * float(row["FActScore_up"])
        + 0.4 * ced_score
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", type=int, required=True)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--end", type=int, required=True)
    ap.add_argument("--out-name", required=True)
    args = ap.parse_args()
    src = DATA_ROOT / "eval_outputs" / "reference_only" / args.run_name / f"aggregate_{args.start:03d}_{args.end:03d}.csv"
    rows = []
    expected_chapters = args.end - args.start + 1
    with src.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if int(float(row["chapters"])) != expected_chapters:
                continue
            if int(float(row.get("char_count") or 0)) <= 0:
                continue
            row["Composite_J"] = f"{score(row):.6f}"
            rows.append(row)
    if not rows:
        raise SystemExit(f"No complete rows in {src}; expected chapters={expected_chapters}")
    rows.sort(key=lambda r: float(r["Composite_J"]), reverse=True)
    out = EXP / "rounds" / f"depth_{args.depth:02d}" / args.out_name
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    top = rows[:3]
    (out.parent / (out.stem + "_top3.json")).write_text(json.dumps(top, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(top, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
