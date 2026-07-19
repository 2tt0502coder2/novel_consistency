from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path

# 评测用独立 judge 模型（与生成/beam 的 CODEX_MODEL 解耦，实现 generator != judge），
# 并关闭其 thinking 以提速。必须在 import common / 调用前设置好环境变量。
_judge = os.environ.get("JUDGE_MODEL")
if _judge:
    os.environ["CODEX_MODEL"] = _judge
    os.environ.setdefault("DISABLE_THINKING", "1")

from common import ROOT, call_llm, extract_json, load_state_text, read_text, sanitize_for_api, write_text


GROUPS = {
    "baseline_plus": ROOT / "outputs" / "baseline_plus",
    "baseline": ROOT / "outputs" / "baseline",
    "ours": ROOT / "outputs" / "ours",
    "ours_v2": ROOT / "outputs" / "ours_v2",
    "chapter_drafter": ROOT / "outputs" / "chapter_drafter",
    "chinese_novelist": ROOT / "outputs" / "chinese_novelist",
}


def chapter_path(n: int) -> Path:
    matches = sorted((ROOT / "chapters").glob(f"第{n:03d}章_*.txt"))
    if not matches:
        raise FileNotFoundError(f"Missing chapter {n:03d}")
    return matches[0]


def load_encoder_output(n: int) -> dict:
    path = ROOT / "encoder_outputs" / f"第{n:03d}章.json"
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(read_text(path))


def generation_path(group: str, n: int) -> Path:
    return GROUPS.get(group, ROOT / "outputs" / group) / f"第{n:03d}章_{group}.txt"


def build_prompt(n: int, groups: list[str], evidence_mode: str) -> str:
    reference = sanitize_for_api(read_text(chapter_path(n)))
    prev_snapshot = ROOT / "state_snapshots" / f"after_第{n - 1:03d}章"
    generations = {}
    for group in groups:
        path = generation_path(group, n)
        if not path.exists():
            raise FileNotFoundError(path)
        generations[group] = sanitize_for_api(read_text(path))

    if evidence_mode == "reference_only":
        evidence = f"【原始目标章节正文】\n{reference}"
        evidence_note = "Gold evidence 只包含原始目标章节正文。不要参考 encoder JSON 或状态库。"
    elif evidence_mode == "full":
        encoder = load_encoder_output(n)
        state = sanitize_for_api(load_state_text(prev_snapshot))
        evidence = f"""【原始目标章节正文】
{reference}

【encoder JSON】
{sanitize_for_api(json.dumps(encoder, ensure_ascii=False, indent=2))}

【上一章历史状态库】
{state}"""
        evidence_note = "Gold evidence 包含原始目标章节正文、该章 encoder JSON 和上一章历史状态库。"
    else:
        raise ValueError(evidence_mode)

    return f"""你是长篇小说还原实验的评测器。任务是比较生成章节与 gold evidence 的一致性。

这是文学研究评测，只做抽象事实与一致性判断；不要续写、不要评价内容尺度、不要输出解释性散文。

{evidence_note}

请为每个 method 计算四个指标：

1. errors：逐条列出生成章节相对 gold evidence 的叙事一致性错误。
   必须把每个错误单独列成一项，不要只报一个总数；每项写清错误类型 type（character/temporal/world/factual/style 之一）和 evidence（简述冲突所在、与 gold evidence 哪点矛盾）。没有错误就返回空数组 []。
   注意：不要自己计算 char_count、error_count 或 ced，这些全部由我们的代码根据生成正文实际长度与 errors 条数计算（CED = 错误数 / 字数 × 10000，越低越好）。你只需给出 errors 列表。

2. FActScore：越高越好。
   从生成章节抽取 atomic facts，判断每个事实是否被 gold evidence 支持。
   factscore = supported_atomic_facts / total_atomic_facts。

3. SummaC_style：越高越好。
   将生成章节切成主要句子/断言，判断是否被 gold evidence 蕴含、矛盾或中立。
   summac_style = entailed_units / judged_units。

4. Entity_Recall：越高越好。
   先从 gold evidence 抽取本章关键实体，再判断生成章节覆盖了多少关键实体。
   entity_recall = covered_key_entities / total_key_entities。

请严格只返回合法 JSON，格式如下：
{{
  "chapter": {n},
  "key_entities": ["..."],
  "methods": {{
    "baseline_plus": {{
      "errors": [{{"type": "factual", "evidence": "示例：生成写A死了，但原文A还活着"}}],
      "factscore": 0.0,
      "fact_counts": {{"supported": 0, "total": 0}},
      "summac_style": 0.0,
      "summac_counts": {{"entailed": 0, "contradiction": 0, "neutral": 0, "total": 0}},
      "entity_recall": 0.0,
      "entity_counts": {{"covered": 0, "total": 0}},
      "covered_entities": [],
      "missing_entities": [],
      "brief_notes": "一句话说明主要问题"
    }}
  }}
}}

需要评测的 methods：{groups}

{evidence}

【生成章节】
{json.dumps(generations, ensure_ascii=False, indent=2)}
"""


def write_outputs(result: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    write_text(out_dir / "raw_metrics.json", json.dumps(result, ensure_ascii=False, indent=2))

    rows = []
    for method, metrics in result.get("methods", {}).items():
        rows.append(
            {
                "method": method,
                "CED_down": metrics.get("ced"),
                "FActScore_up": metrics.get("factscore"),
                "SummaC_style_up": metrics.get("summac_style"),
                "Entity_Recall_up": metrics.get("entity_recall"),
                "error_count": metrics.get("error_count"),
                "char_count": metrics.get("char_count"),
            }
        )

    with (out_dir / "summary.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    lines = ["# Generation Evaluation", "", "| Method | CED ↓ | FActScore ↑ | SummaC-style ↑ | Entity Recall ↑ | Errors | Chars |", "|---|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(
            f"| {row['method']} | {float(row['CED_down']):.4f} | {float(row['FActScore_up']):.4f} | "
            f"{float(row['SummaC_style_up']):.4f} | {float(row['Entity_Recall_up']):.4f} | "
            f"{row['error_count']} | {row['char_count']} |"
        )
    lines.append("")
    lines.append("## Notes")
    for method, metrics in result.get("methods", {}).items():
        lines.append(f"- **{method}**: {metrics.get('brief_notes', '')}")
    write_text(out_dir / "report.md", "\n".join(lines) + "\n")


def evaluate_one(chapter: int, groups: list[str], evidence_mode: str, system: str) -> dict:
    prompt = build_prompt(chapter, groups, evidence_mode)
    last_raw = ""
    last_error = None
    for attempt in range(3):
        retry_note = "" if attempt == 0 else "\n\n重要：上一次输出无法解析。请只输出一个完整合法 JSON 对象，不要输出 Markdown、解释、思考过程或空内容。"
        raw = call_llm(system, prompt + retry_note, max_tokens=12000, temperature=0.0)
        last_raw = raw
        try:
            result = extract_json(raw)
            derive_error_metrics(result, groups, chapter)
            validate_result(result, groups)
            return result
        except Exception as exc:
            last_error = exc
            time.sleep(1 + attempt)
    failed = ROOT / "eval_outputs" / evidence_mode / "failed_raw" / f"第{chapter:03d}章.txt"
    write_text(failed, last_raw)
    raise RuntimeError(f"Failed to parse evaluation JSON for 第{chapter:03d}章; raw saved to {failed}") from last_error


def han_count(text: str) -> int:
    """统计中文汉字数，作为文本长度（与 CED 的“每万字”口径一致）。"""
    return sum(1 for ch in text if "一" <= ch <= "鿿")


def derive_error_metrics(result: dict, groups: list[str], chapter: int) -> None:
    """机械计算 char_count / error_count / CED，全部由代码完成，不信任模型自报。

    char_count = 生成正文实际汉字数；error_count = len(errors)；
    CED = error_count / max(char_count, 1) * 10000。
    """
    for method in groups:
        metrics = (result.get("methods") or {}).get(method)
        if not isinstance(metrics, dict):
            continue
        errors = metrics.get("errors")
        if not isinstance(errors, list):
            continue
        gen_path = generation_path(method, chapter)
        char_count = han_count(read_text(gen_path)) if gen_path.exists() else 0
        error_count = len(errors)
        metrics["char_count"] = char_count
        metrics["error_count"] = error_count
        metrics["ced"] = error_count / max(char_count, 1) * 10000


def validate_result(result: dict, groups: list[str]) -> None:
    methods = result.get("methods", {})
    expected = set(groups)
    actual = set(methods)
    if actual != expected:
        raise ValueError(f"evaluation methods mismatch: expected {sorted(expected)}, got {sorted(actual)}")
    for method in groups:
        metrics = methods.get(method) or {}
        if float(metrics.get("char_count") or 0) <= 0:
            raise ValueError(f"evaluation has zero char_count for {method}")
        if not isinstance(metrics.get("errors"), list):
            raise ValueError(f"evaluation missing errors list for {method}")
        for key in ["ced", "factscore", "summac_style", "entity_recall", "error_count"]:
            if metrics.get(key) is None:
                raise ValueError(f"evaluation missing {key} for {method}")


def output_base(evidence_mode: str, run_name: str | None) -> Path:
    base = ROOT / "eval_outputs" / evidence_mode
    return base / run_name if run_name else base


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chapter", type=int)
    parser.add_argument("--start", type=int)
    parser.add_argument("--end", type=int)
    parser.add_argument("--groups", nargs="+", default=["baseline_plus", "baseline", "ours"])
    parser.add_argument("--evidence-mode", choices=["reference_only", "full"], default="reference_only")
    parser.add_argument("--run-name")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    if args.chapter is not None:
        chapters = [args.chapter]
    elif args.start is not None and args.end is not None:
        chapters = list(range(args.start, args.end + 1))
    else:
        raise SystemExit("Provide --chapter or --start/--end")

    system = "你是严谨的长篇小说一致性评测器，只输出合法 JSON。"
    all_rows = []
    base_dir = output_base(args.evidence_mode, args.run_name)
    for chapter in chapters:
        out_dir = base_dir / f"第{chapter:03d}章"
        raw_path = out_dir / "raw_metrics.json"
        if args.skip_existing and raw_path.exists():
            result = json.loads(read_text(raw_path))
            try:
                validate_result(result, args.groups)
                print(f"skip existing 第{chapter:03d}章")
            except Exception:
                result = evaluate_one(chapter, args.groups, args.evidence_mode, system)
                write_outputs(result, out_dir)
                print(f"re-evaluated invalid existing 第{chapter:03d}章")
        else:
            result = evaluate_one(chapter, args.groups, args.evidence_mode, system)
            write_outputs(result, out_dir)
            print(f"evaluated 第{chapter:03d}章")
        for method, metrics in result.get("methods", {}).items():
            all_rows.append(
                {
                    "chapter": chapter,
                    "method": method,
                    "CED_down": metrics.get("ced"),
                    "FActScore_up": metrics.get("factscore"),
                    "SummaC_style_up": metrics.get("summac_style"),
                    "Entity_Recall_up": metrics.get("entity_recall"),
                    "error_count": metrics.get("error_count"),
                    "char_count": metrics.get("char_count"),
                }
            )

    if len(chapters) > 1:
        summary_dir = base_dir
        summary_dir.mkdir(parents=True, exist_ok=True)
        with (summary_dir / f"chapters_{chapters[0]:03d}_{chapters[-1]:03d}.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)

        aggregates = []
        for method in args.groups:
            rows = [r for r in all_rows if r["method"] == method]
            aggregates.append(
                {
                    "method": method,
                    "chapters": len(rows),
                    "CED_down": sum(float(r["CED_down"]) for r in rows) / len(rows),
                    "FActScore_up": sum(float(r["FActScore_up"]) for r in rows) / len(rows),
                    "SummaC_style_up": sum(float(r["SummaC_style_up"]) for r in rows) / len(rows),
                    "Entity_Recall_up": sum(float(r["Entity_Recall_up"]) for r in rows) / len(rows),
                    "error_count": sum(int(r["error_count"]) for r in rows),
                    "char_count": sum(int(r["char_count"]) for r in rows),
                }
            )
        with (summary_dir / f"aggregate_{chapters[0]:03d}_{chapters[-1]:03d}.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(aggregates[0].keys()))
            writer.writeheader()
            writer.writerows(aggregates)
        print(f"wrote aggregate for chapters {chapters[0]:03d}-{chapters[-1]:03d}")


if __name__ == "__main__":
    main()
