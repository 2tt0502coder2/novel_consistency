from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from common import BASIC_INFO, ROOT, call_llm, chapter_files, chapter_number, load_state_text, read_text, sanitize_for_api, write_text


def looks_suspect(text: str) -> bool:
    stripped = text.strip()
    if len(stripped) < 200:
        return True
    refusal_patterns = [
        r"我不能",
        r"无法(?:继续|生成|完成)",
        r"抱歉",
        r"不适合",
        r"不能提供",
    ]
    return any(re.search(pattern, stripped) for pattern in refusal_patterns)


def load_encoder_output(n: int) -> dict:
    path = ROOT / "encoder_outputs" / f"第{n:03d}章.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing encoder output: {path}")
    return json.loads(read_text(path))


def build_prompt(n: int, prev_text: str, enc: dict, group: str) -> str:
    summary = sanitize_for_api(enc.get("chapter_summary", ""))
    functions = sanitize_for_api(json.dumps(enc.get("chapter_functions", []), ensure_ascii=False, indent=2))
    propositions = sanitize_for_api(json.dumps(enc.get("propositions", []), ensure_ascii=False, indent=2))
    actions = sanitize_for_api(json.dumps(enc.get("actions", []), ensure_ascii=False, indent=2))
    prev_text = sanitize_for_api(prev_text)
    snapshot = ROOT / "state_snapshots" / f"after_第{max(1, n - 1):03d}章"
    state = sanitize_for_api(load_state_text(snapshot if snapshot.exists() else None))

    return f"""实验组别：{group}

{BASIC_INFO}

本章目的：
{functions}

本章剧情：
{summary}

当前世界观/势力/人物状态库：
{state}

本章新增信息：
命题：
{propositions}

Actions：
{actions}

上一章正文：
{prev_text}
"""


def generate_one(group: str, skill_file: Path, target_path: Path, prev_text: str, enc: dict) -> None:
    n = chapter_number(target_path)
    target_id = f"第{n:03d}章"
    system = read_text(skill_file)
    user = build_prompt(n, prev_text, enc, group)
    text = ""
    for attempt in range(3):
        retry_note = "" if attempt == 0 else (
            "\n\n重要：请重新生成完整章节。上一版为空、被拒绝或结尾不完整。"
            "请使用中性公开文学表达，避免露骨冲突、身体伤害细节和挑衅性描写；"
            "控制篇幅并以完整中文句子收束。"
        )
        text = call_llm(system, user + retry_note, max_tokens=4096, temperature=0.7)
        if not looks_suspect(text):
            break
    write_text(ROOT / "outputs" / group / f"{target_id}_{group}.txt", text.strip() + "\n")
    print(f"generated {target_id}_{group}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skill-file", required=True)
    parser.add_argument("--group", required=True)
    parser.add_argument("--start", type=int, default=2)
    parser.add_argument("--end", type=int, default=6)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    skill_file = Path(args.skill_file)
    if not skill_file.is_absolute():
        skill_file = ROOT / skill_file
    if not skill_file.exists():
        raise FileNotFoundError(skill_file)

    files = {chapter_number(path): path for path in chapter_files()}
    for n in range(args.start, args.end + 1):
        if n not in files or n - 1 not in files:
            continue
        out = ROOT / "outputs" / args.group / f"第{n:03d}章_{args.group}.txt"
        if args.skip_existing and out.exists():
            print(f"skip existing 第{n:03d}章_{args.group}")
            continue
        generate_one(args.group, skill_file, files[n], read_text(files[n - 1]), load_encoder_output(n))


if __name__ == "__main__":
    main()
