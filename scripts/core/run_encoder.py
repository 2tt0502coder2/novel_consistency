from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import (
    BASIC_INFO,
    ROOT,
    append_action,
    call_llm,
    chapter_files,
    chapter_number,
    extract_json,
    load_skill,
    load_state_text,
    read_text,
    sanitize_for_api,
    snapshot_state,
    write_text,
)


ENCODER_MAX_TOKENS = 8192


def encode_chapter(path):
    n = chapter_number(path)
    chapter_id = f"第{n:03d}章"
    system = load_skill("encoder_skill.md")
    current_state = load_state_text()
    chapter_text = sanitize_for_api(read_text(path))
    user = f"""{BASIC_INFO}

当前信息：
{current_state}

当前章节正文：
{chapter_text}
"""
    raw = ""
    last_error = None
    for attempt in range(2):
        retry_note = "" if attempt == 0 else "\n\n重要：上一次输出无法解析。请只返回一个完整合法 JSON 对象，不要输出 Markdown、解释、思考过程或空内容。"
        raw = call_llm(system, user + retry_note, max_tokens=ENCODER_MAX_TOKENS, temperature=0.1)
        try:
            data = extract_json(raw)
            break
        except Exception as exc:
            last_error = exc
    else:
        failed = ROOT / "encoder_outputs" / "failed_raw" / f"{chapter_id}.txt"
        write_text(failed, raw)
        raise RuntimeError(f"Failed to parse encoder JSON for {chapter_id}; raw saved to {failed}") from last_error
    data["_meta"] = {"chapter_id": chapter_id, "source_file": path.name}
    out = ROOT / "encoder_outputs" / f"{chapter_id}.json"
    write_text(out, json.dumps(data, ensure_ascii=False, indent=2))
    for action in data.get("actions", []):
        append_action(action, chapter_id)
    snapshot_state(chapter_id)
    print(f"encoded {chapter_id}: {path.name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--end", type=int, default=5)
    args = ap.parse_args()
    for path in chapter_files():
        n = chapter_number(path)
        if args.start <= n <= args.end:
            encode_chapter(path)


if __name__ == "__main__":
    main()
