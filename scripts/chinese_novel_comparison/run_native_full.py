#!/usr/bin/env python3
"""chinese-novelist 原生完整框架：Phase2 规划 + Phase3 串行写作，不用本实验 encoder/decoder 框架。"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

BASE = Path(__file__).resolve().parent
EXP = BASE.parents[1]
DATA_ROOT = EXP / "long_text_consistency"
CORE_SCRIPTS = EXP / "scripts" / "core"
PY = sys.executable

sys.path.insert(0, str(CORE_SCRIPTS))

from common import BASIC_INFO, call_llm, chapter_files, chapter_number, read_text, sanitize_for_api, write_text  # noqa: E402
from score_aggregate import score  # noqa: E402

CONFIG = json.loads((BASE / "config.json").read_text(encoding="utf-8"))
GROUP = CONFIG["group"]
RUN_NAME = CONFIG["run_name"]
GEN_MODEL = CONFIG["generator_model"]
JUDGE_MODEL = CONFIG["judge_model"]
PROJECT = BASE / "project"
OUT_EVAL = DATA_ROOT / "outputs" / GROUP


def load_skill_bundle(skill_ref: str) -> str:
    candidates = [
        DATA_ROOT / "skills" / skill_ref,
        DATA_ROOT / "skills" / "skill_comparison" / skill_ref,
    ]
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        raise FileNotFoundError(
            f"Missing skill bundle {skill_ref!r}. Expected one of: "
            + ", ".join(str(p) for p in candidates)
        )
    if path.is_file():
        return read_text(path)
    parts = [read_text(path / "SKILL.md")]
    md_files = sorted(p for p in path.rglob("*.md") if p.name != "SKILL.md")
    for md in md_files:
        rel = md.relative_to(path)
        parts.append(f"\n\n---\n\n# Dependency: {rel}\n\n{read_text(md)}")
    return "\n".join(parts)


def parse_files(raw: str) -> dict[str, str]:
    out: dict[str, str] = {}
    pattern = re.compile(r"===FILE:([^=]+)===\s*", re.MULTILINE)
    parts = pattern.split(raw)
    if len(parts) < 3:
        raise ValueError("Model output missing ===FILE:...=== blocks")
    it = iter(parts[1:])
    for name, content in zip(it, it):
        out[name.strip()] = content.strip()
    return out


def chapter_title(path: Path) -> str:
    stem = path.stem
    if "章_" in stem:
        return stem.split("章_", 1)[1]
    return stem


def reference_hints(start: int, end: int) -> str:
    files = {chapter_number(p): p for p in chapter_files()}
    chunks = []
    for n in range(start, end + 1):
        path = files[n]
        text = sanitize_for_api(read_text(path))
        chunks.append(
            f"### 第{n:03d}章 {chapter_title(path)}\n"
            f"开头片段：\n{text[:900]}\n"
        )
    return "\n".join(chunks)


def extract_body(md: str) -> str:
    if "## 正文" in md:
        body = md.split("## 正文", 1)[1]
        for stop in ("## 章节备注", "\n---\n## "):
            if stop in body:
                body = body.split(stop, 1)[0]
        return body.strip()
    return md.strip()


def run_phase2(system: str, ch1_text: str, hints: str, end: int) -> None:
    files = {chapter_number(p): p for p in chapter_files()}
    titles = {n: chapter_title(files[n]) for n in range(1, end + 1)}

    # Phase2a: 人物档案（限制篇幅，避免 token 截断）
    user_a = f"""执行 chinese-novelist Phase 2 的第 1 步：生成 `00-人物档案.md`。
只写本章线（第1–{end}章）会出现的 **8–12 个核心角色**，不要重复罗列配角。
使用 character-template.md 格式。不要提问。

小说：雪中悍刀行（武侠）。{BASIC_INFO}

第1章正文参考：
{sanitize_for_api(ch1_text[:2500])}

原文章节参考：
{hints[:12000]}

只输出：
===FILE:00-人物档案.md===
（完整内容）
"""
    raw_a = call_llm(system, user_a, max_tokens=4096, temperature=0.3)
    (PROJECT / "phase2a_raw.txt").write_text(raw_a, encoding="utf-8")
    try:
        profiles = parse_files(raw_a)["00-人物档案.md"]
    except Exception:
        print("phase2a output missing FILE marker; using raw output as 00-人物档案.md")
        profiles = raw_a.strip()
    write_text(PROJECT / "00-人物档案.md", profiles)

    # Phase2b: 大纲
    title_rows = "\n".join(
        f"| 第{n}章 | {titles[n]} | （按原文章节填写） | | | | | |"
        for n in range(1, end + 1)
    )
    user_b = f"""执行 chinese-novelist Phase 2 的第 2 步：生成 `01-大纲.md`。
使用 outline-template.md。必须为第 1–{end} 章填写完整表格行（标题已给出）。
第1章标记为已完成，第2–{end}章为待写。不要提问。

人物档案：
{profiles[:8000]}

原文章节参考：
{hints[:14000]}

章节标题骨架：
{title_rows}

只输出：
===FILE:01-大纲.md===
（完整内容）
"""
    raw_b = call_llm(system, user_b, max_tokens=6144, temperature=0.3)
    (PROJECT / "phase2b_raw.txt").write_text(raw_b, encoding="utf-8")
    try:
        outline = parse_files(raw_b)["01-大纲.md"]
    except Exception:
        print("phase2b output missing FILE marker; using raw output as 01-大纲.md")
        outline = raw_b.strip()
    write_text(PROJECT / "01-大纲.md", outline)

    # Phase2c: 写作计划 JSON（程序生成，符合 skill 结构）
    chapters = []
    for n in range(1, end + 1):
        chapters.append(
            {
                "chapterNumber": n,
                "title": titles[n],
                "filePath": f"第{n:02d}章-{titles[n]}.md",
                "status": "completed" if n == 1 else "pending",
                "wordCount": len(ch1_text) if n == 1 else None,
                "wordCountPass": True if n == 1 else None,
                "retryCount": 0,
            }
        )
    plan = {
        "version": 1,
        "novelName": "雪中悍刀行",
        "projectPath": str(PROJECT),
        "totalChapters": end,
        "minWordsPerChapter": 3000,
        "createdAt": datetime.now().isoformat(),
        "updatedAt": datetime.now().isoformat(),
        "status": "in_progress",
        "writingMode": "serial",
        "chapters": chapters,
    }
    write_text(PROJECT / "02-写作计划.json", json.dumps(plan, ensure_ascii=False, indent=2))
    write_text(PROJECT / "第01章-第一章 小二上酒.md", ch1_text.strip() + "\n")
    print("phase2 done: 00-人物档案.md, 01-大纲.md, 02-写作计划.json")


def load_project_file(name: str) -> str:
    return read_text(PROJECT / name)


def update_plan(chapter_n: int, title: str, word_count: int) -> None:
    plan = json.loads(load_project_file("02-写作计划.json"))
    for ch in plan.get("chapters", []):
        num = int(ch.get("chapterNumber", 0))
        if num == chapter_n:
            ch["status"] = "completed"
            ch["wordCount"] = word_count
            ch["wordCountPass"] = word_count >= 2500
            ch["title"] = title
            ch["filePath"] = f"第{chapter_n:02d}章-{title}.md"
    plan["updatedAt"] = datetime.now().isoformat()
    write_text(PROJECT / "02-写作计划.json", json.dumps(plan, ensure_ascii=False, indent=2))


def prev_body(n: int) -> str:
    if n == 2:
        return read_text(next(p for p in chapter_files() if chapter_number(p) == 1))
    prev_path = sorted(PROJECT.glob(f"第{n-1:02d}章-*.md"))[-1]
    return extract_body(read_text(prev_path))


def run_phase3_chapter(system: str, n: int, title: str) -> str:
    plan = load_project_file("02-写作计划.json")
    outline = load_project_file("01-大纲.md")[:12000]
    profiles = load_project_file("00-人物档案.md")[:6000]
    prev = sanitize_for_api(prev_body(n))

    user = f"""你正在执行 chinese-novelist **第三阶段：疯狂创作**（严格遵循 phase3-writing.md 与 chapter-template.md）。

当前章节：第 {n} 章《{title}》
要求：正文 **3000–5000 中文字**（不得低于 2500），展示而非讲述，结尾留悬念钩子。
不要向用户确认，不要输出计划或分析，不要创建额外文件列表。
只输出本章 markdown 文件全文（含章首引子与正文）。

===02-写作计划.json===
{plan}

===01-大纲.md===
{outline}

===00-人物档案.md===
{profiles}

===上一章正文===
{prev}

请按 chapter-template.md 结构输出 `第{n:02d}章-{title}.md` 的完整内容。
"""
    text = ""
    for attempt in range(3):
        retry = "" if attempt == 0 else (
            f"\n\n重要：上一版过短或不完整。请重写第{n}章，正文至少 2800 中文字，"
            "必须完整收束，保留原作关键人物与情节走向。"
        )
        text = call_llm(system, user + retry, max_tokens=8192, temperature=0.75)
        body = extract_body(text)
        if len(body) >= 1800:
            break
        print(f"  ch{n:02d} attempt {attempt+1} short ({len(body)} chars), retry")
        time.sleep(2)
    return text


def export_for_eval(start: int, end: int) -> None:
    OUT_EVAL.mkdir(parents=True, exist_ok=True)
    for n in range(start, end + 1):
        src = sorted(PROJECT.glob(f"第{n:02d}章-*.md"))[-1]
        body = extract_body(read_text(src))
        write_text(OUT_EVAL / f"第{n:03d}章_{GROUP}.txt", body.strip() + "\n")


def run_eval(start: int, end: int) -> None:
    cmd = [
        PY, str(CORE_SCRIPTS / "evaluate_generation.py"),
        "--start", str(start), "--end", str(end),
        "--groups", GROUP,
        "--evidence-mode", "reference_only",
        "--run-name", RUN_NAME,
    ]
    env = os.environ.copy()
    env["JUDGE_MODEL"] = JUDGE_MODEL
    subprocess.run(cmd, check=True, env=env)


def save_scores(start: int, end: int) -> dict:
    src = DATA_ROOT / "eval_outputs" / "reference_only" / RUN_NAME / f"aggregate_{start:03d}_{end:03d}.csv"
    rows = []
    expected = end - start + 1
    with src.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if int(float(row["chapters"])) != expected:
                continue
            if int(float(row.get("char_count") or 0)) <= 0:
                continue
            row["Composite_J"] = f"{score(row):.6f}"
            rows.append(row)
    if not rows:
        raise SystemExit(f"No rows in {src}")
    with (BASE / "scores.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    summary = rows[0]
    (BASE / "scores.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=2)
    ap.add_argument("--end", type=int, default=16)
    ap.add_argument("--skip-phase2", action="store_true")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    os.environ["CODEX_MODEL"] = GEN_MODEL
    os.environ.setdefault("DISABLE_THINKING", "1")
    PROJECT.mkdir(parents=True, exist_ok=True)

    files = {chapter_number(p): p for p in chapter_files()}
    titles = {n: chapter_title(files[n]) for n in range(1, args.end + 1)}

    if not args.eval_only:
        system = load_skill_bundle("chinese_novelist")
        print(f"loaded full bundle: {len(system)} chars, model={GEN_MODEL}")

        if not args.skip_phase2 or not (PROJECT / "02-写作计划.json").exists():
            hints = reference_hints(args.start, args.end)
            ch1 = read_text(files[1])
            run_phase2(system, ch1, hints, args.end)

        for n in range(args.start, args.end + 1):
            out_md = list(PROJECT.glob(f"第{n:02d}章-*.md"))
            if args.skip_existing and out_md:
                print(f"skip existing ch{n:02d}")
                continue
            title = titles[n]
            md = run_phase3_chapter(system, n, title)
            write_text(PROJECT / f"第{n:02d}章-{title}.md", md.strip() + "\n")
            body = extract_body(md)
            update_plan(n, title, len(body))
            print(f"phase3 ch{n:02d} done, body_chars={len(body)}")

        export_for_eval(args.start, args.end)

    run_eval(args.start, args.end)
    summary = save_scores(args.start, args.end)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
