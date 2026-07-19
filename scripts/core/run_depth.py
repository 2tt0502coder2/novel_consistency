"""一层 depth 的完整编排：生成 op 候选 -> 粗筛48 -> 三阶段漏斗 -> 晋升 top1。

用法（在实验根目录，先 source long_text_consistency/.env）：
    python3 scripts/core/run_depth.py --depth 1

依赖同目录脚本：make_depth_from_parent.py / run_encoder.py /
run_decoder_candidate.py / evaluate_generation.py / score_aggregate.py。

make_depth_from_parent.py 是默认候选生成入口，候选编辑支持 add / replace / delete。

关键正确性点：
- 每换一个 encoder 候选，先重置 state/ + state_snapshots/ + encoder_outputs/，避免状态累积污染。
- decoder 只依赖 encoder_outputs + state_snapshots + 原文上一章，与其它候选的生成互不影响。
- 生成/评测支持 --skip-existing，脚本可中断后重跑续算。
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
EXP = SCRIPTS.parents[1]
DATA_ROOT = EXP / "long_text_consistency"
PY = sys.executable

sys.path.insert(0, str(SCRIPTS))
from score_aggregate import score  # 综合分公式（0.2E+0.2S+0.2F+0.4CEDscore）

try:
    from common import call_llm
except Exception:  # noqa: BLE001 - 深度分析是非关键路径，导入失败时保留主实验
    call_llm = None

SKILLS_ENCODER = DATA_ROOT / "skills" / "encoder_skill.md"

# (阶段名, 末章号, 保留数)；起始章固定为 2（decoder/eval），encoder 从 1 开始。
STAGES = [
    ("stage1a", 3, 24),   # 002-003, 48 -> 24
    ("stage1b", 6, 5),    # 002-006, 24 -> 5
    ("stage2", 11, 3),    # 002-011, 5 -> 3
    ("stage3", 16, 1),    # 002-016, 3 -> 1
]

RESET_DIRS = ["state/world", "state/factions", "state/characters", "state/logs",
              "state_snapshots", "encoder_outputs"]


def sh(cmd: list[str]) -> None:
    print("  $", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run(cmd, check=True)


def reset_state() -> None:
    for rel in RESET_DIRS:
        p = DATA_ROOT / rel
        if p.exists():
            shutil.rmtree(p)
        p.mkdir(parents=True, exist_ok=True)


def parent_skills(depth: int) -> tuple[Path, Path]:
    prev = EXP / "rounds" / f"depth_{depth - 1:02d}"
    if depth == 1:
        return prev / "encoder_skill.md", prev / "decoder_skill.md"
    return prev / "promoted_encoder_skill.md", prev / "promoted_decoder_skill.md"


def ensure_candidates(depth: int) -> Path:
    round_dir = EXP / "rounds" / f"depth_{depth:02d}"
    pruned = round_dir / "pruned_pairs.jsonl"
    if pruned.exists():
        print(f"[depth {depth}] pruned_pairs.jsonl 已存在，跳过候选生成")
        return pruned
    penc, pdec = parent_skills(depth)
    print(f"[depth {depth}] 生成候选 + LLM 粗筛 48 对 ...")
    sh([PY, str(SCRIPTS / "make_depth_from_parent.py"), "--depth", str(depth),
        "--parent-encoder", str(penc), "--parent-decoder", str(pdec),
        "--feedback-file", str(EXP / "logs" / "screening_policy.md")])
    return pruned


def load_pairs(pruned: Path) -> list[dict]:
    return [json.loads(l) for l in pruned.read_text(encoding="utf-8").splitlines() if l.strip()]


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def read_csv_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def composite_of(group: str, end: int) -> float | None:
    agg = DATA_ROOT / "eval_outputs" / "reference_only" / group / f"aggregate_002_{end:03d}.csv"
    if not agg.exists():
        return None
    with agg.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    exp_ch = end - 2 + 1
    for r in rows:
        if int(float(r.get("chapters") or 0)) == exp_ch and int(float(r.get("char_count") or 0)) > 0:
            return score(r)
    return None


def eval_pair(pair: dict, end: int) -> float | None:
    """生成+评测一对候选。judge JSON 偶发截断时跳过该对，不让整层 depth 中断。"""
    group = pair["group"]
    try:
        sh([PY, str(SCRIPTS / "run_decoder_candidate.py"),
            "--skill-file", pair["decoder_skill_file"], "--group", group,
            "--start", "2", "--end", str(end), "--skip-existing"])
        sh([PY, str(SCRIPTS / "evaluate_generation.py"),
            "--start", "2", "--end", str(end), "--groups", group,
            "--evidence-mode", "reference_only", "--run-name", group, "--skip-existing"])
    except subprocess.CalledProcessError as exc:
        print(f"  !! {pair.get('pair_id', group)} 生成/评测失败，跳过该对：{exc}", flush=True)
        return None
    return composite_of(group, end)


def run_stage(name: str, end: int, keep: int, pairs: list[dict], round_dir: Path) -> list[dict]:
    print(f"\n===== [{name}] 002-{end:03d}  {len(pairs)} 对 -> 保留 {keep} =====", flush=True)
    # 按 encoder 分组，避免为共享同一 encoder 的候选重复跑 encoder。
    by_enc: dict[str, list[dict]] = {}
    for p in pairs:
        by_enc.setdefault(p["encoder_skill_file"], []).append(p)

    scored: list[tuple[float, dict]] = []
    for enc_file, group_pairs in by_enc.items():
        reset_state()
        shutil.copyfile(enc_file, SKILLS_ENCODER)
        print(f"  -- encoder: {Path(enc_file).name}  (覆盖 {len(group_pairs)} 对)")
        sh([PY, str(SCRIPTS / "run_encoder.py"), "--start", "1", "--end", str(end)])
        for p in group_pairs:
            comp = eval_pair(p, end)
            if comp is None:
                print(f"  !! {p['pair_id']} 无有效聚合，跳过")
                continue
            scored.append((comp, p))
            print(f"  == {p['pair_id']}  Composite_J={comp:.4f}")

    scored.sort(key=lambda x: -x[0])
    # 写阶段分数表
    out = round_dir / f"{name}_scores.csv"
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rank", "pair_id", "group", "Composite_J", "encoder_candidate_id", "decoder_candidate_id"])
        for i, (c, p) in enumerate(scored, 1):
            w.writerow([i, p["pair_id"], p["group"], f"{c:.6f}", p["encoder_candidate_id"], p["decoder_candidate_id"]])
    print(f"  写出 {out.name}（{len(scored)} 个有效候选）")
    return [p for _, p in scored[:keep]]


def active_beam_score(depth: int) -> float:
    """当前 active beam 分数 = 上一层晋升节点的 Stage3 综合分；depth 1 无前置则为 -inf。"""
    if depth <= 1:
        return float("-inf")
    node = EXP / "rounds" / f"depth_{depth - 1:02d}" / "promoted_node.json"
    if not node.exists():
        return float("-inf")
    v = json.loads(node.read_text(encoding="utf-8")).get("stage3_composite_J")
    return float(v) if v is not None else float("-inf")


def promote(depth: int, top1: dict, comp: float, round_dir: Path) -> None:
    """本层 top1 超过 active beam：晋升它，promoted_* 指向该候选。"""
    shutil.copyfile(top1["encoder_skill_file"], round_dir / "promoted_encoder_skill.md")
    shutil.copyfile(top1["decoder_skill_file"], round_dir / "promoted_decoder_skill.md")
    (round_dir / "promoted_node.json").write_text(json.dumps({
        "depth": depth, "pair_id": top1["pair_id"], "group": top1["group"],
        "encoder_candidate_id": top1["encoder_candidate_id"],
        "decoder_candidate_id": top1["decoder_candidate_id"],
        "stage3_composite_J": comp,
        "improved": True, "failed_expansion": False,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[depth {depth}] 晋升 top1 = {top1['pair_id']}  Composite_J={comp:.4f}（> active beam）")


def carry_forward(
    depth: int,
    top1: dict,
    comp: float,
    active: float,
    round_dir: Path,
    stage_name: str = "stage3",
) -> None:
    """本层 top1 未超过 active beam：失败扩张。保留上一层节点作为本层 promoted，
    让下一层继续从 active beam 分支；同时记录被拒 top1，供恢复分析。"""
    penc, pdec = parent_skills(depth)  # = 上一层 promoted_*（depth1 则为 depth0 起点技能）
    shutil.copyfile(penc, round_dir / "promoted_encoder_skill.md")
    shutil.copyfile(pdec, round_dir / "promoted_decoder_skill.md")
    (round_dir / "promoted_node.json").write_text(json.dumps({
        "depth": depth,
        "carried_from_depth": depth - 1,
        "stage3_composite_J": active,        # active beam 分数原样带下去，保持单调
        "improved": False, "failed_expansion": True,
        "early_stopped": stage_name != "stage3",
        "early_stop_stage": stage_name if stage_name != "stage3" else None,
        "rejected_top1": {"pair_id": top1["pair_id"], "group": top1["group"],
                          "composite_J": comp,
                          "stage": stage_name,
                          "encoder_candidate_id": top1["encoder_candidate_id"],
                          "decoder_candidate_id": top1["decoder_candidate_id"]},
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    stage_note = "Stage3 top1" if stage_name == "stage3" else f"{stage_name} top1（早停）"
    print(f"\n[depth {depth}] 失败扩张：{stage_note} {top1['pair_id']} Composite_J={comp:.4f} "
          f"未超过 active beam={active:.4f}；保留上一层节点，从 active beam 继续。")


def _stage_rows(round_dir: Path) -> dict[str, list[dict]]:
    return {name: read_csv_rows(round_dir / f"{name}_scores.csv") for name, _, _ in STAGES}


def _candidate_maps(round_dir: Path) -> tuple[dict[str, dict], dict[str, dict], dict[str, dict]]:
    enc = {r["id"]: r for r in read_jsonl(round_dir / "encoder_candidates.jsonl")}
    dec = {r["id"]: r for r in read_jsonl(round_dir / "decoder_candidates.jsonl")}
    pairs = {r["pair_id"]: r for r in read_jsonl(round_dir / "pruned_pairs.jsonl")}
    return enc, dec, pairs


def _aggregate_metrics(group: str, end: int) -> dict | None:
    agg = DATA_ROOT / "eval_outputs" / "reference_only" / group / f"aggregate_002_{end:03d}.csv"
    rows = read_csv_rows(agg)
    exp_ch = end - 2 + 1
    for r in rows:
        if int(float(r.get("chapters") or 0)) == exp_ch and int(float(r.get("char_count") or 0)) > 0:
            out = dict(r)
            out["Composite_J"] = f"{score(r):.6f}"
            return out
    return None


def _rank_trajectory(pair_id: str, rows_by_stage: dict[str, list[dict]]) -> list[dict]:
    out = []
    for name, end, _ in STAGES:
        for row in rows_by_stage.get(name, []):
            if row.get("pair_id") == pair_id:
                out.append({
                    "stage": name,
                    "chapters": f"002-{end:03d}",
                    "rank": int(row["rank"]),
                    "Composite_J": float(row["Composite_J"]),
                })
                break
    return out


def _top_stage_table(rows_by_stage: dict[str, list[dict]], limit: int = 8) -> str:
    lines = ["| stage | rank | pair | Composite_J | encoder | decoder |", "|---|---:|---|---:|---|---|"]
    for name, _, _ in STAGES:
        for row in rows_by_stage.get(name, [])[:limit]:
            lines.append(
                f"| {name} | {row['rank']} | `{row['pair_id']}` | {float(row['Composite_J']):.6f} | "
                f"`{row['encoder_candidate_id']}` | `{row['decoder_candidate_id']}` |"
            )
    return "\n".join(lines)


def _trajectory_table(pair_ids: list[str], rows_by_stage: dict[str, list[dict]]) -> str:
    lines = ["| pair | stage1a | stage1b | stage2 | stage3 |", "|---|---:|---:|---:|---:|"]
    for pair_id in pair_ids:
        parts = []
        for name, _, _ in STAGES:
            found = next((r for r in rows_by_stage.get(name, []) if r.get("pair_id") == pair_id), None)
            if found:
                parts.append(f"#{found['rank']} / {float(found['Composite_J']):.4f}")
            else:
                parts.append("-")
        lines.append(f"| `{pair_id}` | " + " | ".join(parts) + " |")
    return "\n".join(lines)


def _completed_stage_names(rows_by_stage: dict[str, list[dict]]) -> list[str]:
    return [name for name, _, _ in STAGES if rows_by_stage.get(name)]


def _failure_memory(
    depth: int,
    comp: float,
    active: float,
    round_dir: Path,
    final_stage: str,
) -> tuple[str, list[str]]:
    """失败层的确定性复盘：把短程虚高/未达 active 的方向写成下一轮避坑记忆。"""
    rows_by_stage = _stage_rows(round_dir)
    completed = _completed_stage_names(rows_by_stage)
    if not completed:
        return "", []

    final_rows = rows_by_stage.get(final_stage, [])
    final_top = final_rows[0] if final_rows else {}
    notable: list[str] = []
    for name in completed:
        for row in rows_by_stage.get(name, [])[:5]:
            if row["pair_id"] not in notable:
                notable.append(row["pair_id"])

    trajectories = _trajectory_table(notable[:12], rows_by_stage)
    top_lines = _top_stage_table(rows_by_stage, limit=5)

    false_high: list[str] = []
    near_miss: list[str] = []
    for pair_id in notable:
        points = _rank_trajectory(pair_id, rows_by_stage)
        if not points:
            continue
        first = points[0]
        last = points[-1]
        drop = first["Composite_J"] - last["Composite_J"]
        if len(points) >= 2 and first["Composite_J"] > active and last["Composite_J"] <= active:
            false_high.append(
                f"- `{pair_id}`：{first['stage']} {first['Composite_J']:.4f} -> "
                f"{last['stage']} {last['Composite_J']:.4f}，短程高分未能跨阶段保持。"
            )
        elif 0 <= active - last["Composite_J"] <= 0.015:
            near_miss.append(
                f"- `{pair_id}`：{last['stage']} {last['Composite_J']:.4f}，接近但仍低于 active。"
            )
        elif drop >= 0.04:
            false_high.append(
                f"- `{pair_id}`：从 {first['Composite_J']:.4f} 下降到 {last['Composite_J']:.4f}，跨章节扩展退化明显。"
            )

    if not false_high:
        false_high.append("- 暂未识别到跨阶段完整轨迹中的典型短程虚高；但本层最高分仍未超过 active beam。")
    if not near_miss:
        near_miss.append("- 未发现足够接近 active beam 的稳定 near-miss 候选；下一轮应减少同类扩展。")

    delta = comp - active if active != float("-inf") else comp
    final_pair = final_top.get("pair_id", "")
    final_enc = final_top.get("encoder_candidate_id", "")
    final_dec = final_top.get("decoder_candidate_id", "")
    reason = (
        f"本层在 `{final_stage}` 停止：最高候选 `{final_pair}` 的 Composite_J={comp:.6f}，"
        f"未超过 active beam={active:.6f}（Δ={delta:+.6f}）。"
        if active != float("-inf")
        else f"本层在 `{final_stage}` 停止：最高候选 `{final_pair}` 的 Composite_J={comp:.6f}。"
    )

    policy_bullets = [
        f"- 避免重复 `{final_enc}` + `{final_dec}` 这类未超过 active 的组合；除非新增约束能直接修复长程退化。",
        "- 降权只在 Stage1A/Stage1B 局部高分、随章节变长即掉分的候选。",
        "- 下一轮粗筛优先选择能降低 CED/unsupported fact 的约束，而不是只优化局部顺序或实体覆盖。",
    ]
    if final_stage != "stage3":
        policy_bullets.insert(1, f"- `{final_stage}` top1 已不超过 active beam 时直接早停，不再期待 Stage3 反弹。")

    analysis = [
        "## Failure Memory",
        "",
        reason,
        "",
        "### Stage Top Rankings",
        "",
        top_lines,
        "",
        "### Notable Trajectories",
        "",
        trajectories,
        "",
        "### Short-Term Highs To Downrank",
        "",
        *false_high,
        "",
        "### Near Misses",
        "",
        *near_miss,
        "",
        "### Next Search Policy",
        "",
        *policy_bullets,
    ]
    return "\n".join(analysis), policy_bullets


def _analysis_evidence(depth: int, comp: float, active: float, improved: bool, round_dir: Path) -> tuple[str, str]:
    rows_by_stage = _stage_rows(round_dir)
    enc_map, dec_map, pair_map = _candidate_maps(round_dir)
    stage3 = rows_by_stage.get("stage3", [])
    top1_row = stage3[0] if stage3 else {}
    top_pair_id = top1_row.get("pair_id", "")
    top_pair = pair_map.get(top_pair_id, {})
    enc = enc_map.get(top1_row.get("encoder_candidate_id", ""), {})
    dec = dec_map.get(top1_row.get("decoder_candidate_id", ""), {})

    watch_ids: list[str] = []
    for name in ("stage1a", "stage1b", "stage2", "stage3"):
        for row in rows_by_stage.get(name, [])[:5]:
            if row["pair_id"] not in watch_ids:
                watch_ids.append(row["pair_id"])
    if top_pair_id and top_pair_id not in watch_ids:
        watch_ids.insert(0, top_pair_id)

    metrics = _aggregate_metrics(top1_row.get("group", ""), STAGES[-1][1]) if top1_row else None
    status = "improved/promoted" if improved else "failed expansion/carry-forward"
    delta = comp - active if active != float("-inf") else comp
    facts = [
        f"depth: {depth}",
        f"status: {status}",
        f"stage3_top1: {top_pair_id}",
        f"stage3_top1_composite_J: {comp:.6f}",
        f"previous_active_beam_composite_J: {'-inf' if active == float('-inf') else f'{active:.6f}'}",
        f"delta_vs_active: {delta:+.6f}",
        "",
        "top1_pair_metadata:",
        json.dumps(top_pair, ensure_ascii=False, indent=2),
        "",
        "top1_encoder_candidate:",
        json.dumps(enc, ensure_ascii=False, indent=2),
        "",
        "top1_decoder_candidate:",
        json.dumps(dec, ensure_ascii=False, indent=2),
        "",
        "top1_stage3_metrics:",
        json.dumps(metrics or {}, ensure_ascii=False, indent=2),
        "",
        "stage_top_rankings:",
        _top_stage_table(rows_by_stage),
        "",
        "rank_trajectories_for_notable_pairs:",
        _trajectory_table(watch_ids[:12], rows_by_stage),
    ]
    policy_summary = (
        f"- 状态：{status}\n"
        f"- Stage3 top1：`{top_pair_id}`，Composite_J `{comp:.6f}`，Δ vs active `{delta:+.6f}`\n"
        f"- 组合：enc=`{top1_row.get('encoder_candidate_id', '')}` + dec=`{top1_row.get('decoder_candidate_id', '')}`"
    )
    return "\n".join(facts), policy_summary


def write_deep_analysis(depth: int, comp: float, active: float, improved: bool, round_dir: Path) -> None:
    """LLM 反向分析：只分析成功晋升节点，解释为什么它值得作为下一轮核心方向。

    这是非关键路径：任何异常只写 warn，不影响 promoted_node、summary 或下一 depth。
    """
    if not improved:
        print("[info] 本层未晋升，跳过 LLM 深度分析；保留基础失败扩张记录")
        return
    if call_llm is None:
        print("[warn] 深度分析跳过：common.call_llm 不可用")
        return

    evidence, policy_summary = _analysis_evidence(depth, comp, active, improved, round_dir)
    system = (
        "你是长文本一致性联合 beam search 实验的研究分析员。你只基于给定的结构化事实做诊断，"
        "不要编造未给出的实验结果。你的目标是判断本 depth 的候选方向是否真的有价值，"
        "尤其要区分短程筛选高分和长程 Stage3 稳定收益。"
    )
    user = f"""下面是 depth {depth:02d} 的完整验证事实。请写一份中文研究笔记，保存给下一轮搜索使用。

要求：
1. 先给出本层结论：为什么这个晋升节点值得作为下一轮核心方向，以及可信度。
2. 分析 Stage1A/Stage1B/Stage2/Stage3 的排名轨迹：说明它是否是稳定晋升，而不是短程虚高。
3. 分析晋升 top1 的 encoder 修改和 decoder 修改是否真正兼容：decoder 是否能消费 encoder 的结构。
4. 分析指标分解：EntityRecall、SummaC、FActScore、CED 对 Composite_J 的贡献或拖累。
5. 给出下一层粗筛建议：如何围绕这个成功方向做 exploit/轻量变体/必要对照。
6. 最后给出一个不超过 6 条的 “Policy Delta”，用于追加进 screening_policy.md。
7. 不要输出寒暄，不要说“根据提供的信息”。

结构化事实：
```text
{evidence}
```
"""
    try:
        text = call_llm(system, user, max_tokens=4096, temperature=0.15).strip()
    except Exception as exc:  # noqa: BLE001 - 不能让分析调用中断主实验
        print(f"[warn] 深度分析 LLM 调用失败，已保留基础 analysis：{exc}")
        return
    if not text:
        print("[warn] 深度分析 LLM 返回为空，已保留基础 analysis")
        return

    (round_dir / "analysis_deep.md").write_text(text.rstrip() + "\n", encoding="utf-8")
    policy = EXP / "logs" / "screening_policy.md"
    with policy.open("a", encoding="utf-8") as f:
        f.write(
            f"\n## Depth {depth:02d} Deep Feedback（LLM 反向分析摘要）\n\n"
            f"{policy_summary}\n\n"
            "详见本层 `analysis_deep.md`。下一层粗筛应优先吸收其中的 Policy Delta，"
            "但仍以 Stage3 15章结果作为唯一晋升依据。\n"
        )
    print(f"[depth {depth}] 写出 analysis_deep.md（LLM 反向分析）")


def finalize_depth(
    depth: int,
    comp: float,
    active: float,
    improved: bool,
    round_dir: Path,
    final_stage: str = "stage3",
) -> None:
    """写 analysis.md 并把该层反馈追加进 logs/screening_policy.md（闭环累积）。"""
    scores_csv = round_dir / f"{final_stage}_scores.csv"
    top3 = []
    if scores_csv.exists():
        with scores_csv.open(encoding="utf-8") as f:
            top3 = list(csv.DictReader(f))[:3]
    if improved:
        status = "晋升(improved)"
    elif final_stage == "stage3":
        status = "失败扩张(carry-forward)"
    else:
        status = f"早停失败扩张({final_stage} top1 <= active beam)"
    delta = comp - active if active != float("-inf") else comp
    lines = [f"# Depth {depth:02d} Analysis", "",
             f"- 结果：{status}", f"- {final_stage} top1 Composite_J：{comp:.6f}",
             f"- 上一层 active beam：{'-inf' if active==float('-inf') else f'{active:.6f}'}",
             f"- Δ vs active beam：{delta:+.6f}", "", f"## {final_stage} Top3", ""]
    for r in top3:
        lines.append(f"- {r['pair_id']}: J={r['Composite_J']}  enc={r['encoder_candidate_id']}  dec={r['decoder_candidate_id']}")
    failure_block = ""
    failure_policy: list[str] = []
    if not improved:
        failure_block, failure_policy = _failure_memory(depth, comp, active, round_dir, final_stage)
        if failure_block:
            lines.extend(["", failure_block])
    (round_dir / "analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    policy = EXP / "logs" / "screening_policy.md"
    block = [f"\n## Depth {depth:02d} Feedback（自动记录）", "",
             f"- 状态：{status}", f"- {final_stage} top1 Composite_J：{comp:.6f}（Δ vs active {delta:+.6f}）"]
    if top3:
        t = top3[0]
        block.append(f"- 本层最佳组合：enc=`{t['encoder_candidate_id']}` + dec=`{t['decoder_candidate_id']}`")
    if failure_policy:
        block.append("- 失败记忆：")
        block.extend(failure_policy)
    else:
        block.append("- 下一层粗筛：优先保留能继承本层最佳方向的组合；对无结果落地/扩大无证据因果的修改降权。")
    with policy.open("a", encoding="utf-8") as f:
        f.write("\n".join(block) + "\n")
    write_deep_analysis(depth, comp, active, improved, round_dir)


def record_summary(depth: int, top1: dict, comp: float, beam: float, improved: bool) -> None:
    """把本层结果追加到 results/depth_summary.csv（用于最终画 active-beam 曲线）。"""
    out = EXP / "results" / "depth_summary.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    new = not out.exists()
    with out.open("a", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["depth", "top1_pair", "top1_composite_J", "improved",
                        "active_beam_composite_J", "encoder_candidate_id", "decoder_candidate_id"])
        w.writerow([depth, top1["pair_id"], f"{comp:.6f}", int(improved), f"{beam:.6f}",
                    top1["encoder_candidate_id"], top1["decoder_candidate_id"]])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", type=int, required=True)
    args = ap.parse_args()
    depth = args.depth
    round_dir = EXP / "rounds" / f"depth_{depth:02d}"
    round_dir.mkdir(parents=True, exist_ok=True)

    pruned = ensure_candidates(depth)
    pairs = load_pairs(pruned)
    print(f"[depth {depth}] 载入 {len(pairs)} 个候选对")

    active = active_beam_score(depth)
    for name, end, keep in STAGES:
        pairs = run_stage(name, end, keep, pairs, round_dir)
        if not pairs:
            print(f"[depth {depth}] {name} 后无候选，终止")
            return
        top1 = pairs[0]
        comp = composite_of(top1["group"], end)
        if comp is None:
            print(f"[depth {depth}] {name} top1 无有效综合分，终止")
            return
        if active != float("-inf") and comp <= active:
            carry_forward(depth, top1, comp, active, round_dir, stage_name=name)
            record_summary(depth, top1, comp, active, improved=False)
            finalize_depth(depth, comp, active, improved=False, round_dir=round_dir, final_stage=name)
            return

    top1 = pairs[0]
    comp = composite_of(top1["group"], STAGES[-1][1])
    if comp is None:
        print(f"[depth {depth}] Stage3 top1 无有效综合分，终止")
        return

    # active-beam 门控：只有超过当前 active beam 才晋升，否则失败扩张、保留上一层节点。
    improved = comp > active
    if improved:
        promote(depth, top1, comp, round_dir)
    else:
        carry_forward(depth, top1, comp, active, round_dir, stage_name="stage3")
    record_summary(depth, top1, comp, comp if improved else active, improved)
    finalize_depth(depth, comp, active, improved, round_dir, final_stage="stage3")


if __name__ == "__main__":
    main()
