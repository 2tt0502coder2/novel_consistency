from __future__ import annotations

import json
import os
import re
import shutil
import time
import urllib.error
import urllib.request
from pathlib import Path


EXPERIMENT_ROOT = Path(__file__).resolve().parents[2]
ROOT = EXPERIMENT_ROOT / "long_text_consistency"


BASIC_INFO = """小说类型信息，开始之前手动指定
是否是架空小说【否】
如果是架空小说，小说架空的是什么世界？【NA】
如果不是架空小说，小说是否有近似的时代背景？【中国古代】
小说类型【仙侠/武侠】
小说背景【东方】
小说时代【封建时代】
语言风格【金庸古龙】
描述视角【第三人称】"""


API_SANITIZE_REPLACEMENTS = {
    "临幸": "亲近",
    "凝脂美玉": "美貌",
    "慢慢调教": "慢慢相处",
    "裆部": "身体状况",
    "裤裆里的鸟是大是小，是好是坏": "品性如何",
    "胸脯": "怀中",
    "丰满": "温柔",
    "同床共枕": "亲密相处",
    "跟姐一起睡": "多陪陪姐姐",
    "躺一张床上": "小时候亲密相处",
    "你的手不是按在姐姐这里": "你总是黏着姐姐",
    "啃咬": "亲昵地亲了",
    "香艳嘴唇": "亲昵举动",
    "艳情禁书": "闲书",
    "裸露胸部": "人物细节",
    "裸露": "显露",
    "胸部": "身体部位",
    "胸": "怀",
    "杀人放火": "强力冲突",
    "大开杀戒": "采取激烈行动",
    "刺杀": "袭击",
    "杀机": "敌意",
    "杀了我": "伤害我",
    "杀": "击败",
    "血": "冲突",
    "砍": "交锋",
    "斩": "交锋",
    "腰腹": "身侧",
    "青楼": "乐坊",
    "死": "亡",
    "尸": "遗体",
    "阴间": "地下",
}


def sanitize_for_api(text: str) -> str:
    """Normalize source text before sending it to hosted LLM APIs."""
    for source, target in API_SANITIZE_REPLACEMENTS.items():
        text = text.replace(source, target)
    return text


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def safe_name(name: str) -> str:
    name = re.sub(r"[\\/:*?\"<>|]", "_", name.strip())
    return name[:80] or "unknown"


def load_skill(name: str) -> str:
    return read_text(ROOT / "skills" / name)


def load_state_text(state_root: Path | None = None) -> str:
    state_root = state_root or (ROOT / "state")
    parts = []
    for label, path in [
        ("世界观", state_root / "world"),
        ("势力", state_root / "factions"),
        ("人物", state_root / "characters"),
    ]:
        files = sorted(path.glob("*.md"))
        if not files:
            parts.append(f"## {label}\nNull")
            continue
        body = []
        for f in files:
            body.append(f"### {f.stem}\n{read_text(f)}")
        parts.append(f"## {label}\n" + "\n\n".join(body))
    return "\n\n".join(parts)


def snapshot_state(chapter_id: str) -> None:
    src = ROOT / "state"
    dst = ROOT / "state_snapshots" / f"after_{chapter_id}"
    if dst.exists():
        shutil.rmtree(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dst)


def extract_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?", "", text).strip()
        text = re.sub(r"```$", "", text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            raise
        return json.loads(m.group(0))


def call_llm(system: str, user: str, max_tokens: int = 4096, temperature: float = 0.2) -> str:
    provider = os.environ.get("LLM_PROVIDER", "anthropic").lower()
    if provider == "openai":
        return call_openai_compatible(system, user, max_tokens=max_tokens, temperature=temperature)
    return call_anthropic(system, user, max_tokens=max_tokens, temperature=temperature)


def call_anthropic(system: str, user: str, max_tokens: int = 4096, temperature: float = 0.2) -> str:
    base_url = os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com").rstrip("/")
    token = os.environ.get("ANTHROPIC_AUTH_TOKEN") or os.environ.get("ANTHROPIC_API_KEY")
    model = os.environ.get("CODEX_MODEL", "claude-sonnet-4-5")
    if not token:
        raise RuntimeError("Missing ANTHROPIC_AUTH_TOKEN or ANTHROPIC_API_KEY in environment.")

    url = f"{base_url}/v1/messages"
    payload = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "system": system,
        "messages": [{"role": "user", "content": user}],
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        method="POST",
        headers={
            "content-type": "application/json",
            "x-api-key": token,
            "anthropic-version": "2023-06-01",
        },
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                obj = json.loads(resp.read().decode("utf-8"))
            return "".join(block.get("text", "") for block in obj.get("content", []))
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))


def call_openai_compatible(system: str, user: str, max_tokens: int = 4096, temperature: float = 0.2) -> str:
    base_url = (
        os.environ.get("OPENAI_BASE_URL")
        or os.environ.get("ANTHROPIC_BASE_URL")
        or "https://api.openai.com"
    ).rstrip("/")
    token = (
        os.environ.get("OPENAI_API_KEY")
        or os.environ.get("ANTHROPIC_AUTH_TOKEN")
        or os.environ.get("ANTHROPIC_API_KEY")
    )
    model = os.environ.get("CODEX_MODEL", os.environ.get("OPENAI_MODEL", "gpt-4o-mini"))
    if not token:
        raise RuntimeError("Missing OPENAI_API_KEY or ANTHROPIC_AUTH_TOKEN in environment.")

    # 可选、opt-in：当 DISABLE_THINKING 置真时，向兼容端点传 enable_thinking=false
    # （用于 SiliconFlow 的 Qwen3 等，关闭推理模式以提速）。默认不设置，行为与原来一致。
    disable_thinking = os.environ.get("DISABLE_THINKING", "").lower() in ("1", "true", "yes")

    try:
        import httpx
        from openai import OpenAI

        client = OpenAI(
            api_key=token,
            base_url=base_url,
            http_client=httpx.Client(trust_env=False, timeout=180.0),
        )
        kwargs = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": temperature,
            "top_p": 0.95,
            "stream": False,
            "stop": None,
            "frequency_penalty": 0,
            "presence_penalty": 0,
        }
        if disable_thinking:
            kwargs["extra_body"] = {"enable_thinking": False}
        last_error = None
        for attempt in range(3):
            try:
                try:
                    completion = client.chat.completions.create(
                        max_completion_tokens=max_tokens,
                        **kwargs,
                    )
                except TypeError:
                    completion = client.chat.completions.create(
                        max_tokens=max_tokens,
                        **kwargs,
                    )
                break
            except Exception as exc:
                last_error = exc
                if attempt == 2:
                    raise
                time.sleep(2 * (attempt + 1))
        message = completion.choices[0].message
        return (message.content or "").strip()
    except ImportError:
        pass

    if base_url.endswith("/v1"):
        url = f"{base_url}/chat/completions"
    else:
        url = f"{base_url}/v1/chat/completions"
    payload = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        **({"enable_thinking": False} if disable_thinking else {}),
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        method="POST",
        headers={
            "content-type": "application/json",
            "authorization": f"Bearer {token}",
        },
    )
    timeout = float(os.environ.get("LLM_HTTP_TIMEOUT", "300"))
    max_attempts = int(os.environ.get("LLM_MAX_RETRIES", "8"))
    base_sleep = float(os.environ.get("LLM_RETRY_BASE_SLEEP", "8"))
    max_sleep = float(os.environ.get("LLM_RETRY_MAX_SLEEP", "90"))
    for attempt in range(max_attempts):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                obj = json.loads(resp.read().decode("utf-8"))
            return obj["choices"][0]["message"]["content"]
        except urllib.error.HTTPError as exc:
            if attempt == max_attempts - 1:
                raise
            if exc.code == 429:
                retry_after = exc.headers.get("retry-after") if exc.headers else None
                sleep_s = float(retry_after) if retry_after else min(max_sleep, base_sleep * (2**attempt))
            else:
                sleep_s = min(max_sleep, 2 * (attempt + 1))
            time.sleep(sleep_s)
        except Exception:
            if attempt == max_attempts - 1:
                raise
            time.sleep(min(max_sleep, 2 * (attempt + 1)))


def append_action(action: dict, chapter_id: str) -> None:
    atype = action.get("type", "")
    entity = safe_name(str(action.get("entity", "unknown")))
    content = str(action.get("content", "")).strip()
    if not content:
        return
    if atype.endswith("worldview"):
        target = ROOT / "state" / "world" / f"{entity}.md"
    elif atype.endswith("faction"):
        target = ROOT / "state" / "factions" / f"{entity}.md"
    elif atype.endswith("character"):
        target = ROOT / "state" / "characters" / f"{entity}.md"
    else:
        target = ROOT / "state" / "logs" / "unknown_actions.md"
    old = target.read_text(encoding="utf-8") if target.exists() else ""
    marker = f"\n\n## {chapter_id}\n{content}\n"
    write_text(target, old + marker)


def chapter_files() -> list[Path]:
    return sorted((ROOT / "chapters").glob("第*章_*.txt"))


def chapter_number(path: Path) -> int:
    m = re.search(r"第(\d+)章", path.name)
    if not m:
        raise ValueError(path)
    return int(m.group(1))
