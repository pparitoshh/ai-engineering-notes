"""LLM access for the pipeline: key resolution + Groq->NVIDIA fallback chain.

Security rules (his rule, enforced here):
- Keys are read at runtime from sibling app .env.local files or ~/.nvidia/api-key.
- Keys are never returned, printed, logged or embedded in error messages.
"""
from __future__ import annotations

import base64
import json
import os
import re
from pathlib import Path
from urllib import error as urlerror
from urllib import request as urlreq

from .common import PIPELINE_DIR, load_config

_TIMEOUT_S = 300
_TIMEOUT_RETRIES = 1  # one timeout retry per key before moving on


def _parse_env_file(path: Path) -> dict:
    out = {}
    try:
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip().strip('"').strip("'")
    except OSError:
        pass
    return out


def resolve_key(step: dict) -> str | None:
    """Find the API key for a step without ever echoing it (first candidate)."""
    for k in resolve_keys(step):
        return k
    return None


def resolve_keys(step: dict) -> list[str]:
    """All candidate keys for a step, in resolution order.

    A sibling .env.local's key may be stale/rotated while another app's copy is
    valid, so every env-file candidate is returned and the chain tries each.
    """
    out: list[str] = []
    env_name = step.get("key_env")
    if env_name and os.environ.get(env_name):
        out.append(os.environ[env_name].strip())
    for rel in load_config().get("key_search_paths", []):
        p = (PIPELINE_DIR / rel).resolve()
        if env_name:
            val = _parse_env_file(p).get(env_name, "")
            if val:
                out.append(val)
    key_file = step.get("key_file")
    if key_file:
        p = Path(key_file).expanduser()
        try:
            val = p.read_text().strip()
            if val:
                out.append(val)
        except OSError:
            pass
    return list(dict.fromkeys(k for k in out if k))


class LLMError(RuntimeError):
    status: int | None = None
    retry_after: float | None = None
    daily_cap: bool = False

    def __init__(self, message: str, status: int | None = None, retry_after: float | None = None):
        super().__init__(message)
        self.status = status
        self.retry_after = retry_after


def _strip_fence(text: str) -> str:
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    return m.group(1) if m else text


def flatten_messages(messages: list[dict]) -> str:
    """Flatten OpenAI-style messages into one text prompt (CLI chains)."""
    parts = []
    for m in messages:
        content = m.get("content")
        if isinstance(content, str):
            parts.append(f"[{m.get('role', 'user').upper()}]\n{content}")
        else:
            parts.append(f"[{m.get('role', 'user').upper()}]\n{json.dumps(content)}")
    return "\n\n".join(parts)


def cli_run(step: dict, messages: list[dict]) -> str:
    """CLI-backed chain step (e.g. opencode run -m <model>, prompt on stdin)."""
    import subprocess
    bin_path = os.path.expanduser(step.get("bin", "~/.opencode/bin/opencode"))
    argv = [bin_path, "run", "-m", step["model"]]
    proc = subprocess.run(argv, input=flatten_messages(messages),
                          capture_output=True, text=True, timeout=600)
    out = (proc.stdout or "").strip()
    if not out:
        raise LLMError(
            f"cli {step['model']} empty output rc={proc.returncode} "
            f"{(proc.stderr or '')[:200]}")
    return out


def _extract_json(text: str):
    """Parse model output as JSON, tolerating fences and surrounding prose."""
    t = text.strip()
    try:
        return json.loads(_strip_fence(t))
    except (json.JSONDecodeError, ValueError):
        pass
    # last balanced {...} or [...] block
    for opener, closer in (("{", "}"), ("[", "]")):
        start = t.find(opener)
        if start == -1:
            continue
        depth = 0
        for i in range(start, len(t)):
            if t[i] == opener:
                depth += 1
            elif t[i] == closer:
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(t[start:i + 1])
                    except (json.JSONDecodeError, ValueError):
                        break
    raise LLMError("model did not return parseable JSON")


def _post(base: str, payload: dict, key: str) -> dict:
    req = urlreq.Request(
        base.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json",
                 "User-Agent": "studium-pipeline/1.0",
                 "Authorization": f"Bearer {key}"},
        method="POST",
    )
    try:
        with urlreq.urlopen(req, timeout=_TIMEOUT_S) as resp:
            body = json.loads(resp.read().decode())
    except urlreq.HTTPError as e:  # 429s must expose retry-after to the caller
        ra = e.headers.get("retry-after") if e.headers else None
        try:
            ra_f = float(ra) if ra else None
        except ValueError:
            ra_f = None
        try:
            body_txt = e.read().decode(errors="ignore")[:400].lower()
        except Exception:  # noqa: BLE001
            body_txt = ""
        err = LLMError(f"HTTP {e.code} {str(e)[:120]}", status=e.code, retry_after=ra_f)
        # daily-cap 429s never recover within a run: fall through to the next model
        err.daily_cap = e.code == 429 and any(
            s in body_txt for s in ("per day", "tokens per day", "daily", "tpd"))
        raise err from None
    if body.get("error"):
        raise LLMError(str(body["error"].get("message") or body["error"])[:300])
    content = body["choices"][0]["message"]["content"]
    if body["choices"][0]["message"].get("reasoning_content"):
        content = content
    return content


def _image_data_url(path: Path) -> str:
    ext = {".jpg": "jpeg", ".jpeg": "jpeg", ".png": "png", ".webp": "webp"}.get(path.suffix.lower(), "jpeg")
    data = base64.b64encode(path.read_bytes()).decode()
    return f"data:image/{ext};base64,{data}"


def chat_json(messages: list[dict], chain_name: str = "text", max_tokens: int = 4000):
    """Run the fallback chain until one model returns parseable JSON.

    messages: OpenAI-style [{role, content}]; content may be a list of
    {type: text|image_url, ...} parts for vision models.
    Free-tier discipline: retries 429s honoring retry-after (twice per step)
    before moving to the next model in the chain.
    Returns (parsed_json, model_used).
    """
    cfg = load_config()["llm"]
    steps = cfg[chain_name]
    errors = []
    for step in steps:
        if step.get("cli"):  # CLI-backed step (no HTTP key resolution)
            try:
                content = cli_run(step, messages)
                parsed = _extract_json(content)
                if not isinstance(parsed, dict):
                    raise ValueError(
                        f"model returned {type(parsed).__name__}, not an object")
                return parsed, step["model"]
            except Exception as e:  # noqa: BLE001
                errors.append(f"{step['model']}: {str(e)[:200]}")
                continue
        keys = resolve_keys(step)
        if not keys:
            errors.append(f"{step['model']}: no key found")
            continue
        payload = {
            "model": step["model"],
            "messages": messages,
            "max_tokens": max_tokens,
            **(step.get("extra") or {}),
        }
        for ki, key in enumerate(keys):
            for attempt in range(3):
                try:
                    content = _post(step["base"], payload, key)
                    if not isinstance(content, str):
                        content = json.dumps(content)
                    parsed = _extract_json(content)
                    if parsed is None:
                        raise ValueError("model returned null content")
                    if not isinstance(parsed, dict):
                        raise ValueError(
                            f"model returned {type(parsed).__name__}, not an object")
                    return parsed, step["model"]
                except Exception as e:  # noqa: BLE001 - fall through
                    msg = getattr(e, "reason", None) or getattr(e, "message", None) or str(e)
                    status = getattr(e, "status", None)
                    ra = getattr(e, "retry_after", None)
                    timed_out = isinstance(e, (urlerror.URLError, TimeoutError)) or \
                        "timed out" in str(msg).lower()
                    if status == 401:
                        errors.append(f"{step['model']}: key #{ki + 1} rejected (invalid)")
                        break  # stale key -> next candidate, not a retry
                    if status == 429 and getattr(e, "daily_cap", False):
                        errors.append(f"{step['model']}: daily token cap (429) -> next model")
                        break  # no retry: the cap will not reset within this run
                    if status == 429 and attempt < 2:
                        import time
                        # cap in-chain backoff: a huge retry-after would stall the
                        # whole fallback chain; move to the next model instead
                        wait = min(ra if ra and ra > 0 else [15, 30][attempt], 20)
                        time.sleep(wait)
                        continue
                    if timed_out and attempt < _TIMEOUT_RETRIES:
                        continue  # one timeout retry per key
                    errors.append(f"{step['model']}: {str(msg)[:200]}")
                    break
    raise LLMError("all models failed -> " + " | ".join(errors))


def transcribe_image(image_path: str) -> tuple[str, str]:
    """Horarium-style verbatim transcription of one page image."""
    prompt = (
        "You transcribe a photo of a study-material page (book page, printed or "
        "handwritten notes). Read it VERBATIM and return ONLY JSON: "
        '{"lines": ["<one line as written>"]}.\n'
        "Rules:\n"
        "- One array item per written line, in reading order (top to bottom).\n"
        "- Keep headings, formulas and numbers exactly as written; tolerate messy "
        "handwriting, use your best reading.\n"
        "- Ignore page decorations, page numbers, watermarks and anything that is "
        "not content.\n"
        "- Do NOT invent lines, do NOT normalize or fix spelling, do NOT merge or split lines.\n"
        "If the image contains no readable content, return {\"lines\": []}."
    )
    messages = [{
        "role": "user",
        "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": _image_data_url(Path(image_path))}},
        ],
    }]
    parsed, model = chat_json(messages, chain_name="vision", max_tokens=4000)
    lines = parsed.get("lines", []) if isinstance(parsed, dict) else []
    text = "\n".join(str(l).strip() for l in lines if str(l).strip())
    return text, model
