"""
OpenAI-compatible proxy over a limited LLM API.

The upstream API limitations:
  - no multi-function calling
  - no native function/tool calling
  - only 3 roles: system, user, assistant
  - any tool_call inside an assistant message -> 422
  - NO inline image_url in content — images must be uploaded to /files
    first, then referenced via message-level "attachments" array

This proxy accepts standard OpenAI-shaped /chat/completions requests (with `tools`),
emulates tool calling through the system prompt + JSON parsing, and returns
standard OpenAI responses (including SSE streaming).

Vision support: image_url content parts are uploaded to GigaChat /files
(purpose=general), and the resulting file_id is attached to the message's
"attachments" array. Works for vision-capable models (GigaChat-3-Pro,
GigaChat-2-Max, GigaChat-Max, GigaChat-Pro, Qwen3.5-397b, Gemma-4-26b,
GigaChat-3-Ultra). Text-only models (glm-5.2, GigaChat, GigaChat-2) will
return an upstream error if images are sent.
"""

import asyncio
import base64 as b64mod
import hashlib
import json
import logging
import os
import random
import re
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Optional, List

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("openai-tool-proxy")

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------

GIGACHAT_API_URL = os.environ.get("GIGACHAT_API_URL", "http://liveaccess/v1/gc")
UPSTREAM_API_KEY = os.environ.get("JPY_API_TOKEN", "")
REQUEST_TIMEOUT = float(os.environ.get("REQUEST_TIMEOUT", "300"))
API_DELAY_SECONDS = float(os.environ.get("API_DELAY_SECONDS", "2"))
UPSTREAM_CONCURRENCY = max(1, int(os.environ.get("UPSTREAM_CONCURRENCY", "1")))

RETRY_MAX_ATTEMPTS = int(os.environ.get("RETRY_MAX_ATTEMPTS", "6"))
RETRY_BASE_DELAY = float(os.environ.get("RETRY_BASE_DELAY", "5.0"))
RETRY_MAX_DELAY = float(os.environ.get("RETRY_MAX_DELAY", "60.0"))

_last_invoke: float = 0.0
_invoke_lock = asyncio.Lock()
_upstream_semaphore = asyncio.Semaphore(UPSTREAM_CONCURRENCY)

# Upstream model name aliases (optional env overrides).
_UPSTREAM_ALIAS_QWEN = os.environ.get("UPSTREAM_MODEL_QWEN", "").strip()
_UPSTREAM_ALIAS_GLM = os.environ.get("UPSTREAM_MODEL_GLM", "").strip()


# --------------------------------------------------------------------------
# Persistent httpx client (FIX #4: one client for the process lifetime)
# --------------------------------------------------------------------------

_http_client: Optional[httpx.AsyncClient] = None


def _get_http_client() -> httpx.AsyncClient:
    global _http_client
    if _http_client is None or _http_client.is_closed:
        _http_client = httpx.AsyncClient(
            timeout=REQUEST_TIMEOUT,
            limits=httpx.Limits(
                max_connections=10,
                max_keepalive_connections=5,
                keepalive_expiry=120,
            ),
        )
    return _http_client


@asynccontextmanager
async def _lifespan(app):
    yield
    global _http_client
    if _http_client and not _http_client.is_closed:
        await _http_client.aclose()
        _http_client = None


app = FastAPI(title="openai-tool-proxy", lifespan=_lifespan)


# --------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------

class UpstreamError(Exception):
    """Upstream error preserving status code and body."""

    def __init__(self, status_code: int, body: str):
        self.status_code = status_code
        self.body = body
        super().__init__(f"Upstream {status_code}: {body[:500]}")


@app.exception_handler(UpstreamError)
async def upstream_error_handler(request: Request, exc: UpstreamError):
    status = exc.status_code if exc.status_code in (429, 422, 413) else 502
    body = exc.body or ""
    content = {
        "error": {
            "message": f"Upstream {exc.status_code}: {body[:500]}",
            "type": ("rate_limit_exceeded" if exc.status_code == 429
                      else "upstream_error"),
            "upstream_status": exc.status_code,
        }
    }
    return JSONResponse(status_code=status, content=content)


# --------------------------------------------------------------------------
# Model family detection & upstream model resolution
# --------------------------------------------------------------------------

def resolve_upstream_model(model: str, family: str) -> str:
    m = (model or "").strip()
    if family == "glm":
        return _UPSTREAM_ALIAS_GLM or m
    if family == "qwen" and _UPSTREAM_ALIAS_QWEN and m.lower().startswith("qwen"):
        return _UPSTREAM_ALIAS_QWEN
    return m


# Per-model reasoning_effort defaults.
_MODEL_REASONING_DEFAULTS: "dict[str, str]" = {
    "deepseek-v4.1-flash": "xhigh",
    "deepseek-v4.1": "xhigh",
    "deepseek-v4": "xhigh",
}


def _normalize_model_key(model: str) -> str:
    m = (model or "").strip().lower().replace(" ", "").replace("/", "-")
    m = re.sub(r"\.(\d)", r"_\1", m)
    return m


def resolve_reasoning_effort(model: str, body: dict) -> Optional[str]:
    explicit = body.get("reasoning_effort")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()
    if isinstance(explicit, (int, float)) or explicit in (True, False):
        return None
    key = _normalize_model_key(model)
    for k, v in _MODEL_REASONING_DEFAULTS.items():
        if key == _normalize_model_key(k):
            return v
    env_key = "GIGACHAT_REASONING_" + key.upper().replace(".", "_").replace("-", "_")
    env_val = os.environ.get(env_key, "").strip()
    return env_val or None


def detect_model_family(model_name: str) -> str:
    m = (model_name or "").lower()
    if "glm" in m and "5.2" not in m and "5.3" not in m:
        return "glm"
    if "deepseek" in m:
        return "dsml"
    return "qwen"


# --------------------------------------------------------------------------
# Tool-calling protocol constants & parsers
# --------------------------------------------------------------------------

TOOL_CALL_OPEN = "<tool_call>"
TOOL_CALL_CLOSE = "</tool_call>"
TOOL_RESPONSE_OPEN = "<tool_response>"
TOOL_RESPONSE_CLOSE = "</tool_response>"

TOOL_CALL_RE = re.compile(
    re.escape(TOOL_CALL_OPEN) + r"\s*(.*?)\s*" + re.escape(TOOL_CALL_CLOSE),
    re.DOTALL,
)

# GLM-5.2 native: function_calls / invoke / parameter
FC_OPEN = "<function_calls>"
FC_CLOSE = "</function_calls>"
FC_BLOCK_RE = re.compile(
    re.escape(FC_OPEN) + r"\s*(.*?)\s*" + re.escape(FC_CLOSE), re.DOTALL)
FC_INVOKE_RE = re.compile(
    r'<invoke\s+name="([^"]*)"[^>]*>(.*?)</invoke>\s*', re.DOTALL)
FC_PARAM_RE = re.compile(
    r'<parameter\s+name="([^"]*)"[^>]*>(.*)</parameter>\s*', re.DOTALL)

# DeepSeek v4.x native (DSML)
DSML_TAG = "\uFF5CDSML\uFF5C"
_DSML_ESC = re.escape(DSML_TAG)
DSML_CALLS_OPEN = "<" + DSML_TAG + " calls>"
DSML_CALLS_CLOSE = "</" + DSML_TAG + " calls>"
DSML_BLOCK_RE = re.compile(
    r"<" + _DSML_ESC + r"\s*calls\s*>\s*([\s\S]*?)\s*</?\s*" + _DSML_ESC + r"\s*calls\s*>",
    re.DOTALL,
)
DSML_INVOKE_RE = re.compile(
    "<" + DSML_TAG + r"\s*invoke\s+name=\"([^\"]*)\"[^>]*>(.*?)</" + DSML_TAG + r"\s*invoke>\s*",
    re.DOTALL,
)
DSML_PARAM_TAG_RE = re.compile(
    "<" + DSML_TAG + r"\s*parameter\s+([^>]*?)(/?)\s*>", re.DOTALL)
DSML_PARAM_CLOSE = "</" + DSML_TAG + " parameter>"
DSML_PARAM_CLOSE_UNS = "</" + DSML_TAG + "parameter>"
DSML_ATTR_RE = re.compile(r'([A-Za-z_][\w-]*)\s*=\s*"([^"]*)"')

# GLM-5.1: arg_key / arg_value
GLM_ARG_PAIR_RE = re.compile(
    r"<arg_key>\s*(.*?)\s*</arg_key>\s*<arg_value>\s*(.*?)\s*</arg_value>",
    re.DOTALL,
)

# Reasoning <think> blocks
GLM_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)

# Parameter tag parsing (shared by FC and bare-tag parsers)
PC_CLOSE = "</parameter>"
FC_PARAM_TAG_RE = re.compile(r"<parameter\s+([^>]*?)(/?)\s*>", re.DOTALL)
FC_ATTR_RE = re.compile(r'([A-Za-z_][\w-]*)\s*=\s*"([^"]*)"')


# --------------------------------------------------------------------------
# Tool protocol templates
# --------------------------------------------------------------------------

TOOL_PROTOCOL_QWEN = """\
# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{tools_json}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{{"name": <function-name>, "arguments": <args-json-object>}}
</tool_call>
"""

TOOL_PROTOCOL_GLM = """\
# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{tools_json}
</tools>

For each function call, output the function name and arguments within the following XML format:
<tool_call>{{function-name}}<arg_key>{{arg-key-1}}</arg_key><arg_value>{{arg-value-1}}</arg_value><arg_key>{{arg-key-2}}</arg_key><arg_value>{{arg-value-2}}</arg_value>...</tool_call>
"""

TOOL_PROTOCOL_GLM_NATIVE = '# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{tools_json}\n</tools>\n\nFor each function call, output the function call in the following format:\n<function_calls>\n<invoke name="$FUNCTION_NAME">\n<parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</parameter>\n</invoke>\n</function_calls>\n'

TOOL_PROTOCOL_DSML = '# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{tools_json}\n</tools>\n\nFor each function call, output the function call in the following format:\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="$FUNCTION_NAME">\n<｜DSML｜ parameter name="$PARAMETER_NAME" string="true">$PARAMETER_VALUE</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>\n'


def get_tool_protocol(family: str) -> str:
    if family == "glm-native":
        return TOOL_PROTOCOL_GLM_NATIVE
    if family == "dsml":
        return TOOL_PROTOCOL_DSML
    return TOOL_PROTOCOL_GLM if family == "glm" else TOOL_PROTOCOL_QWEN


TOOL_REQUIRED_SUFFIX = (
    "\n\nIMPORTANT: on this turn you MUST call at least one function - respond "
    "with one or more <tool_call> blocks, no plain text."
)

TOOL_FORCED_SUFFIX = (
    '\n\nIMPORTANT: on this turn you MUST call the function "{name}" - respond '
    'with exactly one <tool_call> block calling "{name}", no plain text.'
)


# --------------------------------------------------------------------------
# Parsing helpers
# --------------------------------------------------------------------------

def coerce_glm_arg_value(raw: str) -> Any:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def parse_dsml_params(body: str) -> dict:
    args = {}
    for tag in DSML_PARAM_TAG_RE.finditer(body):
        attrs = dict(DSML_ATTR_RE.findall(tag.group(1)))
        self_closing = tag.group(2) == "/"
        if "name" not in attrs:
            continue
        pname = attrs["name"]
        if self_closing:
            val = attrs.get("value", "")
        else:
            start_t = tag.end()
            cands = [body.find(DSML_PARAM_CLOSE, start_t),
                     body.find(DSML_PARAM_CLOSE_UNS, start_t)]
            cands = [c for c in cands if c != -1]
            end_p = min(cands) if cands else -1
            val = body[start_t:end_p] if end_p != -1 else body[start_t:]
        is_str = attrs.get("string", "true").strip().lower() != "false"
        if is_str:
            args[pname] = val
        else:
            try:
                args[pname] = json.loads(val)
            except json.JSONDecodeError:
                args[pname] = val
    return args


def parse_dsml_block(raw: str) -> List[dict]:
    calls = []
    for inv in DSML_INVOKE_RE.finditer(raw):
        name = inv.group(1).strip()
        if not name:
            continue
        calls.append({"name": name, "arguments": parse_dsml_params(inv.group(2))})
    return calls


def render_dsml_tool_call(name: str, args: dict) -> str:
    params = "".join(
        '<{tag} parameter name="{k}" string="{st}">{v}</{tag} parameter>\n'.format(
            tag=DSML_TAG, k=k,
            st="true" if isinstance(v, str) else "false",
            v=v if isinstance(v, str) else json.dumps(v, ensure_ascii=False),
        )
        for k, v in args.items()
    )
    return (DSML_CALLS_OPEN + "\n"
            + '<{tag} invoke name="{name}">\n'.format(tag=DSML_TAG, name=name)
            + params
            + '</{tag} invoke>\n'.format(tag=DSML_TAG)
            + DSML_CALLS_CLOSE)


def parse_glm_tool_call_content(raw: str) -> Optional[dict]:
    name_match = re.match(r"^\s*(.*?)\s*(?:<arg_key>|$)", raw, re.DOTALL)
    name = name_match.group(1).strip() if name_match else ""
    if not name:
        return None
    args = {}
    for key, value in GLM_ARG_PAIR_RE.findall(raw):
        args[key] = coerce_glm_arg_value(value)
    return {"name": name, "arguments": args}


def parse_fc_params(body: str) -> dict:
    args = {}
    for tag in FC_PARAM_TAG_RE.finditer(body):
        attrs = dict(FC_ATTR_RE.findall(tag.group(1)))
        self_closing = tag.group(2) == "/"
        if "name" in attrs:
            pname = attrs["name"]
            if self_closing:
                val = attrs.get("value", "")
            else:
                start_t = tag.end()
                end_t = body.find(PC_CLOSE, start_t)
                val = body[start_t:end_t] if end_t != -1 else body[start_t:]
            args[pname] = coerce_glm_arg_value(val.strip())
        else:
            for k, v in attrs.items():
                args[k] = coerce_glm_arg_value(v)
    return args


def parse_bare_tool_blocks(text: str, tool_names) -> List[dict]:
    calls = []
    taken = []
    for name in sorted(tool_names, key=len, reverse=True):
        open_t = "<" + name + ">"
        close_t = "</" + name + ">"
        pat = re.compile(
            re.escape(open_t) + r"\s*(.*?)\s*" + re.escape(close_t),
            re.DOTALL,
        )
        for m in pat.finditer(text):
            if "<parameter" not in m.group(1):
                continue
            if any(s0 < m.end() and m.start() < e0 for s0, e0 in taken):
                continue
            taken.append(m.span())
            calls.append({
                "name": name,
                "arguments": parse_fc_params(m.group(1)),
                "span": m.span(),
            })
    calls.sort(key=lambda c: c["span"][0])
    return calls


def parse_fc_block(raw: str) -> List[dict]:
    calls = []
    for inv in FC_INVOKE_RE.finditer(raw):
        name = inv.group(1).strip()
        if not name:
            continue
        args = parse_fc_params(inv.group(2))
        calls.append({"name": name, "arguments": args})
    return calls


def escape_tool_result(content: str) -> str:
    """Escape tool result to prevent prompt injection via raw data."""
    content = content.replace(TOOL_RESPONSE_CLOSE, "&lt;/tool_response&gt;")
    content = content.replace(TOOL_RESPONSE_OPEN, "&lt;tool_response&gt;")
    content = content.replace(TOOL_CALL_OPEN, "&lt;tool_call&gt;")
    content = content.replace(TOOL_CALL_CLOSE, "&lt;/tool_call&gt;")
    content = content.replace(FC_OPEN, "&lt;function_calls&gt;")
    # FIX #3: was "&lt;function_calls&gt;" (missing slash)
    content = content.replace(FC_CLOSE, "&lt;/function_calls&gt;")
    return content


# --------------------------------------------------------------------------
# Image upload
# --------------------------------------------------------------------------

_image_cache: dict[str, str] = {}


async def upload_image_to_gigachat(image_url: str) -> Optional[str]:
    hashed = hashlib.sha256(image_url.encode()).hexdigest()
    if hashed in _image_cache:
        return _image_cache[hashed]

    data_match = re.match(r"data:(.+?);base64,(.+)", image_url)
    if data_match:
        content_type = data_match.group(1)
        image_bytes = b64mod.b64decode(data_match.group(2))
    else:
        try:
            client = _get_http_client()
            resp = await client.get(image_url, follow_redirects=True)
            resp.raise_for_status()
            content_type = resp.headers.get("content-type", "image/png").split(";")[0].strip()
            image_bytes = resp.content
        except Exception as e:
            log.warning("upload_image: failed to download %s: %s", image_url[:100], e)
            return None

    ext = content_type.split("/")[-1] if "/" in content_type else "png"
    filename = f"upload_{uuid.uuid4().hex[:8]}.{ext}"

    try:
        headers = {}
        if UPSTREAM_API_KEY:
            headers["Authorization"] = f"Bearer {UPSTREAM_API_KEY}"
        client = _get_http_client()
        resp = await client.post(
            GIGACHAT_API_URL.rstrip("/") + "/files",
            files={"file": (filename, image_bytes, content_type)},
            data={"purpose": "general"},
            headers=headers,
        )
        resp.raise_for_status()
        file_id = resp.json().get("id")
        if file_id:
            _image_cache[hashed] = file_id
            log.info("upload_image: file_id=%s (%d bytes, %s)",
                     file_id, len(image_bytes), content_type)
            return file_id
    except Exception as e:
        log.warning("upload_image: failed to upload to GigaChat: %s", e)
        return None
    return None


async def preprocess_images(messages: List[dict]) -> List[dict]:
    for m in messages:
        if m.get("role") != "user":
            continue
        content = m.get("content")
        if not isinstance(content, list):
            continue

        attachments = list(m.get("attachments") or [])
        text_parts: List[dict] = []
        has_images = False

        for part in content:
            if not isinstance(part, dict):
                text_parts.append({"type": "text", "text": str(part)})
                continue
            if part.get("type") == "image_url":
                url = (part.get("image_url") or {}).get("url", "")
                if url:
                    file_id = await upload_image_to_gigachat(url)
                    if file_id:
                        attachments.append(file_id)
                    else:
                        log.warning("preprocess_images: upload failed, image omitted")
                    has_images = True
            elif part.get("type") == "text":
                text_parts.append(part)

        if has_images:
            if attachments:
                m["attachments"] = attachments
            m["content"] = text_parts if text_parts else ""

    return messages


# --------------------------------------------------------------------------
# Request -> upstream conversion
# --------------------------------------------------------------------------

def _content_to_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks = []
        for part in content:
            if isinstance(part, dict):
                if part.get("type") == "text":
                    chunks.append(part.get("text", ""))
                elif part.get("type") == "image_url":
                    chunks.append("[image omitted: upstream is text-only]")
            else:
                chunks.append(str(part))
        return "\n".join(chunks)
    return str(content)


def build_system_prompt(messages: List[dict], tools: Optional[List[dict]],
                        tool_choice: Any, model: str = "", family: str = "qwen") -> Optional[str]:
    base_system = "\n\n".join(
        _content_to_text(m.get("content"))
        for m in messages if m.get("role") == "system"
    ).strip()

    parts: List[str] = []
    if base_system:
        parts.append(base_system)

    if tools:
        fn_defs = [t["function"] for t in tools if t.get("type") == "function"]
        tools_json = "\n".join(json.dumps(fn, ensure_ascii=False) for fn in fn_defs)
        block = get_tool_protocol(family).replace("{tools_json}", tools_json)

        if tool_choice == "required":
            block += TOOL_REQUIRED_SUFFIX
        elif isinstance(tool_choice, dict):
            forced = tool_choice.get("function", {}).get("name")
            if forced:
                block += TOOL_FORCED_SUFFIX.format(name=forced)
        parts.append(block)

    return "\n\n".join(parts) if parts else None


def convert_messages(messages: List[dict], tools: Optional[List[dict]],
                     tool_choice: Any, model: str = "", family: str = "qwen") -> List[dict]:
    system_prompt = build_system_prompt(messages, tools, tool_choice, model, family)
    out: List[dict] = []
    if system_prompt:
        out.append({"role": "system", "content": system_prompt})

    for m in messages:
        role = m.get("role")

        if role == "system":
            continue

        if role == "tool":
            result_text = _content_to_text(m.get("content"))
            if family == "glm-native":
                wrapped = f"{FC_OPEN}\n{escape_tool_result(result_text)}\n{FC_CLOSE}"
            elif family == "dsml":
                wrapped = (f"<{DSML_TAG} result>\n"
                           f"{escape_tool_result(result_text)}\n"
                           f"</{DSML_TAG} result>")
            else:
                wrapped = f"{TOOL_RESPONSE_OPEN}\n{escape_tool_result(result_text)}\n{TOOL_RESPONSE_CLOSE}"
            out.append({"role": "user", "content": wrapped})
            continue

        if role == "assistant" and m.get("tool_calls"):
            blocks = []
            for c in m["tool_calls"]:
                fn = c.get("function", {})
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                name = fn.get("name", "")
                if family == "glm":
                    pairs = "".join(
                        f"<arg_key>{k}</arg_key><arg_value>{json.dumps(v, ensure_ascii=False) if not isinstance(v, str) else v}</arg_value>"
                        for k, v in args.items()
                    )
                    blocks.append(f"{TOOL_CALL_OPEN}{name}{pairs}{TOOL_CALL_CLOSE}")
                elif family == "glm-native":
                    params = "".join(
                        f'<parameter name="{k}">{json.dumps(v, ensure_ascii=False) if not isinstance(v, str) else v}</parameter>\n'
                        for k, v in args.items()
                    )
                    blocks.append(
                        f"{FC_OPEN}\n<invoke name=\"{name}\">\n{params}</invoke>\n{FC_CLOSE}")
                elif family == "dsml":
                    blocks.append(render_dsml_tool_call(name, args))
                else:
                    payload = json.dumps({"name": name, "arguments": args}, ensure_ascii=False)
                    blocks.append(f"{TOOL_CALL_OPEN}\n{payload}\n{TOOL_CALL_CLOSE}")
            rendered = "\n".join(blocks)
            extra = _content_to_text(m.get("content"))
            content = (extra + "\n" + rendered).strip() if extra else rendered
            out.append({"role": "assistant", "content": content})
            continue

        if role in ("user", "assistant"):
            content = _content_to_text(m.get("content"))
            msg = {"role": role, "content": content}
            if m.get("attachments"):
                msg["attachments"] = m["attachments"]
            out.append(msg)
        else:
            out.append({"role": "user", "content": _content_to_text(m.get("content"))})

    return _merge_adjacent(out)


def _merge_adjacent(messages: List[dict]) -> List[dict]:
    merged: List[dict] = []
    for m in messages:
        if merged and merged[-1]["role"] == m["role"] and m["role"] != "system":
            merged[-1]["content"] = (merged[-1]["content"] + "\n\n" + m["content"]).strip()
            if m.get("attachments"):
                merged[-1].setdefault("attachments", []).extend(m["attachments"])
        else:
            merged.append(dict(m))
    return merged


# --------------------------------------------------------------------------
# Response parsing
# --------------------------------------------------------------------------

def extract_json_object(text: str) -> Optional[dict]:
    s = text.strip()

    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", s, re.DOTALL)
    if fence:
        s = fence.group(1).strip()

    while s.startswith("(") and s.endswith(")") and s.count("(") == 1 and s.count(")") == 1:
        s = s[1:-1].strip()

    s = re.sub(r'"\s*::', '":', s)

    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass

    start = s.find("{")
    while start != -1:
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(s)):
            ch = s[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        candidate = s[start:i + 1]
                        try:
                            obj = json.loads(candidate)
                            if isinstance(obj, dict):
                                return obj
                        except json.JSONDecodeError:
                            break
        start = s.find("{", start + 1)
    return None


def looks_like_call_intent(text: str) -> bool:
    if not text or TOOL_CALL_OPEN in text:
        return False
    t = text.lower()
    markers = (
        "надо вызвать", "нужно вызвать", "сейчас вызову", "вызову функцию",
        "я вызову", "давай вызовем", "необходимо вызвать", "следует вызвать",
        "вот мой план", "мой план", "план:", "сначала я", "i'll call",
        "i will call", "let me call", "i need to call", "i should call",
        "here's my plan", "my plan", "first, i", "i'm going to call",
        "let me use the", "i'll use the",
        "создам", "создаю", "запишу", "напишу", "запущу", "запускаю",
        "сделаю", "выполню", "проверю", "добавлю", "изменю", "изменяю",
        "исправлю", "починю", "прочитаю", "открою", "установлю", "скачаю",
        "let me create", "let me write", "let me run", "let me make",
        "i'll create", "i'll write", "i'll run", "i'll make",
        "i'm creating", "i'm going to create",
    )
    return any(m in t for m in markers)


def parse_tool_calls(text: str, family: str = "qwen", tool_names=None) -> tuple:
    # DSML — DeepSeek native
    if family == "dsml":
        dsml_calls: List[dict] = []
        for raw_block in DSML_BLOCK_RE.findall(text):
            dsml_calls.extend(parse_dsml_block(raw_block))
        if dsml_calls:
            dsml_rest = DSML_BLOCK_RE.sub(" ", text)
            dsml_rest = GLM_THINK_RE.sub("", dsml_rest).strip()
            return dsml_rest, (dsml_calls or None)

    parsed_calls: List[dict] = []
    bare_calls: List[dict] = []

    # 1) tool_call blocks
    for raw in TOOL_CALL_RE.findall(text):
        call = None
        if family == "glm":
            call = parse_glm_tool_call_content(raw)
        if call is None:
            obj = extract_json_object(raw)
            if obj:
                name = obj.get("name")
                args = obj.get("arguments", {})
                if isinstance(name, str) and name:
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except json.JSONDecodeError:
                            args = {}
                    if not isinstance(args, dict):
                        args = {}
                    call = {"name": name, "arguments": args}
        if call:
            parsed_calls.append(call)

    # 2) function_calls blocks (native GLM)
    if not parsed_calls:
        for raw in FC_BLOCK_RE.findall(text):
            parsed_calls.extend(parse_fc_block(raw))

    # 3) Bare tool tags
    if not parsed_calls and tool_names:
        bare_calls = parse_bare_tool_blocks(text, tool_names)

    # 3b) Naked JSON tool call
    naked_call = False
    if not parsed_calls and not bare_calls and tool_names:
        obj = extract_json_object(text)
        if obj:
            name = obj.get("name")
            if isinstance(name, str) and name in tool_names:
                args = obj.get("arguments", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        args = {}
                if not isinstance(args, dict):
                    args = {}
                parsed_calls.append({"name": name, "arguments": args})
                naked_call = True

    # Clean text
    if naked_call:
        cleaned = ""
    elif bare_calls:
        cleaned = text
        for s0, e0 in sorted((c["span"] for c in bare_calls), reverse=True):
            cleaned = cleaned[:s0] + " " + cleaned[e0:]
        for c in bare_calls:
            c.pop("span", None)
        cleaned = TOOL_CALL_RE.sub("", cleaned)
    else:
        cleaned = TOOL_CALL_RE.sub("", text)
        cleaned = FC_BLOCK_RE.sub("", cleaned)
    cleaned = GLM_THINK_RE.sub("", cleaned).strip()

    return cleaned, (parsed_calls or bare_calls or None)


# --------------------------------------------------------------------------
# Upstream call (FIX #1: stop sequences preserved, FIX #2: POST inside semaphore)
# --------------------------------------------------------------------------

async def _upstream_post(url: str, payload: dict, headers: dict) -> httpx.Response:
    """POST to upstream with throttle + retries for transient errors.

    FIX #2: HTTP POST is now INSIDE the semaphore — no concurrent requests
    can slip through while the semaphore is held.
    """
    global _last_invoke
    last_exc: Optional[Exception] = None
    last_resp: Optional[httpx.Response] = None

    for attempt in range(1, RETRY_MAX_ATTEMPTS + 1):
        # FIX #2: semaphore covers BOTH the delay AND the HTTP request
        async with _upstream_semaphore:
            if API_DELAY_SECONDS > 0:
                async with _invoke_lock:
                    elapsed = time.perf_counter() - _last_invoke
                    if elapsed < API_DELAY_SECONDS:
                        await asyncio.sleep(API_DELAY_SECONDS - elapsed)
                    _last_invoke = time.perf_counter()

            client = _get_http_client()
            resp = await client.post(url, json=payload, headers=headers)

        if resp.status_code < 400:
            return resp

        last_resp = resp
        is_transient = resp.status_code == 429 or resp.status_code >= 500
        if not is_transient or attempt >= RETRY_MAX_ATTEMPTS:
            break

        base = min(RETRY_BASE_DELAY * (2 ** (attempt - 1)), RETRY_MAX_DELAY)
        delay = base * (0.5 + random.random())
        retry_after = resp.headers.get("Retry-After")
        if retry_after:
            try:
                delay = max(delay, min(float(retry_after), RETRY_MAX_DELAY))
            except ValueError:
                pass
        log.warning(
            "upstream %d (attempt %d/%d), retrying in %.1fs: %s",
            resp.status_code, attempt, RETRY_MAX_ATTEMPTS, delay, resp.text[:200],
        )
        await asyncio.sleep(delay)

    assert last_resp is not None
    raise UpstreamError(last_resp.status_code, last_resp.text)


async def call_upstream(payload: dict) -> dict:
    headers = {"Content-Type": "application/json"}
    if UPSTREAM_API_KEY:
        headers["Authorization"] = f"Bearer {UPSTREAM_API_KEY}"
    url = GIGACHAT_API_URL.rstrip("/") + "/chat/completions"
    # FIX #1: removed payload.pop('stop', None) — stop sequences MUST reach upstream
    resp = await _upstream_post(url, payload, headers)
    return resp.json()


def upstream_payload(model: str, messages: List[dict], body: dict, family: str = "qwen") -> dict:
    upstream_model_name = resolve_upstream_model(model, family)
    payload: dict = {
        "model": upstream_model_name,
        "messages": messages,
    }
    for key in ("temperature", "top_p", "max_tokens", "presence_penalty",
                "frequency_penalty", "seed"):
        if key in body and body[key] is not None:
            payload[key] = body[key]

    _re = resolve_reasoning_effort(model, body)
    if _re:
        payload["reasoning_effort"] = _re
    for key in ("enable_thinking", "thinking"):
        if key in body and body[key] is not None:
            payload[key] = body[key]

    if body.get("tools"):
        floor = int(os.environ.get("GIGACHAT_MAX_TOKENS_FLOOR", "16384"))
        if "glm-5.3" in (model or "").lower():
            floor = max(floor, int(os.environ.get("GIGACHAT_MAX_TOKENS_FLOOR_REASONING", "32768")))
        mt = payload.get("max_tokens")
        if mt is None or mt < floor:
            payload["max_tokens"] = floor

        # Stop sequences: model MUST stop after generating a tool call tag.
        # Without these, models (especially GLM) hallucinate fake <tool_response>
        # blocks and then continue with a fabricated answer, breaking multi-turn.
        stop_tags = [TOOL_CALL_CLOSE, FC_CLOSE]
        if family == "dsml":
            stop_tags.append(DSML_CALLS_CLOSE)
        stop = payload.get("stop")
        for tag in stop_tags:
            if stop is None:
                stop = [tag]
            elif isinstance(stop, list) and tag not in stop:
                stop = stop + [tag]
            elif isinstance(stop, str) and stop != tag:
                stop = [stop, tag]
        payload["stop"] = stop

    return payload


def upstream_text(data: dict) -> str:
    try:
        return data["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, TypeError):
        return ""


def upstream_reasoning(data: dict) -> str:
    try:
        return data["choices"][0]["message"].get("reasoning_content") or ""
    except (KeyError, IndexError, TypeError):
        return ""


# --------------------------------------------------------------------------
# OpenAI response builders
# --------------------------------------------------------------------------

def make_completion_id() -> str:
    return "chatcmpl-" + uuid.uuid4().hex[:24]


def normalize_usage(raw: dict) -> dict:
    return {
        "prompt_tokens": (raw or {}).get("prompt_tokens", 0),
        "completion_tokens": (raw or {}).get("completion_tokens", 0),
        "total_tokens": (raw or {}).get("total_tokens", 0),
    }


def build_text_response(model: str, text: str, usage: dict, reasoning: str = "") -> dict:
    message: dict = {"role": "assistant", "content": text}
    if reasoning:
        message["reasoning_content"] = reasoning
    return {
        "id": make_completion_id(),
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
        "usage": normalize_usage(usage),
    }


def build_tool_response(model: str, tools: List[dict], usage: dict, reasoning: str = "") -> dict:
    tool_calls = [{
        "id": "call_" + uuid.uuid4().hex[:24],
        "type": "function",
        "function": {
            "name": t["name"],
            "arguments": json.dumps(t["arguments"], ensure_ascii=False),
        },
    } for t in tools]
    message: dict = {"role": "assistant", "content": None, "tool_calls": tool_calls}
    if reasoning:
        message["reasoning_content"] = reasoning
    return {
        "id": make_completion_id(),
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls"}],
        "usage": normalize_usage(usage),
    }


# --------------------------------------------------------------------------
# SSE streaming (faked: upstream gives one shot, we slice into SSE chunks)
# --------------------------------------------------------------------------

def sse(data: dict) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


def _stream_reasoning_deltas(base: dict, reasoning: str, idx: int = 0):
    for token in re.findall(r"\S+\s*", reasoning) or [reasoning]:
        yield sse({**base, "choices": [{"index": idx,
                  "delta": {"reasoning_content": token}, "finish_reason": None}]})


def stream_text(completion_id: str, model: str, text: str, usage: Optional[dict] = None,
                include_usage: bool = False, reasoning: str = ""):
    created = int(time.time())
    base = {"id": completion_id, "object": "chat.completion.chunk",
            "created": created, "model": model}

    yield sse({**base, "choices": [{"index": 0,
              "delta": {"role": "assistant"}, "finish_reason": None}]})

    if reasoning:
        yield from _stream_reasoning_deltas(base, reasoning)

    for token in re.findall(r"\S+\s*", text) or [text]:
        yield sse({**base, "choices": [{"index": 0,
                  "delta": {"content": token}, "finish_reason": None}]})

    yield sse({**base, "choices": [{"index": 0, "delta": {},
              "finish_reason": "stop"}]})

    if include_usage:
        yield sse({**base, "choices": [], "usage": normalize_usage(usage)})

    yield "data: [DONE]\n\n"


def stream_tools(completion_id: str, model: str, tools: List[dict], usage: Optional[dict] = None,
                 include_usage: bool = False, reasoning: str = ""):
    created = int(time.time())
    base = {"id": completion_id, "object": "chat.completion.chunk",
            "created": created, "model": model}

    yield sse({**base, "choices": [{"index": 0,
              "delta": {"role": "assistant"}, "finish_reason": None}]})

    if reasoning:
        yield from _stream_reasoning_deltas(base, reasoning)

    for i, t in enumerate(tools):
        call_id = "call_" + uuid.uuid4().hex[:24]
        yield sse({**base, "choices": [{"index": 0, "delta": {"tool_calls": [{
            "index": i, "id": call_id, "type": "function",
            "function": {"name": t["name"], "arguments": ""},
        }]}, "finish_reason": None}]})
        yield sse({**base, "choices": [{"index": 0, "delta": {"tool_calls": [{
            "index": i,
            "function": {"arguments": json.dumps(t["arguments"], ensure_ascii=False)},
        }]}, "finish_reason": None}]})

    yield sse({**base, "choices": [{"index": 0, "delta": {},
              "finish_reason": "tool_calls"}]})

    if include_usage:
        yield sse({**base, "choices": [], "usage": normalize_usage(usage)})

    yield "data: [DONE]\n\n"


# --------------------------------------------------------------------------
# Anthropic Messages API compatibility layer
# --------------------------------------------------------------------------

def anthropic_to_openai_tools(tools: Optional[List[dict]]) -> Optional[List[dict]]:
    if not tools:
        return None
    out = []
    for t in tools:
        name = t.get("name", "")
        desc = t.get("description", "")
        schema = t.get("input_schema", {})
        out.append({
            "type": "function",
            "function": {"name": name, "description": desc, "parameters": schema},
        })
    return out or None


def anthropic_to_openai_tool_choice(tool_choice: Any) -> Any:
    if tool_choice is None or tool_choice == "auto":
        return "auto"
    if tool_choice == "any":
        return "required"
    if isinstance(tool_choice, dict):
        if tool_choice.get("type") == "none":
            return "none"
        if tool_choice.get("type") == "tool":
            name = tool_choice.get("name", "")
            return {"type": "function", "function": {"name": name}}
    return "auto"


def anthropic_to_openai_messages(system: Any, messages: List[dict]) -> List[dict]:
    out: List[dict] = []

    if system:
        if isinstance(system, str):
            out.append({"role": "system", "content": system})
        elif isinstance(system, list):
            parts = []
            for block in system:
                if isinstance(block, dict) and block.get("type") == "text":
                    parts.append(block.get("text", ""))
            if parts:
                out.append({"role": "system", "content": "\n\n".join(parts)})

    for m in messages:
        role = m.get("role")
        content = m.get("content")

        if role == "user":
            if isinstance(content, str):
                out.append({"role": "user", "content": content})
            elif isinstance(content, list):
                parts = []
                for block in content:
                    if isinstance(block, dict):
                        if block.get("type") == "text":
                            parts.append(block.get("text", ""))
                        elif block.get("type") == "image":
                            src = block.get("source", {})
                            if src.get("type") == "base64":
                                mime = src.get("media_type", "image/png")
                                data = src.get("data", "")
                                parts.append({
                                    "type": "image_url",
                                    "image_url": {"url": f"data:{mime};base64,{data}"},
                                })
                            elif src.get("type") == "url":
                                parts.append({
                                    "type": "image_url",
                                    "image_url": {"url": src.get("url", "")},
                                })
                        elif block.get("type") == "tool_result":
                            tool_use_id = block.get("tool_use_id", "")
                            result_content = block.get("content")
                            if isinstance(result_content, str):
                                text = result_content
                            elif isinstance(result_content, list):
                                text_chunks = []
                                for rb in result_content:
                                    if isinstance(rb, dict) and rb.get("type") == "text":
                                        text_chunks.append(rb.get("text", ""))
                                text = "\n".join(text_chunks)
                            else:
                                text = str(result_content or "")
                            out.append({
                                "role": "tool",
                                "tool_call_id": tool_use_id,
                                "content": text,
                            })
                            continue
                    else:
                        parts.append(str(block))
                text_parts = [p for p in parts if isinstance(p, str)]
                img_parts = [p for p in parts if isinstance(p, dict)]
                if text_parts and img_parts:
                    out.append({"role": "user", "content": [
                        *img_parts,
                        {"type": "text", "text": "\n".join(text_parts)},
                    ]})
                elif img_parts:
                    out.append({"role": "user", "content": [
                        *img_parts,
                        {"type": "text", "text": ""},
                    ]})
                elif text_parts:
                    out.append({"role": "user", "content": "\n".join(text_parts)})

        elif role == "assistant":
            if isinstance(content, str):
                out.append({"role": "assistant", "content": content})
            elif isinstance(content, list):
                text_parts = []
                tool_calls = []
                for block in content:
                    if isinstance(block, dict):
                        if block.get("type") == "text":
                            text_parts.append(block.get("text", ""))
                        elif block.get("type") == "tool_use":
                            tool_calls.append({
                                "id": block.get("id", ""),
                                "type": "function",
                                "function": {
                                    "name": block.get("name", ""),
                                    "arguments": json.dumps(block.get("input", {}), ensure_ascii=False),
                                },
                            })
                if tool_calls:
                    msg: dict = {"role": "assistant", "tool_calls": tool_calls}
                    if text_parts:
                        msg["content"] = "\n\n".join(text_parts)
                    else:
                        msg["content"] = None
                    out.append(msg)
                elif text_parts:
                    out.append({"role": "assistant", "content": "\n\n".join(text_parts)})

    return out


def make_anthropic_id() -> str:
    return "msg_" + uuid.uuid4().hex[:24]


def anthropic_usage(openai_usage: dict) -> dict:
    u = openai_usage or {}
    return {
        "input_tokens": u.get("prompt_tokens", 0),
        "output_tokens": u.get("completion_tokens", 0),
    }


def build_anthropic_text_response(model: str, text: str, usage: dict, reasoning: str = "") -> dict:
    content: list = []
    if reasoning:
        content.append({"type": "thinking", "thinking": reasoning})
    content.append({"type": "text", "text": text})
    return {
        "id": make_anthropic_id(),
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": anthropic_usage(usage),
    }


def build_anthropic_tool_response(model: str, tools: List[dict], usage: dict, reasoning: str = "") -> dict:
    content: list = []
    if reasoning:
        content.append({"type": "thinking", "thinking": reasoning})
    for t in tools:
        content.append({
            "type": "tool_use",
            "id": "toolu_" + uuid.uuid4().hex[:24],
            "name": t["name"],
            "input": t["arguments"],
        })
    return {
        "id": make_anthropic_id(),
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": "tool_use",
        "stop_sequence": None,
        "usage": anthropic_usage(usage),
    }


def anthropic_sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def stream_anthropic_text(msg_id: str, model: str, text: str, usage: Optional[dict] = None,
                          reasoning: str = ""):
    yield anthropic_sse("message_start", {
        "type": "message_start",
        "message": {
            "id": msg_id, "type": "message", "role": "assistant",
            "model": model, "content": [], "stop_reason": None,
            "stop_sequence": None,
            "usage": anthropic_usage(usage),
        },
    })

    idx = 0
    if reasoning:
        yield anthropic_sse("content_block_start", {
            "type": "content_block_start",
            "index": idx,
            "content_block": {"type": "thinking", "thinking": ""},
        })
        for token in re.findall(r"\S+\s*", reasoning) or [reasoning]:
            yield anthropic_sse("content_block_delta", {
                "type": "content_block_delta",
                "index": idx,
                "delta": {"type": "thinking_delta", "thinking": token},
            })
        yield anthropic_sse("content_block_stop", {
            "type": "content_block_stop", "index": idx,
        })
        idx += 1

    yield anthropic_sse("content_block_start", {
        "type": "content_block_start",
        "index": idx,
        "content_block": {"type": "text", "text": ""},
    })

    for token in re.findall(r"\S+\s*", text) or [text]:
        yield anthropic_sse("content_block_delta", {
            "type": "content_block_delta",
            "index": idx,
            "delta": {"type": "text_delta", "text": token},
        })

    yield anthropic_sse("content_block_stop", {
        "type": "content_block_stop", "index": idx,
    })

    yield anthropic_sse("message_delta", {
        "type": "message_delta",
        "delta": {"stop_reason": "end_turn", "stop_sequence": None},
        "usage": {"output_tokens": (usage or {}).get("completion_tokens", 0)},
    })

    yield anthropic_sse("message_stop", {"type": "message_stop"})


def stream_anthropic_tools(msg_id: str, model: str, tools: List[dict], usage: Optional[dict] = None,
                          reasoning: str = ""):
    blocks: list = []
    for t in tools:
        blocks.append({
            "type": "tool_use",
            "id": "toolu_" + uuid.uuid4().hex[:24],
            "name": t["name"],
            "input": t["arguments"],
        })

    yield anthropic_sse("message_start", {
        "type": "message_start",
        "message": {
            "id": msg_id, "type": "message", "role": "assistant",
            "model": model, "content": [], "stop_reason": None,
            "stop_sequence": None,
            "usage": anthropic_usage(usage),
        },
    })

    idx = 0
    if reasoning:
        yield anthropic_sse("content_block_start", {
            "type": "content_block_start",
            "index": idx,
            "content_block": {"type": "thinking", "thinking": ""},
        })
        for token in re.findall(r"\S+\s*", reasoning) or [reasoning]:
            yield anthropic_sse("content_block_delta", {
                "type": "content_block_delta",
                "index": idx,
                "delta": {"type": "thinking_delta", "thinking": token},
            })
        yield anthropic_sse("content_block_stop", {
            "type": "content_block_stop", "index": idx,
        })
        idx += 1

    for b in blocks:
        yield anthropic_sse("content_block_start", {
            "type": "content_block_start",
            "index": idx,
            "content_block": {
                "type": "tool_use",
                "id": b["id"],
                "name": b["name"],
                "input": {},
            },
        })

        args_json = json.dumps(b["input"], ensure_ascii=False)
        yield anthropic_sse("content_block_delta", {
            "type": "content_block_delta",
            "index": idx,
            "delta": {"type": "input_json_delta", "partial_json": args_json},
        })

        yield anthropic_sse("content_block_stop", {
            "type": "content_block_stop", "index": idx,
        })
        idx += 1

    yield anthropic_sse("message_delta", {
        "type": "message_delta",
        "delta": {"stop_reason": "tool_use", "stop_sequence": None},
        "usage": {"output_tokens": (usage or {}).get("completion_tokens", 0)},
    })

    yield anthropic_sse("message_stop", {"type": "message_stop"})


# --------------------------------------------------------------------------
# Shared completion logic (FIX #5: no more code duplication)
# --------------------------------------------------------------------------

def log_glm_think_ratio(text: str, usage: dict, family: str) -> None:
    if family != "glm":
        return
    think_len = sum(len(m) for m in GLM_THINK_RE.findall(text))
    log.info(
        "glm raw completion: total_len=%d think_len=%d completion_tokens=%s",
        len(text), think_len, (usage or {}).get("completion_tokens"),
    )


async def _run_completion(
    body: dict,
    messages: List[dict],
    model: str,
    family: str,
    tools: Optional[List[dict]],
    tool_choice: Any,
    valid_tool_names: set,
) -> tuple:
    """Core completion logic shared by OpenAI and Anthropic endpoints.

    Returns (response_text, tools_out, total_usage, reasoning).
    """
    effective_tools = None if tool_choice == "none" else tools

    messages = await preprocess_images(messages)
    converted = convert_messages(messages, effective_tools, tool_choice, model, family)
    payload = upstream_payload(model, converted, body, family)

    data = await call_upstream(payload)
    text = upstream_text(data)
    reasoning = upstream_reasoning(data)
    log_glm_think_ratio(text, data.get("usage"), family)
    total_usage = dict(data.get("usage") or {})

    response_text, tools_out = parse_tool_calls(text, family, valid_tool_names)

    if effective_tools:
        if tools_out:
            tools_out = [t for t in tools_out if t["name"] in valid_tool_names]
            if not tools_out:
                tools_out = None

        forced = tool_choice == "required" or isinstance(tool_choice, dict)
        auto_misfire = (
            tool_choice == "auto" and tools_out is None
            and looks_like_call_intent(text)
        )
        if (forced or auto_misfire) and tools_out is None:
            if family == "dsml":
                retry_block = "<" + DSML_TAG + " calls>"
            elif family == "glm-native":
                retry_block = FC_OPEN
            else:
                retry_block = TOOL_CALL_OPEN
            retry_msgs = converted + [{
                "role": "user",
                "content": ("Твой предыдущий ответ не содержал " + retry_block +
                            " блока. Не объясняй и не описывай план прозой. "
                            "Если нужен вызов - сразу сгенерируй " + retry_block +
                            " с нужным вызовом в требуемом формате."),
            }]
            data = await call_upstream(upstream_payload(model, retry_msgs, body, family))
            text = upstream_text(data)
            reasoning = upstream_reasoning(data)
            wasted = dict(total_usage)
            total_usage = dict(data.get("usage") or {})
            log.info(
                "misfire retry wasted upstream call: prompt=%s completion=%s",
                wasted.get("prompt_tokens"), wasted.get("completion_tokens"),
            )
            response_text, tools_out = parse_tool_calls(text, family, valid_tool_names)
            if tools_out:
                tools_out = [t for t in tools_out if t["name"] in valid_tool_names]
                if not tools_out:
                    tools_out = None

    return response_text, tools_out, total_usage, reasoning


# --------------------------------------------------------------------------
# Endpoints
# --------------------------------------------------------------------------

@app.post("/v1/chat/completions")
@app.post("/chat/completions")
async def chat_completions(request: Request):
    body = await request.json()

    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise HTTPException(400, "messages is required")

    model = body.get("model", "proxy-model")
    family = detect_model_family(model)
    tools = body.get("tools")
    tool_choice = body.get("tool_choice", "auto")
    stream = bool(body.get("stream", False))
    valid_tool_names = {t["function"]["name"] for t in tools
                        if t.get("type") == "function"} if tools else set()

    response_text, tools_out, total_usage, reasoning = await _run_completion(
        body, messages, model, family, tools, tool_choice, valid_tool_names)

    if stream:
        completion_id = make_completion_id()
        include_usage = bool((body.get("stream_options") or {}).get("include_usage"))
        gen = (stream_tools(completion_id, model, tools_out, total_usage, include_usage, reasoning) if tools_out
               else stream_text(completion_id, model, response_text, total_usage, include_usage, reasoning))
        return StreamingResponse(gen, media_type="text/event-stream")

    if tools_out:
        return JSONResponse(build_tool_response(model, tools_out, total_usage, reasoning))
    return JSONResponse(build_text_response(model, response_text, total_usage, reasoning))


@app.post("/v1/messages")
async def anthropic_messages(request: Request):
    body = await request.json()

    model = body.get("model", "proxy-model")
    family = detect_model_family(model)
    system = body.get("system")
    a_messages = body.get("messages")
    if not isinstance(a_messages, list) or not a_messages:
        raise HTTPException(400, "messages is required")

    a_tools = body.get("tools")
    a_tool_choice = body.get("tool_choice")
    stream = bool(body.get("stream", False))
    max_tokens = body.get("max_tokens")

    openai_tools = anthropic_to_openai_tools(a_tools)
    tool_choice = anthropic_to_openai_tool_choice(a_tool_choice)
    valid_tool_names = {t["function"]["name"] for t in openai_tools
                        if t.get("type") == "function"} if openai_tools else set()

    openai_messages = anthropic_to_openai_messages(system, a_messages)

    fake_body: dict = {"model": model, "tools": openai_tools, "tool_choice": tool_choice}
    if max_tokens is not None:
        fake_body["max_tokens"] = max_tokens
    for key in ("temperature", "top_p", "stop", "seed"):
        if key in body and body[key] is not None:
            fake_body[key] = body[key]

    response_text, tools_out, total_usage, reasoning = await _run_completion(
        fake_body, openai_messages, model, family, openai_tools, tool_choice, valid_tool_names)

    if stream:
        msg_id = make_anthropic_id()
        gen = (stream_anthropic_tools(msg_id, model, tools_out, total_usage, reasoning) if tools_out
               else stream_anthropic_text(msg_id, model, response_text, total_usage, reasoning))
        return StreamingResponse(gen, media_type="text/event-stream")

    if tools_out:
        return JSONResponse(build_anthropic_tool_response(model, tools_out, total_usage, reasoning))
    return JSONResponse(build_anthropic_text_response(model, response_text, total_usage, reasoning))


# --------------------------------------------------------------------------
# Model registry
# --------------------------------------------------------------------------

MODEL_CONTEXT = {
    "glm-5.2":            (512000, 131072),
    "glm-5.3":            (512000, 131072),
    "deepseek-v4.1-flash": (256000, 65536),
    "Qwen3.5-397b":       (261100, 131072),
    "GigaChat-3-Ultra":   (100000, 8192),
    "GigaChat-3-Pro":     (100000, 8192),
    "GigaChat-2-Max":     (100000, 8192),
    "GigaChat-Max":       (100000, 8192),
    "GigaChat-Pro":       (100000, 8192),
    "GigaChat":           (100000, 8192),
    "GigaChat-2":         (64000,  8192),
    "Gemma-4-26b":        (100000, 8192),
}
DEFAULT_MODEL_CONTEXT = (100000, 8192)

TEXT_ONLY_MODELS = {"glm-5.2", "glm-5.3", "deepseek-v4.1-flash"}

EXTRA_UPSTREAM_MODELS = ["glm-5.3", "deepseek-v4.1-flash"]
_model_cache = {"ts": 0.0, "data": None}
_MODEL_CACHE_TTL = 300


async def _fetch_upstream_models() -> List[str]:
    now = time.time()
    if _model_cache["data"] is not None and (now - _model_cache["ts"]) < _MODEL_CACHE_TTL:
        return _model_cache["data"]
    try:
        client = _get_http_client()
        r = await client.get(
            GIGACHAT_API_URL.rstrip("/") + "/models",
            headers={"Authorization": f"Bearer {UPSTREAM_API_KEY}"},
        )
        r.raise_for_status()
        data = r.json().get("data", [])
        ids = [m["id"] for m in data if isinstance(m, dict) and m.get("id")]
        ids = [i for i in ids if "embed" not in i.lower()]
        if ids:
            merged = list(dict.fromkeys(ids + EXTRA_UPSTREAM_MODELS))
            _model_cache["data"] = merged
            _model_cache["ts"] = now
            return merged
    except Exception as e:
        log.warning("_fetch_upstream_models: failed: %s", e)
    if _model_cache["data"] is not None:
        return _model_cache["data"]
    return list(dict.fromkeys(list(MODEL_CONTEXT.keys()) + EXTRA_UPSTREAM_MODELS))


@app.get("/v1/models")
async def list_models():
    ids = await _fetch_upstream_models()
    models = []
    for name in ids:
        ctx, maxtok = MODEL_CONTEXT.get(name, DEFAULT_MODEL_CONTEXT)
        input_modalities = ["text"] if name in TEXT_ONLY_MODELS else ["text", "image"]
        models.append({
            "id": name,
            "object": "model",
            "created": int(time.time()),
            "owned_by": "upstream",
            "context_window": ctx,
            "max_completion_tokens": maxtok,
            "input": input_modalities,
        })
    return {"object": "list", "data": models}


# FIX #6: Hermes probe caching — stops 5 x 404 per session
@app.get("/version")
async def get_version():
    return {"version": "0.6.0"}


@app.head("/")
async def health():
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "28000")))
