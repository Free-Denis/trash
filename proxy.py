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
from typing import Any, Optional, List

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("openai-tool-proxy")

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------

# Живой гейтвей (2026-10-20): liveaccess проксирует только /v1/gc.
# v2 на живом гейтвее отсутствует (404), CI-хост live-query-direct-ci05293545
# (старый дефолт) мёртв (503 "Application is not available"). v1 +
# унифицированный tool-calling (см. detect_model_family/parse_tool_calls)
# работает для всех моделей, включая glm-5.2.
GIGACHAT_API_URL = os.environ.get("GIGACHAT_API_URL", "http://liveaccess/v1/gc")
UPSTREAM_API_KEY = os.environ.get("JPY_API_TOKEN", "")
REQUEST_TIMEOUT = float(os.environ.get("REQUEST_TIMEOUT", "300"))
API_DELAY_SECONDS = float(os.environ.get("API_DELAY_SECONDS", "2"))
# Жёсткий лимит параллельных upstream-запросов (см. комментарий у
# EFFECTIVE_UPSTREAM_CONCURRENCY ниже - гейтвей режет параллельность).
UPSTREAM_CONCURRENCY = int(os.environ.get("UPSTREAM_CONCURRENCY", "1"))
# Retry policy for transient upstream errors (429 rate-limit, 5xx server errors).
# 429 от гейтвея GigaChat - частая причина «Summarization failed: 502 (no body)»
# в pi: тяжёлый compaction-запрос режется rate-limiter'ом, прокси раньше
# оборачивал ВСЁ ≥400 в 502 без различий. Теперь 429/5xx ретраятся с
# экспоненциальным backoff, а финальная ошибка отдаётся с читаемым телом.
RETRY_MAX_ATTEMPTS = int(os.environ.get("RETRY_MAX_ATTEMPTS", "6"))
RETRY_BASE_DELAY = float(os.environ.get("RETRY_BASE_DELAY", "5.0"))
RETRY_MAX_DELAY = float(os.environ.get("RETRY_MAX_DELAY", "60.0"))
# Гейтвей GigaChat режет РПА параллельных запросов (ThrottlerException / 429)
# даже когда они «логически независимы». Compaction в pi-ai шлёт историю и
# turn-prefix SUMMARIZATION ПАРАЛЛЕЛЬНО (Promise.all - см. compaction.js:563),
# а reasoning-модели тратят на такой запрос много секунд. Чтобы не давить
# upstream двумя одновременными тяжёлыми POST'ами, прокси держит жёсткий лимит
# 1 in-flight upstream-запрос в любой момент времени - даже если pi прислал
# два запроса подряд (вторая встанет в очередь, дождётся освобождения).
# Проверено эмпирически: 8 последовательных запросов с 0.5с зазором проходят
# без 429, а 10 параллельных -> 9 из 10 отвегают 429.
# Default 1; переопределяется env UPSTREAM_CONCURRENCY, но имейте в виду:
# значение >1 почти гарантированно ловит 429 на этой модели запросов.
EFFECTIVE_UPSTREAM_CONCURRENCY = max(1, int(os.environ.get("UPSTREAM_CONCURRENCY", "1")))

_last_invoke: float = 0.0
_invoke_lock = asyncio.Lock()
_upstream_semaphore = asyncio.Semaphore(EFFECTIVE_UPSTREAM_CONCURRENCY)


class UpstreamError(Exception):
    """Ошибка upstream с сохранением статус-кода и тела.

    Отличается от HTTPException тем, что несёт осмысленный status_code (429 для
    rate-limit, 502 для 5xx и т.д.) вместо безусловного 502, и читаемое тело -
    чтобы pi-ai / компакшен могли отличить rate-limit от overflow (422) и не
    показывать пользователю «502 status code (no body)».
    """

    def __init__(self, status_code: int, body: str):
        self.status_code = status_code
        self.body = body
        super().__init__(f"Upstream {status_code}: {body[:500]}")

# Qwen (Hermes-style, JSON-в-тегах) и GLM (arg_key/arg_value XML, БЕЗ JSON)
# используют одни и те же обёрточные теги <tool_call></tool_call>, но
# совершенно разный синтаксис ВНУТРИ них - поэтому и system-инструкция, и
# парсер выбираются по имени модели ИЗ ЗАПРОСА, а не по фиксированному env var.
#
# Клиент шлёт "model" ровно как называется модель на upstream ("Qwen3.5-397b",
# "glm5.1") - имя определяет и family (протокол разбора), и то, какое имя
# модели уйдёт в legacy API. Если понадобится алиас/переименование на
# upstream-стороне - переопредели через UPSTREAM_MODEL_QWEN/UPSTREAM_MODEL_GLM,
# иначе клиентское имя идёт как есть.
# Промаркированные env-переопределения upstream-имени (UPSTREAM_MODEL_QWEN и
# т.п.) — опциональные алиасы. Если алиас НЕ задан, в upstream уходит клиентское
# имя модели как есть: это КРИТИЧНО, т.к. /v1/models гейтвея отдаёт живые имена
# (glm-5.3, deepseek-v4.1-flash, GigaChat-Max, ...), и промаркированный family-
# fallback «qwen -> Qwen3.5-397b» (до 2026-11-12) маршрутировал ВЕСЬ трафик
# GigaChat*/glm-5.3/deepseek в Qwen3.5-397b — т.е. клиент, запросивший
# GigaChat-Max, на самом деле общался с Qwen.
_UPSTREAM_ALIAS_QWEN = os.environ.get("UPSTREAM_MODEL_QWEN", "").strip()
_UPSTREAM_ALIAS_GLM = os.environ.get("UPSTREAM_MODEL_GLM", "").strip()


def resolve_upstream_model(model: str, family: str) -> str:
    """Имя модели в upstream payload.

    - family "glm" (GLM-5.1, arg_key/arg_value XML) — имя из запроса как есть,
      либо алиас UPSTREAM_MODEL_GLM, если задан.
    - family "qwen" — имя из запроса как есть (клиент шлёт имя, под которым
      модель зарегистрирована на гейтвее). Алиас UPSTREAM_MODEL_QWEN
      применяется ТОЛЬКО если явно задан (legacy-алиас для Qwen).
    """
    m = (model or "").strip()
    if family == "glm":
        return _UPSTREAM_ALIAS_GLM or m
    if family == "qwen" and _UPSTREAM_ALIAS_QWEN and m.lower().startswith("qwen"):
        return _UPSTREAM_ALIAS_QWEN
    return m


# --------------------------------------------------------------------------
# Per-model reasoning_effort defaults.
# --------------------------------------------------------------------------
# Гейтвей принимает reasoning_effort (low/medium/high/xhigh/...) и реально
# меняет глубину рассуждений (проверено 2026-11-12: у deepseek-v4.1-flash
# xhigh даёт больше reasoning-токенов, чем low/medium/high; у glm-5.3 тоже).
# Hermes НЕ пробрасывает reasoning_effort в custom OpenAI-прокси (для
# localhost-бейз-урла _supports_reasoning_extra_body() == False), поэтому
# единственный способ задать глубину по умолчанию — здесь, в payload.
# Ключ — нормализованное (lower, без version-dashes) имя модели; значение —
# effort, который уходит в upstream, ЕСЛИ клиент сам не прислал
# reasoning_effort (клиентский параметр всегда приоритетнее).
# Переопределяется env: GIGACHAT_REASONING_<MODEL> (MODEL в виде
# uppercase, точки/штрихи -> _), например GIGACHAT_REASONING_DEEPSEEK_V4_1_FLASH.
_MODEL_REASONING_DEFAULTS: "dict[str, str]" = {
    "deepseek-v4.1-flash": "xhigh",
    "deepseek-v4.1": "xhigh",
    "deepseek-v4": "xhigh",
}


def _normalize_model_key(model: str) -> str:
    m = (model or "").strip().lower()
    # "v4.1" -> "v4_1" и т.п. (точки внутри версий), убрать пробелы/слэши
    m = m.replace(" ", "").replace("/", "-")
    m = re.sub(r"\.(\d)", r"_\1", m)
    return m


def resolve_reasoning_effort(model: str, body: dict) -> Optional[str]:
    """Эффективный reasoning_effort для upstream-payload.

    Приоритет: явный reasoning_effort из клиентского body > per-model default
    из _MODEL_REASONING_DEFAULTS > None (не отправлять).
    """
    explicit = body.get("reasoning_effort")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()
    if isinstance(explicit, (int, float)) or explicit in (True, False):
        return None
    key = _normalize_model_key(model)
    # Точные ключи
    for k, v in _MODEL_REASONING_DEFAULTS.items():
        if key == _normalize_model_key(k):
            return v
    # Env-переопределение: GIGACHAT_REASONING_DEEPSEEK_V4_1_FLASH
    env_key = "GIGACHAT_REASONING_" + key.upper().replace(".", "_").replace("-", "_")
    env_val = os.environ.get(env_key, "").strip()
    if env_val:
        return env_val
    return None


def detect_model_family(model_name: str) -> str:
    """
    Определяет протокол tool-calling по имени модели из запроса.
    - glm, glm-5.1 -> GLM-протокол (arg_key/arg_value XML, без JSON; GLM-5.1)
    - glm-5.2, glm-5.3 -> нативный GLM-протокол function_calls/invoke/parameter
    - deepseek, deepseek-v4.1-flash -> JSON-протокол (Qwen-формат, универсальный)
    - всё остальное (qwen, GigaChat*, Gemma*, и новые имена) -> JSON-протокол
      (qwen-формат). Список моделей в гейтвее GigaChat обновляется постоянно,
      поэтому на неизвестном имени НЕ падаем 400'ом, а используем самый
      универсальный JSON-формат - его лучше всего соблюдают модели.
    """
    m = (model_name or "").lower()
    if "glm" in m and "5.2" not in m and "5.3" not in m:
        # GLM-5.1: arg_key/arg_value XML без JSON.
        return "glm"
    if "deepseek" in m:
        # DeepSeek v4.x: родной DSML-протокол (calls/invoke/parameter с
        # тегами <｜DSML｜ ...>). Проверено 2026-11-12: с DSML-инструкцией
        # модель следует формату 2/2 и корректно идёт multi-turn; в qwen-family
        # она дрейфовала в DSML-теги, которые парсер не знал -> raw-текст.
        return "dsml"
    # glm-5.2, glm-5.3 и всё остальное: унифицированный JSON-протокол (qwen-формат).
    # 2026-10-20: гейтвей унифицировал tool-calling - glm-5.2 следует
    # стандартному JSON-формату так же, как qwen3.5-397b (проверено
    # напрямую на upstream, 3/3). Парсер при этом остаётся универсальным
    # (parse_tool_calls принимает и JSON, и XML, и голые теги) - страховка
    # от дрифта модели.
    return "qwen"


app = FastAPI(title="openai-tool-proxy")


# --------------------------------------------------------------------------
# Image upload: GigaChat поддерживает vision через attachments, но требует
# сначала загрузить картинку на /files (возвращает file_id), затем указать
# его в поле "attachments" сообщения. Этот модуль эмулирует OpenAI image_url:
# загружает картинку и прикрепляет file_id к сообщению.
# --------------------------------------------------------------------------

_image_cache: dict[str, str] = {}  # sha256(image_url) -> file_id


async def upload_image_to_gigachat(image_url: str) -> Optional[str]:
    """Загрузить картинку в GigaChat /files и вернуть file_id.

    Принимает:
      - data URI: data:image/png;base64,...
      - HTTP(S) URL: скачивается сначала

    Кэширует по SHA256(image_url) чтобы не пере-загружать на ретраях.
    Возвращает file_id или None при ошибке (логирует warning).
    """
    hashed = hashlib.sha256(image_url.encode()).hexdigest()
    if hashed in _image_cache:
        return _image_cache[hashed]

    # Разбор data URI или скачивание по URL
    data_match = re.match(r"data:(.+?);base64,(.+)", image_url)
    if data_match:
        content_type = data_match.group(1)
        image_bytes = b64mod.b64decode(data_match.group(2))
    else:
        try:
            async with httpx.AsyncClient(timeout=30) as client:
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
        async with httpx.AsyncClient(timeout=60) as client:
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
    """Загрузить image_url части в GigaChat и добавить attachments к сообщениям.

    Для каждого user-сообщения с image_url content parts:
      1. Загрузить картинку в GigaChat /files → file_id
      2. Добавить file_id в "attachments" массив сообщения
      3. Убрать image_url parts из content (оставить только text)

    Должен вызываться ДО convert_messages, чтобы attachments прошли
    в upstream payload.
    """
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
            # Заменить content на text-only (пустая строка если текста нет)
            m["content"] = text_parts if text_parts else ""

    return messages


@app.exception_handler(UpstreamError)
async def upstream_error_handler(request: Request, exc: UpstreamError):
    """Прозрачно пробросить upstream status_code клиенту с читаемым JSON-телом.

    Раньше любая upstream-ошибка (429 rate-limit, 5xx, 422 overflow) терялась
    в безусловном 502 с пустым телом - pi-ai видел «502 status code (no body)»
    и не мог отличить rate-limit от overflow. Теперь:
      - 429 -> 429 клиенту (pi-ai распознаёт rate-limit по статусу)
      - 422 -> 422 клиенту (pi-ai детектит overflow по телу «exceeds...»)
      - 5xx -> 502 клиенту (gateway), но с телом
    """
    status = exc.status_code if exc.status_code in (429, 422, 413) else 502
    # Тело - осмысленный текст, который pi-ai/overflow-детектор может сматчить.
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
# Qwen native (Hermes-style) tool-calling protocol.
# Формат ровно такой, на каком Qwen дообучен нативно (tokenizer_config.json /
# chat_template): <tools> JSON-схема в system, модель отвечает <tool_call>
# {"name":..,"arguments":..}</tool_call> XML-блоками (несколько подряд -
# parallel calls). Результаты возвращаются как user-сообщение с
# <tool_response>...</tool_response>. Никакого своего протокола не изобретаем.
# --------------------------------------------------------------------------

TOOL_CALL_OPEN = "<tool_call>"
TOOL_CALL_CLOSE = "</tool_call>"
TOOL_RESPONSE_OPEN = "<tool_response>"
TOOL_RESPONSE_CLOSE = "</tool_response>"

TOOL_CALL_RE = re.compile(
    re.escape(TOOL_CALL_OPEN) + r"\s*(.*?)\s*" + re.escape(TOOL_CALL_CLOSE),
    re.DOTALL,
)

# GLM-4.6+ нативный протокол (glm-5.2): блок function_calls с одним или
# несколькими invoke/parameter. Модель генерирует ровно этот формат, когда
# инструкция дана в том же виде (проверено 2026-10-19).
FC_OPEN = "<function_calls>"
FC_CLOSE = "</function_calls>"
FC_BLOCK_RE = re.compile(
    re.escape(FC_OPEN) + r"\s*(.*?)\s*" + re.escape(FC_CLOSE), re.DOTALL)
FC_INVOKE_RE = re.compile(
    r'<invoke\s+name="([^"]*)"[^>]*>(.*?)</invoke>\s*', re.DOTALL)
FC_PARAM_RE = re.compile(
    r'<parameter\s+name="([^"]*)"[^>]*>(.*)</parameter>\s*', re.DOTALL)

# DeepSeek v4.x нативный tool-протокол (DSML): блок <｜DSML｜ calls> с одним или
# несколькими <｜DSML｜ invoke> / <｜DSML｜ parameter>. Это РОДНОЙ формат DeepSeek
# (deepseek-v4.1-flash генерирует именно его, если не сдвинуть дистрибуцию
# qwen-инструкцией). Проверено 2026-11-12: с DSML-инструкцией модель следует
# формату 2/2 и корректно продолжает multi-turn (оба формата результата
# tool-вызова — Qwen <tool_response> и DSML tool_calls_result — работают).
# Без этого прокси шёл в "qwen" family и модель дрейфовала в DSML-теги,
# которые парсер не знал -> raw-текст вместо tool_calls (баг, который чиним).
# DeepSeek v4.x native tool protocol (DSML): <｜DSML｜ calls> block containing one
# or more <｜DSML｜ invoke> / <｜DSML｜ parameter>. This is the native format of
# DeepSeek (deepseek-v4.1-flash emits exactly this unless its distribution is
# shifted by a qwen instruction). Verified on 2026-11-12: with the DSML
# instruction the model follows the format 2/2 and correctly continues multi-turn
# (both tool-result formats — Qwen tool_response and DSML tool_calls_result — work).
# Without this the proxy was using the "qwen" family and the model drifted into
# DSML tags that the parser didn't recognize -> raw text instead of tool_calls.
DSML_TAG = "\uFF5CDSML\uFF5C"
# The model natively emits a space after the tag: "<｜DSML｜ calls>". Match both
# spaced and unspaced so we don't drop calls on spacing drift.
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
    "<" + DSML_TAG + r"\s*parameter\s+([^>]*?)(/?)>", re.DOTALL)
DSML_PARAM_CLOSE = "</" + DSML_TAG + " parameter>"
DSML_PARAM_CLOSE_UNS = "</" + DSML_TAG + "parameter>"
DSML_ATTR_RE = re.compile(r'([A-Za-z_][\w-]*)\s*=\s*"([^"]*)"')


def parse_dsml_params(body: str) -> dict:
    """Parses <｜DSML｜ parameter name="x" string="true">value</｜DSML｜ parameter>
    from the body of an invoke block. Returns a dict of name -> value.

    The string="false" attribute means the value is a non-string (number / bool /
    array / object): try json.loads, fall back to the string. string="true"
    (the default) is always a string."""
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
    """Parses the contents of a single DSML calls block into a list of
    {name, arguments}. Multiple invokes in a row = parallel calls."""
    calls = []
    for inv in DSML_INVOKE_RE.finditer(raw):
        name = inv.group(1).strip()
        if not name:
            continue
        calls.append({"name": name, "arguments": parse_dsml_params(inv.group(2))})
    return calls


def render_dsml_tool_call(name: str, args: dict) -> str:
    """Renders a single call in DSML form (for multi-turn history)."""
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



# Текст инструкции - дословно как в официальном chat_template соответствующей
# модели. Не перефразируется: модель дообучена именно на этой формулировке,
# отклонение теряет accuracy без явной причины.

# Qwen (Hermes-style): JSON-объект ВНУТРИ <tool_call>.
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

# GLM (glm47-style): НЕ JSON. Имя функции - плоский текст сразу после
# открывающего тега, аргументы - парами <arg_key>/<arg_value>. Взято дословно
# из утёкшего сырого промпта GLM-5.1 (см. vLLM issue #39611/#39614) - не
# придумано, реально сгенерированный chat_template.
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

# GLM-5.2 нативный (GLM-4.6/4.7 generation): function_calls/invoke/parameter.
# Формат сверен с реальным ответом glm-5.2 (2026-10-19): модель сама
# генерирует именно его, когда инструкция написана в этом виде.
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

# GLM: имя функции сразу после <tool_call>, затем 0+ пар arg_key/arg_value.
GLM_ARG_PAIR_RE = re.compile(
    r"<arg_key>\s*(.*?)\s*</arg_key>\s*<arg_value>\s*(.*?)\s*</arg_value>",
    re.DOTALL,
)

# GLM включает reasoning по умолчанию - без вырезания <think> блок утечёт в
# response_text как обычный ответ пользователю. У Qwen3.5 (как настроено
# сейчас) это не наблюдалось - НЕ трогаем этот путь для qwen.
GLM_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def coerce_glm_arg_value(raw: str) -> Any:
    """
    GLM отдаёт значения аргументов как голый текст (не JSON) - см. примеры
    в реальных багрепортах ("Vancouver", "ls -la /path/to/dir/"). Как GLM
    сериализует сложные типы (списки/объекты) внутри <arg_value> - НЕ
    задокументировано в найденных источниках, это предположение снизу:
    пробуем json.loads (переживёт числа/bool/массивы/объекты), иначе строка.
    ПРОВЕРЬ на реальных ответах с не-строковыми параметрами.
    """
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def parse_glm_tool_call_content(raw: str) -> Optional[dict]:
    """Парсит содержимое одного <tool_call>...</tool_call> в GLM-формате
    (имя-текст + arg_key/arg_value пары) в {"name", "arguments"}."""
    name_match = re.match(r"^\s*(.*?)\s*(?:<arg_key>|$)", raw, re.DOTALL)
    name = name_match.group(1).strip() if name_match else ""
    if not name:
        return None
    args = {}
    for key, value in GLM_ARG_PAIR_RE.findall(raw):
        args[key] = coerce_glm_arg_value(value)
    return {"name": name, "arguments": args}

PC_CLOSE = "</parameter>"
FC_PARAM_TAG_RE = re.compile(r"<parameter\s+([^>]*?)(/?)>", re.DOTALL)
FC_ATTR_RE = re.compile(r'([A-Za-z_][\w-]*)\s*=\s*"([^"]*)"')


def parse_fc_params(body: str) -> dict:
    """Парсит параметры из тела invoke-блока (GLM-5.2 нативный). Модель
    выдаёт ДВЕ формы (проверено эмпирически 2026-10-19):
      1. <parameter name="x">value</parameter>
      2. <parameter x="value" /> - само-закрывающийся, значение в атрибуте
    Возвращает dict name -> value (со сдвигом типов через coerce).
    """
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
    """Fallback GLM-5.2: модель иногда выдаёт голый тег <write>...</write>
    (с <parameter> внутри) без обёрток function_calls / invoke.
    Возвращает [{"name","arguments","span"}] для блоков, содержащих
    параметр-теги; сортировано по позиции в тексте.
    """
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
    """Парсит содержимое одного function_calls-блока (GLM-5.2 нативный) в
    список {"name", "arguments"}. Несколько invoke подряд - parallel calls."""
    calls = []
    for inv in FC_INVOKE_RE.finditer(raw):
        name = inv.group(1).strip()
        if not name:
            continue
        args = parse_fc_params(inv.group(2))
        calls.append({"name": name, "arguments": args})
    return calls
def escape_tool_result(content: str) -> str:
    """Экранирует результат функции, чтобы он не мог преждевременно
    закрыть/открыть <tool_response>/<tool_call> обёртку (prompt injection
    через сырые данные, возвращаемые функцией)."""
    content = content.replace(TOOL_RESPONSE_CLOSE, "&lt;/tool_response&gt;")
    content = content.replace(TOOL_RESPONSE_OPEN, "&lt;tool_response&gt;")
    content = content.replace(TOOL_CALL_OPEN, "&lt;tool_call&gt;")
    content = content.replace(TOOL_CALL_CLOSE, "&lt;/tool_call&gt;")
    content = content.replace(FC_OPEN, "&lt;function_calls&gt;")
    content = content.replace(FC_CLOSE, "&lt;function_calls&gt;")
    return content


# --------------------------------------------------------------------------
# Request -> upstream conversion
# --------------------------------------------------------------------------

def build_system_prompt(messages: List[dict], tools: Optional[List[dict]],
                        tool_choice: Any, model: str = "", family: str = "qwen") -> Optional[str]:
    """
    Собрать системный промпт для upstream: клиентский system-текст как есть
    (без подмены/перевода) + tool-протокол нужного семейства, если переданы tools.
    """
    base_system = "\n\n".join(
        _content_to_text(m.get("content"))
        for m in messages if m.get("role") == "system"
    ).strip()

    parts: List[str] = []
    if base_system:
        parts.append(base_system)

    if tools:
        fn_defs = [t["function"] for t in tools if t.get("type") == "function"]
        # По одному JSON-объекту функции на строку внутри <tools> - ровно так,
        # как рендерит родной chat_template Qwen/GLM.
        tools_json = "\n".join(json.dumps(fn, ensure_ascii=False) for fn in fn_defs)
        block = get_tool_protocol(family).replace("{tools_json}", tools_json)

        if tool_choice == "required":
            block += TOOL_REQUIRED_SUFFIX
        elif isinstance(tool_choice, dict):
            forced = tool_choice.get("function", {}).get("name")
            if forced:
                block += TOOL_FORCED_SUFFIX.format(name=forced)
        # tool_choice == "none" -> в эндпоинте tools уже обнулены.
        parts.append(block)

    return "\n\n".join(parts) if parts else None


def _content_to_text(content: Any) -> str:
    """OpenAI content can be a string or a list of parts. Flatten to text."""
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


def convert_messages(messages: List[dict], tools: Optional[List[dict]],
                     tool_choice: Any, model: str = "", family: str = "qwen") -> List[dict]:
    """
    Convert an OpenAI message list into something the 3-role upstream accepts.

    Key transformations:
      - All system messages are merged into ONE leading system message
        (plus Hermes tool protocol).
      - assistant messages carrying `tool_calls` -> rendered as <tool_call>
        XML blocks, exactly like the model would generate them itself.
      - role:"tool" result messages -> user text wrapped in <tool_response>.
      - multimodal content -> flattened text.
    """
    system_prompt = build_system_prompt(messages, tools, tool_choice, model, family)
    out: List[dict] = []
    if system_prompt:
        out.append({"role": "system", "content": system_prompt})

    for m in messages:
        role = m.get("role")

        if role == "system":
            continue  # already merged

        if role == "tool":
            # Result of a previous tool call. Upstream has no `tool` role.
            # Qwen/GLM-Jason: wrap in <tool_response> (Qwen's own
            # chat_template shape). GLM-native: <tool_call> (its
            # native FC format). DSML (DeepSeek): <tool_call>
            # (its native tool-result format — deepseek-v4.x expects this,
            # verified 2026-11-12: it reliably chains the next DSML call after
            # a <tool_call> user turn).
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
            # Re-render historical tool calls as <tool_call> blocks so the
            # model sees the exact shape it would have generated itself -
            # avoids distribution shift in multi-turn tool use. Синтаксис
            # содержимого переключается по family так же, как парсинг.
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
                    # DeepSeek: re-render history in its native DSML form so the
                    # model sees exactly what it generated itself (no distribution shift).
                    blocks.append(render_dsml_tool_call(name, args))
                else:
                    payload = json.dumps({"name": name, "arguments": args}, ensure_ascii=False)
                    blocks.append(f"{TOOL_CALL_OPEN}\n{payload}\n{TOOL_CALL_CLOSE}")
            rendered = "\n".join(blocks)
            extra = _content_to_text(m.get("content"))
            content = (extra + "\n" + rendered).strip() if extra else rendered
            out.append({"role": "assistant", "content": content})
            continue

        # Plain user / assistant message.
        if role in ("user", "assistant"):
            content = _content_to_text(m.get("content"))
            msg = {"role": role, "content": content}
            # Preserve GigaChat attachments (file_id list from image upload).
            if m.get("attachments"):
                msg["attachments"] = m["attachments"]
            out.append(msg)
        else:
            # Unknown role -> treat as user, don't drop it.
            out.append({"role": "user", "content": _content_to_text(m.get("content"))})

    # Upstream may dislike consecutive same-role messages; merge them.
    return _merge_adjacent(out)


def _merge_adjacent(messages: List[dict]) -> List[dict]:
    merged: List[dict] = []
    for m in messages:
        if merged and merged[-1]["role"] == m["role"] and m["role"] != "system":
            merged[-1]["content"] = (merged[-1]["content"] + "\n\n" + m["content"]).strip()
            # Merge attachments if the next message has them.
            if m.get("attachments"):
                merged[-1].setdefault("attachments", []).extend(m["attachments"])
        else:
            merged.append(dict(m))
    return merged


# --------------------------------------------------------------------------
# Response parsing: detect tool call vs plain text
# --------------------------------------------------------------------------

def extract_json_object(text: str) -> Optional[dict]:
    """
    Try hard to pull a JSON object out of a model reply.
    Returns the parsed dict, or None if no usable JSON is found.
    """
    s = text.strip()

    # 1. Strip ``` / ```json fences if present.
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", s, re.DOTALL)
    if fence:
        s = fence.group(1).strip()

    # 1a. Some models (glm-5.3, verified 2026-11-12) wrap the JSON in
    #     parentheses: ({"name":..,"arguments":..}). Strip a balanced
    #     outer pair of parens.
    while s.startswith("(") and s.endswith(")") and s.count("(") == 1 and s.count(")") == 1:
        s = s[1:-1].strip()

    # 1b. Normalize "::" as a JSON key-value separator. Some GigaChat models
    #     emit {"name"::"value"} instead of {"name":"value"}. Only touches a
    #     colon-pair that directly follows a closing quote (safe for strings).
    s = re.sub(r'"\s*::', '":', s)

    # 2. Direct parse.
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass

    # 3. Balanced-brace scan: find the first {...} that parses.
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
    """
    Эвристика: ответ выглядит как ПРОЗА-НАМЕРЕНИЕ вызвать функцию, но без
    <tool_call>. Типичный сбой: модель пишет «надо вызвать функцию» / «вот
    мой план» вместо самого вызова. Используется только при tool_choice=auto,
    чтобы решить, стоит ли сделать один ретрай с напоминанием.
    """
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
        # Кодинг-ассистенты: намерение в виде глагола будущего (эмпирика
        # 2026-10-20: glm-5.2 пишет «Создам файл и запущу его» и не
        # вызывает тул - без ретрая сессия обрывается).
        "создам", "создаю", "запишу", "напишу", "запущу", "запускаю",
        "сделаю", "выполню", "проверю", "добавлю", "изменю", "изменяю",
        "исправлю", "починю", "прочитаю", "открою", "установлю", "скачаю",
        "let me create", "let me write", "let me run", "let me make",
        "i'll create", "i'll write", "i'll run", "i'll make",
        "i'm creating", "i'm going to create",
    )
    return any(m in t for m in markers)


def parse_tool_calls(text: str, family: str = "qwen", tool_names=None) -> tuple:
    """
    Вычленяет ВСЕ блоки tool-вызовов из ответа модели.
    НЕЗАВИСИМО ОТ ФОРМАТА (унифицированный парсинг, проверено
    эмпирически 2026-10-20: гейтвей унифицировал tool-calling и
    модель может выдать любой из форматов):
      1. JSON {"name":..,"arguments":..} внутри tool_call - qwen-формат
         (Qwen*, GigaChat*, glm-5.2 - унифицированный протокол);
      2. имя + arg_key/arg_value внутри tool_call (GLM-5.1; пробуют
         первыми при family=glm, потом JSON-fallback);
      3. XML-блоки function_calls / invoke / parameter (нативный GLM);
      4. голые tool-теги с parameter-детьми (дрифт GLM).

    Возвращает (response_text, tools):
      - response_text - исходный текст без блоков вызовов (обычный ответ
        пользователю, если вызовов не было или они шли вперемешку с текстом);
      - tools - список {"name", "arguments"} или None, если вызовов нет.
    """
    # 1a) DSML — DeepSeek native tool protocol. When family == "dsml" the model
    #     emits <｜DSML｜ calls> blocks; parse them first and return so the JSON/qwen/FC
    #     heuristics below do not mangle the native format.
    if family == "dsml":
        dsml_calls: List[dict] = []
        for raw_block in DSML_BLOCK_RE.findall(text):
            dsml_calls.extend(parse_dsml_block(raw_block))
        if dsml_calls:
            dsml_rest = DSML_BLOCK_RE.sub(" ", text)
            dsml_rest = GLM_THINK_RE.sub("", dsml_rest).strip()
            return dsml_rest, (dsml_calls or None)
        # No DSML block found — fall through to the generic heuristics
        # (model may have drifted to JSON / FC on a stray turn).
    parsed_calls: List[dict] = []
    bare_calls: List[dict] = []

    # 1) tool_call-блоки: JSON (все семейства) либо arg_key (glm первыми).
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

    # 2) XML-блоки function_calls (нативный GLM-формат).
    if not parsed_calls:
        for raw in FC_BLOCK_RE.findall(text):
            parsed_calls.extend(parse_fc_block(raw))

    # 3) Голые tool-теги (<name> с parameter-детьми).
    if not parsed_calls and tool_names:
        bare_calls = parse_bare_tool_blocks(text, tool_names)

    # 3b) ГОЛЫЙ tool call: модель (glm-5.3, проверено 2026-11-12) иногда
    #     отдаёт ВЕСЬ ответ как JSON-объект {"name":..,"arguments":..} (иногда
    #     в скобках) БЕЗ обёрток в <tool_call>. Если нет ни одного блока из 1-3,
    #     пробуем распарсить весь текст как tool call и сверять name с
    #     валидными инструментами. Только если имя совпало — иначе это
    #     обычный JSON-ответ пользователю и оставляем его текстом.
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

    # Вырезаем блоки вызовов из текста.
    if naked_call:
        # Весь ответ — сам вызов: видимого текста нет.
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
# Upstream call
# --------------------------------------------------------------------------

async def _upstream_post(url: str, payload: dict, headers: dict) -> httpx.Response:
    """Один POST в upstream, с спенинм throttle (API_DELAY_SECONDS) И ретраями
    для transient-ошибок (429 rate-limit, 5xx server errors).

    Возвращает httpx.Response успешного ответа (2xx). Для 4xx-клиентских
    ошибок (кроме 429) ретраев нет - они не transient (422 = валидация
    запроса, 401 = токен, 403 = доступ). Финальный бросается как UpstreamError.
    """
    global _last_invoke
    last_exc: Optional[Exception] = None
    last_resp: Optional[httpx.Response] = None

    for attempt in range(1, RETRY_MAX_ATTEMPTS + 1):
        async with _upstream_semaphore:
            if API_DELAY_SECONDS > 0:
                async with _invoke_lock:
                    elapsed = time.perf_counter() - _last_invoke
                    if elapsed < API_DELAY_SECONDS:
                        await asyncio.sleep(API_DELAY_SECONDS - elapsed)
                    _last_invoke = time.perf_counter()

        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
            resp = await client.post(url, json=payload, headers=headers)

        if resp.status_code < 400:
            return resp  # success

        last_resp = resp
        # Transient? 429 (rate limit) or 5xx (server). Retry with backoff.
        # NOTE: 422 (validation, incl. overflow) is NOT retried - it won't
        # succeed on retry and would just waste upstream quota.
        is_transient = resp.status_code == 429 or resp.status_code >= 500
        if not is_transient or attempt >= RETRY_MAX_ATTEMPTS:
            break

        # Backoff: exponential with jitter, capped. Respect Retry-After if present.
        # Jitter критичен: compaction шлёт 2 запроса параллельно (Promise.all),
        # если оба словили 429 и оба ретраят через РАВНЫЙ delay - они стукнут в
        # upstream одновременно СНОВА и снова получат 429. Jitter разводит их.
        # Base 5с (внутри прокси), с учётом от 5с throttle-окна upstream'а.
        # На тяжёлом compaction-запросе reasoning может идти >10с, поэтому
        # первый ретрай через 5с бесполезен - поднимаем потолок до 60с.
        base = min(RETRY_BASE_DELAY * (2 ** (attempt - 1)), RETRY_MAX_DELAY)
        delay = base * (0.5 + random.random())  # 50-150% of base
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

    # Exhausted retries (or non-transient 4xx). Raise with status + body.
    assert last_resp is not None
    raise UpstreamError(last_resp.status_code, last_resp.text)


async def call_upstream(payload: dict) -> dict:
    headers = {"Content-Type": "application/json"}
    if UPSTREAM_API_KEY:
        headers["Authorization"] = f"Bearer {UPSTREAM_API_KEY}"
    url = GIGACHAT_API_URL.rstrip("/") + "/chat/completions"
    payload.pop('stop', None)
    resp = await _upstream_post(url, payload, headers)
    return resp.json()


def upstream_payload(model: str, messages: List[dict], body: dict, family: str = "qwen") -> dict:
    """Build a minimal upstream payload, passing through safe sampling params."""
    upstream_model_name = resolve_upstream_model(model, family)
    payload: dict = {
        "model": upstream_model_name,
        "messages": messages,
    }
    for key in ("temperature", "top_p", "max_tokens", "stop", "presence_penalty",
                "frequency_penalty", "seed"):
        if key in body and body[key] is not None:
            payload[key] = body[key]
    # Reasoning-параметры: гейтвей их принимает без 400 (проверено 2026-11-12:
    # reasoning_effort для glm-5.3, enable_thinking/thinking для deepseek/qwen).
    # reasoning_effort: клиентский параметр приоритетнее; если клиент не прислал —
    # применяем per-model default из _MODEL_REASONING_DEFAULTS (deepseek-v4.1-flash
    # -> xhigh). Hermes в custom-прокси reasoning_effort не шлёт, поэтому default
    # здесь — единственный способ задать глубину рассуждений по умолчанию.
    _re = resolve_reasoning_effort(model, body)
    if _re:
        payload["reasoning_effort"] = _re
    for key in ("enable_thinking", "thinking"):
        if key in body and body[key] is not None:
            payload[key] = body[key]

    # ДОБАВЛЕНО (не было в исходнике): без стоп-последовательности на
    # </tool_call> модель, если upstream не темплейтит это сама, может после
    # вызова сама дописать себе фейковый <tool_response> с придуманным
    # результатом. Проверить эмпирически, что upstream реально уважает "stop".
    if body.get("tools"):
        # FIX: дефолтный completion-бюджет гейтвея = 2048 токенов. Для
        # reasoning-модели + большого tool_call JSON этого не хватает:
        # вывод обрезается посреди JSON (finish=stop, completion_tokens
        # ровно 2048) -> невалидный JSON -> парсинг падает -> сырой текст
        # уходит клиенту (harness показывает его вместо исполнения тула).
        # При передаче tools держим floor (переопределяется env).
        # Тяжёлые reasoning-модели (glm-5.3: до 5-6K reasoning-токенов на
        # простой запрос, проверено 2026-11-12) получают удвоенный floor —
        # иначе reasoning съедает бюджет и tool_call JSON режется.
        floor = int(os.environ.get("GIGACHAT_MAX_TOKENS_FLOOR", "16384"))
        if "glm-5.3" in (model or "").lower():
            floor = max(floor, int(os.environ.get("GIGACHAT_MAX_TOKENS_FLOOR_REASONING", "32768")))
        mt = payload.get("max_tokens")
        if mt is None or mt < floor:
            payload["max_tokens"] = floor
        # Оба стоп-тега для всех семейств: модель может дрифтовать между
        # JSON (tool_call) и XML (function_calls) форматами - не давать
        # ей дописывать текст после любого из них.
        stop_tags = [TOOL_CALL_CLOSE, FC_CLOSE]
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


# BUGFIX: upstream отдаёт reasoning ОТДЕЛЬНЫМ полем message.reasoning_content
# (стандартное OpenAI-поле, которое pi-ai парсит как thinking_delta - см.
# openai-completions.js, reasoningFields = ["reasoning_content",...]). Раньше
# прокси читал только message.content и терял reasoning целиком - при
# max_tokens, не достаточном для завершения reasoning, клиент получал пустой
# ответ с finish=stop. Никаких inline  тегов upstream НЕ отдаёт
# (проверено эмпирически на glm-5.2 и Qwen3.5-397b), поэтому GLM_THINK_RE
# выше - страховочный fallback для теоретического inline-режима, не основной путь.
def upstream_text(data: dict) -> str:
    try:
        return data["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, TypeError):
        return ""


def upstream_reasoning(data: dict) -> str:
    """Достать reasoning_content из ответа upstream. Возвращается как есть
    (может быть пустой строкой, если модель не рассуждала или reasoning
    отключён на стороне upstream)."""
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
    """Upstream подтверждённо отдаёт usage в стандартной OpenAI форме
    (prompt_tokens/completion_tokens/total_tokens) - просто защищаемся от
    отсутствующего/пустого словаря (например когда total_usage ещё не
    инициализирован или upstream вернул usage: null)."""
    return {
        "prompt_tokens": (raw or {}).get("prompt_tokens", 0),
        "completion_tokens": (raw or {}).get("completion_tokens", 0),
        "total_tokens": (raw or {}).get("total_tokens", 0),
    }


def build_text_response(model: str, text: str, usage: dict, reasoning: str = "") -> dict:
    message: dict = {"role": "assistant", "content": text}
    # Пробрасываем reasoning_content, который pi-ai парсит в thinking-блок
    # (см. reasoningFields в openai-completions.js). Пустую строку не шлём,
    # чтобы не плодить пустые thinking-блоки у клиентов, считающих наличие
    # поля за "модель думала".
    if reasoning:
        message["reasoning_content"] = reasoning
    return {
        "id": make_completion_id(),
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": "stop",
        }],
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
    message: dict = {
        "role": "assistant",
        "content": None,
        "tool_calls": tool_calls,
    }
    # Reasoning может идти ВМЕСТЕ с tool_call: модель сначала рассуждает, потом
    # вызывает функцию. content=null, но reasoning_content присутствует.
    if reasoning:
        message["reasoning_content"] = reasoning
    return {
        "id": make_completion_id(),
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": "tool_calls",
        }],
        "usage": normalize_usage(usage),
    }


# --------------------------------------------------------------------------
# Streaming (faked): upstream gives one shot, we slice it into valid SSE chunks
# --------------------------------------------------------------------------

def sse(data: dict) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


def stream_text(completion_id: str, model: str, text: str, usage: Optional[dict] = None,
                include_usage: bool = False, reasoning: str = ""):
    created = int(time.time())
    base = {"id": completion_id, "object": "chat.completion.chunk",
            "created": created, "model": model}

    # role chunk
    yield sse({**base, "choices": [{"index": 0,
              "delta": {"role": "assistant"}, "finish_reason": None}]})

    # reasoning chunks: pi-ai парсит delta.reasoning_content как thinking_delta
    # (см. openai-completions.js, reasoningFields = ["reasoning_content",...]).
    # Шлём ДО content, чтобы thinking-блок шёл перед текстом - так же, как
    # upstream отдаёт: сначала reasoning_content, потом content.
    if reasoning:
        for token in re.findall(r"\S+\s*", reasoning) or [reasoning]:
            yield sse({**base, "choices": [{"index": 0,
                      "delta": {"reasoning_content": token}, "finish_reason": None}]})

    # content chunks: slice by word so clients that render incrementally still work
    for token in re.findall(r"\S+\s*", text) or [text]:
        yield sse({**base, "choices": [{"index": 0,
                  "delta": {"content": token}, "finish_reason": None}]})

    yield sse({**base, "choices": [{"index": 0, "delta": {},
              "finish_reason": "stop"}]})

    # OpenAI-совместимый usage-чанк: отдельный чанк с пустым choices и полем
    # usage, отправляется ТОЛЬКО если клиент попросил stream_options.include_usage.
    # Раньше usage в стриме не было ВООБЩЕ - это и есть причина "плохо считается
    # контекст/деньги", если твой клиент читает usage из стрима, а не из
    # финального non-stream ответа.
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

    # Reasoning (если есть) - ДО tool_call дельт, как и в stream_text перед content.
    if reasoning:
        for token in re.findall(r"\S+\s*", reasoning) or [reasoning]:
            yield sse({**base, "choices": [{"index": 0,
                      "delta": {"reasoning_content": token}, "finish_reason": None}]})

    # Each tool_call delta needs `index` so the client can assemble them.
    for i, t in enumerate(tools):
        call_id = "call_" + uuid.uuid4().hex[:24]
        # First delta for this call: id, type, name, empty arguments.
        yield sse({**base, "choices": [{"index": 0, "delta": {"tool_calls": [{
            "index": i, "id": call_id, "type": "function",
            "function": {"name": t["name"], "arguments": ""},
        }]}, "finish_reason": None}]})
        # Second delta: full arguments string for this call.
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
    # Anthropic формат: thinking - отдельный content_block перед text.
    # pi-ai anthropic.js парсит content_block.type=="thinking" в thinking-блок.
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
    # thinking-блок (если есть) - ДО text-блока, как в Anthropic API.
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
    # thinking-блок (если есть) - ДО tool_use-блоков.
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
# Endpoint
# --------------------------------------------------------------------------

def log_glm_think_ratio(text: str, usage: dict, family: str) -> None:
    """Диагностика "usage больше видимого текста": считает, сколько символов
    ответа сидит внутри <think> и вырезается перед тем, как уйти клиенту -
    именно эти токены объясняют completion_tokens >> длину видимого ответа."""
    if family != "glm":
        return
    think_len = sum(len(m) for m in GLM_THINK_RE.findall(text))
    log.info(
        "glm raw completion: total_len=%d think_len=%d completion_tokens=%s",
        len(text), think_len, (usage or {}).get("completion_tokens"),
    )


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

    # tool_choice == "none" disables tools entirely.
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
        # Drop hallucinated function names; keep the rest.
        if tools_out:
            tools_out = [t for t in tools_out if t["name"] in valid_tool_names]
            if not tools_out:
                tools_out = None

        # Решаем, нужен ли ретрай:
        #  - forced (required / конкретная функция): всегда, если вызова нет;
        #  - auto: только если ответ ВЫГЛЯДИТ как проза-намерение вызвать
        #    функцию (типичный сбой «надо вызвать...» вместо <tool_call>).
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
            # ВАЖНО: usage, отдаваемый КЛИЕНТУ, должен отражать реальный размер
            # ТЕКУЩЕГО контекста (это использует opencode для % заполнения
            # окна - см. getContextWindowUsage, читает tokens последнего
            # assistant-сообщения, не накопительно). Если сюда просуммировать
            # оба вызова (исходный + ретрай) - opencode увидит скачок usage
            # на этом сообщении и провал на следующем, хотя реальный контекст
            # не менялся. Поэтому total_usage = usage ПОСЛЕДНЕГО вызова.
            # Настоящую суммарную стоимость (включая слитый впустую первый
            # вызов) - только логируем, отдельно от того, что видит клиент.
            wasted = dict(total_usage)
            total_usage = dict(data.get("usage") or {})
            log.info(
                "misfire retry wasted upstream call: prompt=%s completion=%s "
                "(not counted in client-facing usage, context-size semantics only)",
                wasted.get("prompt_tokens"), wasted.get("completion_tokens"),
            )
            response_text, tools_out = parse_tool_calls(text, family, valid_tool_names)
            if tools_out:
                tools_out = [t for t in tools_out if t["name"] in valid_tool_names]
                if not tools_out:
                    tools_out = None
        # If still nothing: fall through to plain text per design.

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
    effective_tools = None if tool_choice == "none" else openai_tools
    valid_tool_names = {t["function"]["name"] for t in openai_tools
                        if t.get("type") == "function"} if openai_tools else set()

    openai_messages = anthropic_to_openai_messages(system, a_messages)
    openai_messages = await preprocess_images(openai_messages)
    converted = convert_messages(openai_messages, effective_tools, tool_choice, model, family)

    fake_body: dict = {"model": model, "tools": openai_tools, "tool_choice": tool_choice}
    if max_tokens is not None:
        fake_body["max_tokens"] = max_tokens
    for key in ("temperature", "top_p", "stop", "seed"):
        if key in body and body[key] is not None:
            fake_body[key] = body[key]

    payload = upstream_payload(model, converted, fake_body, family)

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
            data = await call_upstream(upstream_payload(model, retry_msgs, fake_body, family))
            text = upstream_text(data)
            reasoning = upstream_reasoning(data)
            wasted = dict(total_usage)
            total_usage = dict(data.get("usage") or {})
            log.info(
                "anthropic misfire retry wasted: prompt=%s completion=%s",
                wasted.get("prompt_tokens"), wasted.get("completion_tokens"),
            )
            response_text, tools_out = parse_tool_calls(text, family, valid_tool_names)
            if tools_out:
                tools_out = [t for t in tools_out if t["name"] in valid_tool_names]
                if not tools_out:
                    tools_out = None

    if stream:
        msg_id = make_anthropic_id()
        gen = (stream_anthropic_tools(msg_id, model, tools_out, total_usage, reasoning) if tools_out
               else stream_anthropic_text(msg_id, model, response_text, total_usage, reasoning))
        return StreamingResponse(gen, media_type="text/event-stream")

    if tools_out:
        return JSONResponse(build_anthropic_tool_response(model, tools_out, total_usage, reasoning))
    return JSONResponse(build_anthropic_text_response(model, response_text, total_usage, reasoning))


# --------------------------------------------------------------------------
# Model registry: контекстные окна + динамический список с гейтвея
# --------------------------------------------------------------------------
# Гейтвей GigaChat не отдаёт контекстные окна в /models - задаём вручную.
# Значения консервативные (по эмпирическим пробам, см. пробы 2026-09).
# Новые модели из списка получают DEFAULT_MODEL_CONTEXT.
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

# GigaChat не отдаёт input modalities в /models. Тесты эмпирически показали,
# какие модели принимают attachments (vision) — см. тесты 2026-09.
# glm-5.2, glm-5.3, deepseek-v4.1-flash — text-only (422 EventException при attachments).
# Остальные модели из списка MODEL_CONTEXT — vision-capable.
TEXT_ONLY_MODELS = {"glm-5.2", "glm-5.3", "deepseek-v4.1-flash"}

# Модели, которых гейтвей ЕЩЁ НЕ отдаёт в /models, но которые реально работают
# на upstream (проверено напрямую 2026-11-12: chat/completions 200 для обоих).
# Объединяем с живым списком, чтобы клиенты (hermes /model-пикер, pi, opencode)
# видели их сразу, не дожидаясь обновления /models на гейтвее.
EXTRA_UPSTREAM_MODELS = ["glm-5.3", "deepseek-v4.1-flash"]
_model_cache = {"ts": 0.0, "data": None}
_MODEL_CACHE_TTL = 300  # 5 минут


async def _fetch_upstream_models() -> List[str]:
    """Получить список моделей с гейтвея (кэш 5 мин), отбросив Embeddings.
    Фоллбэк на последний кэш / статический список, если гейтвей недоступен.
    Всегда объединяет результат с EXTRA_UPSTREAM_MODELS (модели, которые
    гейтвей ещё не объявил, но принимает)."""
    now = time.time()
    if _model_cache["data"] is not None and (now - _model_cache["ts"]) < _MODEL_CACHE_TTL:
        return _model_cache["data"]
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            r = await client.get(
                GIGACHAT_API_URL.rstrip("/") + "/models",
                headers={"Authorization": f"Bearer {UPSTREAM_API_KEY}"},
            )
            r.raise_for_status()
            data = r.json().get("data", [])
        ids = [m["id"] for m in data if isinstance(m, dict) and m.get("id")]
        # Exclude embeddings models (not chat-capable).
        ids = [i for i in ids if "embed" not in i.lower()]
        if ids:
            merged = list(dict.fromkeys(ids + EXTRA_UPSTREAM_MODELS))
            _model_cache["data"] = merged
            _model_cache["ts"] = now
            return merged
    except Exception as e:
        log.warning("_fetch_upstream_models: failed to fetch /models: %s", e)
    # Fallback: last cache, else static list (known models + extras).
    if _model_cache["data"] is not None:
        return _model_cache["data"]
    return list(dict.fromkeys(list(MODEL_CONTEXT.keys()) + EXTRA_UPSTREAM_MODELS))


@app.get("/v1/models")
async def list_models():
    """Динамический список моделей: подтягиваем /models с гейтвея GigaChat
    (кэш 5 мин), фильтруем Embeddings, добавляем контекстные окна.
    Если гейтвей не отвечает - фоллбэчим на последний кэш / статический список.
    Контекстные окна гейтвей не отдаёт - задаём вручную (проверены эмпирически),
    новые модели получают DEFAULT_MODEL_CONTEXT."""
    ids = await _fetch_upstream_models()
    models = []
    for name in ids:
        ctx, maxtok = MODEL_CONTEXT.get(name, DEFAULT_MODEL_CONTEXT)
        # input modalities: text-only модели — ["text"], остальные — ["text","image"].
        # Неизвестные модели считаем vision-capable (over-claiming безопаснее:
        # upstream сам отклонит image если модель его не поддерживает).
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


@app.head("/")
async def health():
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "28000")))
