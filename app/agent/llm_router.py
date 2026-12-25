"""Approach A (production path): Gemini native function-calling.

PLAIN-ENGLISH SUMMARY: this file is the ONLY place in the app that talks to
Google's Gemini API. Everywhere else in the code (orchestrator.py, etc.)
works with a simple, generic message format (plain dicts with "role" and
"content", like OpenAI's chat format). This file's job is to translate that
generic format into whatever shape Gemini's SDK actually wants, send the
request, and translate the response back into a simple `LLMResult`. If we
ever swapped to a different AI provider, this is the only file we'd need to
rewrite -- the rest of the app doesn't know or care which AI is being used.

Stateless wrapper around one generate_content call so the orchestrator's
ReAct-style loop can call it repeatedly. The public interface (call_llm ->
LLMResult) is provider-agnostic by design -- orchestrator.py and
research/experiment.py depend only on this shape, not on Gemini specifics,
so swapping providers again later only touches this file.

Message format accepted (generic, matches app.agent.orchestrator):
    {"role": "system", "content": str}
    {"role": "user", "content": str}
    {"role": "assistant", "content": str|None, "tool_calls": [{"id","name"... via function.name/arguments}]}
    {"role": "tool", "tool_call_id": str, "name": str, "content": json str}
"""
from __future__ import annotations

import concurrent.futures  # standard library: runs the (blocking) Gemini call on a worker thread so we can enforce a hard time limit on it
import json
import time
from dataclasses import dataclass

from app import config


class QuotaExceededError(RuntimeError):
    """Free-tier daily request quota exhausted for the configured model.
    Distinct from app.tools._failure.ToolFailure (a simulated application
    failure) -- this is real infrastructure/account state, not retryable
    within the session, and callers (eval/run_eval.py, research/experiment.py)
    should stop issuing further calls and report remaining work as not run.
    """


class LLMTimeoutError(RuntimeError):
    """Gemini itself didn't respond within our patience window (not a quota
    problem, not a tool problem -- the request was simply too slow, usually
    because Google's servers are under heavy load). Observed once in manual
    testing: a single call took ~215 seconds.

    Without this, a slow response just leaves the UI showing "Thinking..."
    indefinitely with no feedback at all -- bad for a live demo. This
    bounds the wait to GEMINI_CALL_TIMEOUT_SECONDS and fails fast with a
    clear message instead, so the user always gets a timely answer one way
    or the other.
    """


# A small thread pool just for running the blocking Gemini SDK call so
# `future.result(timeout=...)` can time it out. Python can't forcibly kill a
# thread, so a timed-out call may keep running in the background even after
# we've given up on it and reported the timeout -- but it never affects
# correctness (its result, if it ever arrives, is simply discarded), only
# wastes a bit of quota on an abandoned attempt.
_executor = concurrent.futures.ThreadPoolExecutor(max_workers=4, thread_name_prefix="gemini-call")


def run_with_timeout(func, *args, timeout: float | None = None, **kwargs):
    """Runs any blocking call (typically a Gemini SDK call) on a worker
    thread and raises LLMTimeoutError if it doesn't finish within `timeout`
    seconds (defaults to GEMINI_CALL_TIMEOUT_SECONDS). Shared by call_llm
    (chat/tool-calling, via _generate_with_retry below) and
    app/agent/vision.py's business-card extraction, so neither call path
    can hang indefinitely if Gemini's servers are slow.
    """
    limit = timeout or config.GEMINI_CALL_TIMEOUT_SECONDS
    future = _executor.submit(func, *args, **kwargs)
    try:
        return future.result(timeout=limit)
    except concurrent.futures.TimeoutError:
        raise LLMTimeoutError(
            f"Gemini did not respond within {limit:.0f} seconds -- its servers may "
            "be under heavy load right now. Please try again."
        ) from None


_client = None


def _get_client():
    global _client
    if _client is None:
        from google import genai

        _client = genai.Client(api_key=config.GEMINI_API_KEY)
    return _client


@dataclass
class LLMResult:
    content: str | None
    tool_calls: list[dict]  # [{"id", "name", "arguments": dict}]
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float


def _schema_to_gemini(schema):
    """Our TOOLS list (in orchestrator.py) describes each tool's inputs using
    normal JSON-Schema, e.g. {"type": "string"}. Gemini wants the same idea
    but spelled in UPPERCASE, e.g. {"type": "STRING"}. This function just
    walks the schema and uppercases every "type" field, recursively (so it
    also fixes nested "properties" and "items")."""
    if not isinstance(schema, dict):
        return schema
    out = {}
    for k, v in schema.items():
        if k == "type" and isinstance(v, str):
            out[k] = v.upper()
        elif k == "properties" and isinstance(v, dict):
            out[k] = {pk: _schema_to_gemini(pv) for pk, pv in v.items()}
        elif k == "items":
            out[k] = _schema_to_gemini(v)
        else:
            out[k] = v
    return out


def _tools_to_gemini(tools: list[dict]):
    from google.genai import types

    decls = []
    for t in tools:
        fn = t["function"]
        decls.append(
            types.FunctionDeclaration(
                name=fn["name"],
                description=fn.get("description", ""),
                parameters=_schema_to_gemini(fn["parameters"]),
            )
        )
    return types.Tool(function_declarations=decls)


def _messages_to_gemini(messages: list[dict]):
    """Gemini doesn't use a flat list of {role, content} messages like OpenAI
    does. Instead it wants: one separate "system_instruction" string, plus a
    list of "Content" objects where each one is tagged role="user" or
    role="model" (Gemini calls the assistant "model", not "assistant").
    So this function walks our generic message list and builds both pieces.
    A tool result is represented to Gemini as a "function_response" wrapped
    in a role="user" Content -- a bit unusual, but that's Gemini's protocol.
    """
    from google.genai import types

    system_instruction = None
    contents = []
    for m in messages:
        role = m["role"]
        if role == "system":
            system_instruction = m["content"]
        elif role == "user":
            contents.append(types.Content(role="user", parts=[types.Part(text=m["content"])]))
        elif role == "assistant":
            parts = []
            if m.get("content"):
                parts.append(types.Part(text=m["content"]))
            for tc in m.get("tool_calls") or []:
                fn = tc["function"]
                parts.append(
                    types.Part(
                        function_call=types.FunctionCall(
                            name=fn["name"], args=json.loads(fn["arguments"])
                        ),
                        # Required by Gemini 3.x thinking models to preserve
                        # reasoning continuity across a turn's tool-call loop.
                        thought_signature=tc.get("_thought_signature"),
                    )
                )
            contents.append(types.Content(role="model", parts=parts))
        elif role == "tool":
            contents.append(
                types.Content(
                    role="user",
                    parts=[
                        types.Part(
                            function_response=types.FunctionResponse(
                                name=m["name"], response=json.loads(m["content"])
                            )
                        )
                    ],
                )
            )
    return system_instruction, contents


def _quota_error_info(e) -> tuple[bool, float]:
    """Returns (is_per_minute_rate_limit, retry_delay_seconds). Gemini's 429
    covers two very different situations that must NOT be handled the same
    way: a per-minute rate limit (retryDelay ~seconds -- wait and retry) vs a
    per-day quota exhaustion (retryDelay ~hours -- stop, it won't recover
    within this run). Both surface as the same exception class/code, so the
    distinction has to come from the error body.
    """
    try:
        details = (e.details or {}).get("error", {}).get("details", [])
    except AttributeError:
        details = []
    retry_delay_s = 0.0
    is_per_minute = False
    for d in details:
        if d.get("@type", "").endswith("RetryInfo"):
            raw = d.get("retryDelay", "0s")
            retry_delay_s = float(str(raw).rstrip("s") or 0)
        if d.get("@type", "").endswith("QuotaFailure"):
            for v in d.get("violations", []):
                if "PerMinute" in v.get("quotaId", ""):
                    is_per_minute = True
    return is_per_minute, retry_delay_s


def _generate_with_retry(client, contents, gen_config_kwargs, max_attempts: int = 4):
    """Gemini's free tier occasionally returns a transient 503 'model is
    experiencing high demand' -- this is infrastructure flakiness, not a
    tool/application failure (that's what app.tools._failure simulates
    separately), so it's retried transparently with backoff rather than
    surfaced to the user as a Feature 7 failure. A 429 is split into a
    per-minute rate limit (wait out the short retryDelay and retry) vs a
    per-day quota exhaustion (raise QuotaExceededError immediately -- no
    amount of waiting within this process will help). A single attempt that
    exceeds GEMINI_CALL_TIMEOUT_SECONDS raises LLMTimeoutError immediately
    (no retry -- if it's this slow, retrying just means waiting twice as
    long for the same uncertain outcome; better to let the caller decide).
    """
    from google.genai import errors, types

    delay = 2.0
    last_error = None
    for attempt in range(max_attempts):
        try:
            return run_with_timeout(
                client.models.generate_content,
                model=config.GEMINI_MODEL,
                contents=contents,
                config=types.GenerateContentConfig(**gen_config_kwargs),
            )
        except errors.ClientError as e:
            if getattr(e, "code", None) == 429:
                is_per_minute, retry_delay_s = _quota_error_info(e)
                if is_per_minute and attempt < max_attempts - 1:
                    time.sleep(max(retry_delay_s, 1.0) + 1.0)
                    continue
                # Deliberately a short, human-readable sentence here, NOT
                # f"...: {e}" -- the raw ClientError string is the entire
                # Gemini API error body (urls, quota metric names, retry
                # tokens, ...), which is unreadable dumped straight into a
                # chat bubble. We already parsed the one useful fact
                # (when it resets) above; that's all the user needs.
                if is_per_minute:
                    message = (
                        f"Gemini's per-minute rate limit was hit for {config.GEMINI_MODEL}. "
                        "This resets within a minute -- please try again shortly."
                    )
                else:
                    hours = retry_delay_s / 3600 if retry_delay_s else None
                    when = f"in about {hours:.1f} hours" if hours else "later today"
                    message = (
                        f"Daily usage limit reached for {config.GEMINI_MODEL}. "
                        f"This resets automatically ({when}) -- it is not a bug in the app."
                    )
                raise QuotaExceededError(message) from e
            raise
        except errors.ServerError as e:
            last_error = e
            if attempt == max_attempts - 1:
                raise
            time.sleep(delay)
            delay *= 2
    raise last_error  # pragma: no cover -- unreachable, loop always returns or raises


def call_llm(messages: list[dict], tools: list[dict]) -> LLMResult:
    """The one function everything else calls. Sends one request to Gemini
    and hands back a simple, clean result: either plain text (the model is
    done talking) or a list of tool_calls (the model wants to run function(s)).
    orchestrator.py calls this in a loop, feeding tool results back in via
    `messages`, until the model stops asking for tools.
    """
    from google.genai import types

    client = _get_client()
    system_instruction, contents = _messages_to_gemini(messages)
    gemini_tool = _tools_to_gemini(tools)

    gen_config_kwargs: dict = {
        "system_instruction": system_instruction,
        "tools": [gemini_tool],
    }
    if config.GEMINI_THINKING_BUDGET is not None:
        gen_config_kwargs["thinking_config"] = types.ThinkingConfig(
            thinking_budget=config.GEMINI_THINKING_BUDGET
        )

    start = time.perf_counter()
    resp = _generate_with_retry(client, contents, gen_config_kwargs)
    latency_ms = (time.perf_counter() - start) * 1000

    # Gemini's response is a list of "parts" -- each part is either a chunk of
    # plain text OR a function call the model wants to make. We separate them
    # here: all text parts get joined into content_text, all function-call
    # parts get collected into tool_calls.
    content_text = None
    tool_calls = []
    candidate = resp.candidates[0] if resp.candidates else None
    if candidate and candidate.content and candidate.content.parts:
        for i, part in enumerate(candidate.content.parts):
            if getattr(part, "function_call", None):
                tool_calls.append(
                    {
                        "id": f"call_{i}",
                        "name": part.function_call.name,
                        "arguments": dict(part.function_call.args or {}),
                        "_thought_signature": getattr(part, "thought_signature", None),
                    }
                )
            elif getattr(part, "text", None):
                content_text = (content_text or "") + part.text

    usage = resp.usage_metadata
    # Thinking models (gemini-3.x) bill "thought" tokens as output tokens even
    # though they never appear in content_text -- fold them into completion_tokens
    # so cost estimates aren't silently understated.
    completion_tokens = 0
    if usage:
        completion_tokens = (usage.candidates_token_count or 0) + (
            usage.thoughts_token_count or 0
        )
    return LLMResult(
        content=content_text,
        tool_calls=tool_calls,
        prompt_tokens=usage.prompt_token_count if usage else 0,
        completion_tokens=completion_tokens,
        latency_ms=latency_ms,
    )
