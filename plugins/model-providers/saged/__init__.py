"""saged as a Hermes Agent model provider, over saged's own API (`POST /sage/v1/chat`), not its
OpenAI-compatible one.

Why not just point Hermes at saged's /v1/chat/completions: the native route carries what that one cannot.
`session_id` keeps one conversation on one llama.cpp slot, so its prompt cache is reused turn after turn;
`nice` places the request in saged's queue; a request that has to wait says where it stands (`queued`,
`loading`, `prefill`); the final `done` carries saged's own token counts; and a used-up usage limit is a
distinct, non-retryable error rather than a bare 429.

Hermes's agent loop talks to an OpenAI-shaped client, so this plugin supplies one (ProviderProfile.create_client):
`client.chat.completions.create(...)` posts to /sage/v1/chat, reads the SSE events and hands back OpenAI-shaped
stream chunks (or one completion when `stream=False`). Nothing else of Hermes is touched.

Configuration - environment (or ~/.hermes/.env):

  SAGED_API_KEY     a saged API key with the `chat` permission (sg_<id>_<secret>). Leave it out only when saged runs with
                    [Auth] required = false: saged rejects a key it is shown that it does not know, even then.
  SAGED_BASE_URL    where saged is: https://host:8443 (a reverse proxy's address) or http://host:8690. A trailing
                    /sage/v1 or /v1 is accepted and ignored.
  SAGED_CA_CERT     path to the CA certificate that signed saged's TLS certificate, when it is not a public one
                    (saged serves it at GET /ca-cert).
  SAGED_NICE        -20..19, saged's queue priority for requests from this Hermes (default 0; saged clamps it to
                    the key's own). A higher number goes later; give a background agent 10 so people's chats go first.
  SAGED_BACKGROUND_NICE  0..19, added to the nice of a long call Hermes makes for itself with no session (context
                    compression, summaries): default 5, so the next turn of a conversation is served ahead of it. A
                    short call (an approval verdict) keeps the ordinary nice. 0 turns this off.

Select it with `hermes model` (saged), `--provider saged`, or `model.provider: saged` in config.yaml.

One file with no sibling imports, as Hermes loads a plugin's __init__.py by path. Requires `plugins.isolation:
in_process` (the default): a provider that supplies its own client cannot run in Hermes's separate plugin host.
"""
from __future__ import annotations

import json
import logging
import os
import queue
import threading
import uuid
from types import SimpleNamespace
from typing import Any, Iterator

from providers import register_provider
from providers.base import ProviderProfile

log = logging.getLogger("hermes.saged")

SAGED_NAMESPACE = uuid.UUID("5a6ed0a1-0c8e-4f0b-9d3a-6b0f1b7c2a11")   # Hermes's session ids become UUIDs under it
CONNECT_TIMEOUT = 10.0
NICE_RANGE = (-20, 19)
HEARTBEAT_SECONDS = 30.0             # an empty chunk this often while saged is silent (queued, loading, a long prefill)
BACKGROUND_NICE = 5                  # added to a long background call's nice (compression); see isBackgroundCall
QUICK_ANSWER_TOKENS = 64             # a call that asks for no more than this is a verdict, not a background job
QUICK_PROMPT_TOKENS = 4000
FINISH = {"stop": "stop", "tool_calls": "tool_calls", "length": "length"}
IMAGE_TYPES = ("image/png", "image/jpeg", "image/webp", "image/gif")


# ----------------------------------------------------------------------------- helpers

def apiRoot(base_url: str | None) -> str:
    """https://host:8443 from whatever the person wrote: a trailing /sage/v1 or /v1 is dropped."""
    root = (base_url or os.environ.get("SAGED_BASE_URL") or "").strip().rstrip("/")
    for suffix in ("/sage/v1", "/v1"):
        if root.endswith(suffix):
            root = root[: -len(suffix)].rstrip("/")
    if not root:
        raise SagedError("saged's address is not set: put SAGED_BASE_URL (for example https://saged.example:8443) "
                         "in ~/.hermes/.env", status_code=None, code="not_configured")
    return root


def sessionUuid(sessionId: Any) -> str:
    """saged wants a UUID per conversation. Hermes's own session ids are not, so they map to one stably; one that
    already is a UUID is kept. None (an auxiliary call with no session) gets a fresh one: no conversation to cache."""
    if not sessionId:
        return str(uuid.uuid4())
    text = str(sessionId)
    try:
        return str(uuid.UUID(text))
    except ValueError:
        return str(uuid.uuid5(SAGED_NAMESPACE, text))


def authHeader(api_key: str | None) -> dict:
    """saged checks a key it is shown even when it does not require one, so no key means no header."""
    return {"Authorization": f"Bearer {api_key}"} if api_key else {}


def niceFromEnv() -> int:
    raw = os.environ.get("SAGED_NICE", "").strip()
    try:
        return max(NICE_RANGE[0], min(NICE_RANGE[1], int(raw))) if raw else 0
    except ValueError:
        log.warning("SAGED_NICE=%r is not a whole number; using 0", raw)
        return 0


def backgroundNiceFromEnv() -> int:
    """How much worse than its own nice a long background call is queued (SAGED_BACKGROUND_NICE, default 5; 0 = no
    difference). saged serves one request at a time, so a context-compression call that generates for ten minutes
    would otherwise hold up the next chat turn."""
    raw = os.environ.get("SAGED_BACKGROUND_NICE", "").strip()
    try:
        return max(0, min(NICE_RANGE[1], int(raw))) if raw else BACKGROUND_NICE
    except ValueError:
        log.warning("SAGED_BACKGROUND_NICE=%r is not a whole number; using %d", raw, BACKGROUND_NICE)
        return BACKGROUND_NICE


def isBackgroundCall(session: Any, maxTokens: int | None, tokens: int) -> bool:
    """A long call Hermes makes for itself rather than for the conversation: no session of its own (compression,
    summaries, titles) and either no cap on its answer or a big prompt or answer. A short verdict such as the
    approval check (16 tokens) is not one: a command waits on it, so it keeps the ordinary place in line."""
    if session:
        return False
    return not maxTokens or maxTokens > QUICK_ANSWER_TOKENS or tokens > QUICK_PROMPT_TOKENS


def verifyFromEnv() -> bool | str:
    cert = os.environ.get("SAGED_CA_CERT", "").strip()
    return cert or True


def _text(content: Any) -> str:
    """Text of a message's content, whatever shape it came in (a string, or OpenAI's list of parts)."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return "\n".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") in ("text", "input_text"))


def wireMessages(messages: list[dict]) -> list[dict]:
    """Hermes's OpenAI-dialect messages as saged takes them. saged refuses a field it does not know on a role
    (reasoning on a user message, parts on an assistant one), so only what it names is sent. Pictures ride only in
    a user message, and only as data URLs of the four types saged takes; anywhere else they are dropped."""
    wire: list[dict] = []
    for m in messages:
        role = m.get("role")
        if role == "developer":
            role = "system"
        if role not in ("system", "user", "assistant", "tool"):
            continue
        content = m.get("content")
        if role == "user" and isinstance(content, list):
            parts = []
            for p in content:
                if not isinstance(p, dict):
                    continue
                if p.get("type") in ("text", "input_text"):
                    parts.append({"type": "text", "text": p.get("text", "")})
                elif p.get("type") in ("image_url", "input_image"):
                    url = p.get("image_url")
                    url = url.get("url") if isinstance(url, dict) else url
                    if isinstance(url, str) and url.startswith("data:") and url.split(";", 1)[0][5:] in IMAGE_TYPES:
                        parts.append({"type": "image_url", "image_url": {"url": url}})
            out: dict[str, Any] = {"role": role, "content": parts or ""}
        else:
            out = {"role": role, "content": _text(content)}
        if role == "assistant":
            calls = [{"id": c.get("id") or f"call_{i}", "type": "function",
                      "function": {"name": c["function"]["name"],
                                   "arguments": c["function"].get("arguments") if isinstance(c["function"].get("arguments"), str)
                                   else json.dumps(c["function"].get("arguments") or {})}}
                     for i, c in enumerate(m.get("tool_calls") or []) if isinstance(c, dict) and c.get("function")]
            if calls:
                out["tool_calls"] = calls
            reasoning = m.get("reasoning_content")
            if isinstance(reasoning, str) and reasoning:
                out["reasoning_content"] = reasoning
        elif role == "tool":
            out["tool_call_id"] = m.get("tool_call_id") or ""
        wire.append(out)
    return wire


def effortFor(reasoning_config: dict | None) -> str | None:
    """saged's reasoning_effort from Hermes's reasoning config: {"enabled": False} is "none" (reasoning off, always
    accepted); an effort passes through unchanged for saged to check against the model's list."""
    if not isinstance(reasoning_config, dict):
        return None
    if reasoning_config.get("enabled") is False:
        return "none"
    effort = reasoning_config.get("effort")
    return effort if isinstance(effort, str) and effort else None


ACTIVE = "active"           # the pseudo model: whichever chat model saged has on the GPUs now (as sagent's "active" mode)
FOLLOW_FILL = 0.9           # it will not move to a model whose window the conversation already fills this far


def activeOf(models: list[dict], stayWith: str | None = None, tokens: int = 0) -> dict | None:
    """The model "active" means for a request: the one on the GPUs, else saged's default, so no swap is asked of
    saged. It does not move to a model whose context is too small for what the conversation already holds
    (`tokens`, an estimate): it stays with `stayWith`, the model it last used, if that is still served."""
    if not models:
        return None
    target = (next((m for m in models if m.get("loaded") is True), None)
              or next((m for m in models if m.get("default") is True), None) or models[0])
    width = int(target.get("context_length") or 0)
    if stayWith and target.get("name") != stayWith and width and tokens >= width * FOLLOW_FILL:
        return next((m for m in models if m.get("name") == stayWith), target)
    return target


def estimateTokens(messages: list[dict]) -> int:
    """A deliberately generous guess (three characters a token) at what a conversation holds."""
    return sum(len(json.dumps(m, default=str)) for m in messages) // 3


SCALE = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


def fitEffort(effort: str | None, supported: list[str] | None) -> str | None:
    """The reasoning effort saged will take for this model. Hermes asks for the levels it knows (its default is
    "medium"), a model accepts the few its chat template names, and saged refuses any other. One the model lists, or
    "none" (always accepted), goes as it is; any other becomes the nearest listed level on the usual scale, the lower
    one when two are as near. No list (saged checks nothing for this model) or a level off the scale: as it is."""
    if not effort or not supported or effort == "none" or effort in supported or effort not in SCALE:
        return effort
    here = SCALE.index(effort)
    known = [(abs(SCALE.index(s) - here), SCALE.index(s), s) for s in supported if s in SCALE and s != "none"]
    return min(known)[2] if known else effort


# ------------------------------------------------------------------------------ errors

class SagedError(Exception):
    """A saged request that failed. `status_code`, `code` and `body` are what Hermes's error classifier reads."""

    def __init__(self, message: str, status_code: int | None = None, code: str | None = None, limit: dict | None = None):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code
        self.limit = limit
        self.body = {"error": {"message": message, "code": code, **({"limit": limit} if limit else {})}}


def errorFromResponse(status: int, raw: bytes) -> SagedError:
    try:
        error = json.loads(raw).get("error", {})
        return SagedError(error.get("message") or f"saged answered {status}", status, error.get("code"), error.get("limit"))
    except (ValueError, AttributeError):
        return SagedError(f"saged answered {status}: {raw[:200].decode('utf-8', 'replace')}", status)


def classify(error, *, status_code=None, error_code=None, message="", body=None, model=None):
    """Hermes's hook for a failure from this provider. A used-up usage limit will not clear by waiting a few
    seconds, so it is not retried; saged draining for a restart is overloaded (back off and try again)."""
    code = getattr(error, "code", None) or error_code
    if code == "quota_exceeded":
        return {"reason": "billing", "retryable": False, "should_fallback": True}
    if code == "draining" or status_code == 503:
        return {"reason": "overloaded"}
    if code == "not_configured":
        return {"reason": "auth_permanent", "retryable": False}
    return None


# ------------------------------------------------------------------------------ client

def _usage(done: dict) -> SimpleNamespace:
    """OpenAI-shaped usage, plus `provider_queue_seconds`: how long saged held the request in its own line (and loaded
    the model) before it began. A Hermes that knows the field (the sagent fork's turn_usage) leaves that out of the
    latency and tokens/second its status bar shows; any other Hermes ignores it."""
    u = (done.get("usage") or {})
    prompt, completion = int(u.get("input_tokens") or 0), int(u.get("output_tokens") or 0)
    timing = done.get("timing") or {}
    queued = float(timing.get("queue_seconds") or 0.0)
    generating = float(timing.get("generation_seconds") or 0.0)
    log.info("saged: queued %.1fs, prefill %.1fs, generated %d tokens in %.1fs%s", queued, float(timing.get("prefill_seconds") or 0.0),
             completion, generating, f" ({completion / generating:.1f} tok/s)" if generating > 0 and completion else "")
    return SimpleNamespace(prompt_tokens=prompt, completion_tokens=completion,
                           total_tokens=int(u.get("total_tokens") or prompt + completion),
                           prompt_tokens_details=SimpleNamespace(cached_tokens=0),
                           provider_queue_seconds=queued)


def _chunk(model, delta=None, finish=None, usage=None) -> SimpleNamespace:
    choices = [] if usage is not None else [SimpleNamespace(index=0, delta=delta or SimpleNamespace(
        role=None, content=None, tool_calls=None, reasoning_content=None, reasoning=None), finish_reason=finish)]
    return SimpleNamespace(id="saged", object="chat.completion.chunk", model=model, choices=choices, usage=usage)


def _delta(**fields) -> SimpleNamespace:
    base = dict(role=None, content=None, tool_calls=None, reasoning_content=None, reasoning=None)
    base.update(fields)
    return SimpleNamespace(**base)


class SagedClient:
    """The slice of the OpenAI client Hermes uses: `chat.completions.create`. One saged request per call."""

    # A complete client: Hermes must not wrap it in its own wire adapter or async shim (as for its ACP shims).
    HERMES_SKIP_TRANSPORT_WRAP = True
    HERMES_SKIP_ASYNC_WRAP = True

    def __init__(self, *, api_key: str | None = None, base_url: str | None = None, default_headers: dict | None = None,
                 nice: int | None = None, **_: Any):
        self.api_key = api_key or os.environ.get("SAGED_API_KEY", "")
        self.root = apiRoot(base_url)
        self.base_url = self.root + "/sage/v1"
        self.nice = niceFromEnv() if nice is None else nice
        self._headers = {**(default_headers or {}), **authHeader(self.api_key)}
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))
        self.is_closed = False
        self._open: set = set()
        self._efforts: dict[str, list[str] | None] = {}
        self._followed: str | None = None            # the model "active" last meant

    def close(self) -> None:
        self.is_closed = True
        for response in list(self._open):
            try:
                response.close()
            except Exception:
                pass

    def _modelList(self) -> list[dict] | None:
        """saged's model list, fresh (GET /sage/v1/models); None when it cannot be asked."""
        import httpx
        try:
            r = httpx.get(self.base_url + "/models", headers=self._headers, timeout=CONNECT_TIMEOUT, verify=verifyFromEnv())
            r.raise_for_status()
            return r.json().get("models") or None
        except Exception as e:
            log.debug("saged model list failed: %s", e)
            return None

    def _resolve(self, model: str | None, messages: list[dict]) -> str | None:
        """The model a request names. "active" is whichever saged has loaded (see activeOf), asked before every
        request, so a conversation never makes saged swap models; anything else is as written."""
        if model != ACTIVE:
            return model
        models = self._modelList()
        chosen = activeOf(models or [], self._followed, estimateTokens(messages))
        if chosen is None:
            if self._followed:
                return self._followed
            raise SagedError("saged could not be asked which model is on its GPUs, so \"active\" has nothing to follow; "
                             "name a model instead", status_code=503, code="unavailable")
        name = chosen.get("name")
        if name != self._followed:
            log.info("saged: active model is %s%s", name, f" (was {self._followed})" if self._followed else "")
        self._followed = name
        return name

    def _supportedEfforts(self, model: str | None) -> list[str] | None:
        """The reasoning efforts saged lists for `model`, asked once per client. None: it checks nothing, or could
        not be asked - the request then goes as written and saged's own answer is the error."""
        if model not in self._efforts:
            import httpx
            listed = None
            try:
                r = httpx.get(self.base_url + "/models", headers=self._headers, timeout=CONNECT_TIMEOUT, verify=verifyFromEnv())
                r.raise_for_status()
                listed = next((m.get("reasoning_efforts") for m in r.json().get("models", []) if m.get("name") == model), None)
            except Exception as e:
                log.debug("saged efforts for %s unknown: %s", model, e)
            self._efforts[model] = listed
        return self._efforts[model]

    # -- the request

    def _payload(self, model, messages, tools, max_tokens, reasoning_effort, sessionId, nice: int | None = None) -> dict:
        payload: dict[str, Any] = {"session_id": sessionId, "model": model, "messages": wireMessages(messages)}
        if tools:
            payload["tools"] = tools
        if max_tokens:
            payload["max_tokens"] = int(max_tokens)
        if reasoning_effort:
            payload["reasoning_effort"] = reasoning_effort
        nice = self.nice if nice is None else nice
        if nice:
            payload["nice"] = nice
        return payload

    def _events(self, payload: dict, timeout: Any) -> Iterator[dict]:
        import httpx
        # No read timeout: a request waiting its turn in saged's queue is silent until it starts, and that can be
        # minutes. A dead connection ends the stream; Hermes's own request timeout does not apply to the wait.
        limits = httpx.Timeout(connect=CONNECT_TIMEOUT, read=None, write=60.0, pool=CONNECT_TIMEOUT)
        try:
            with httpx.Client(timeout=limits, verify=verifyFromEnv()) as http:
                with http.stream("POST", self.base_url + "/chat", json=payload, headers=self._headers) as response:
                    self._open.add(response)
                    try:
                        if response.status_code != 200:
                            response.read()
                            raise errorFromResponse(response.status_code, response.content)
                        for line in response.iter_lines():
                            if not line.startswith("data:"):
                                continue                                            # blank lines and `:` comments
                            body = line[5:].strip()
                            if body != "[DONE]":
                                yield json.loads(body)
                        # `[DONE]` is last, and the loop runs on to the end of the response: hanging up before saged
                        # has finished writing it is, to saged, a client that went away.
                    finally:
                        self._open.discard(response)
        except httpx.ConnectError as e:
            raise SagedError(f"Could not reach saged at {self.root}: {e}", status_code=503, code="unavailable") from e
        except httpx.TimeoutException as e:
            raise SagedError(f"saged at {self.root} timed out: {e}", status_code=504, code="timeout") from e
        except httpx.HTTPError as e:
            raise SagedError(f"The connection to saged broke: {e}", status_code=502, code="connection") from e

    def _create(self, *, model: str | None = None, messages: list | None = None, tools: list | None = None,
                stream: bool = False, timeout: Any = None, max_tokens: int | None = None,
                max_completion_tokens: int | None = None, reasoning_effort: str | None = None,
                extra_body: dict | None = None, **_: Any) -> Any:
        model = self._resolve(model, messages or [])
        named = (extra_body or {}).get("saged_session")
        session = sessionUuid(named)
        nice = self.nice
        if isBackgroundCall(named, max_tokens or max_completion_tokens, estimateTokens(messages or [])):
            nice = min(NICE_RANGE[1], self.nice + backgroundNiceFromEnv())
        if reasoning_effort:
            reasoning_effort = fitEffort(reasoning_effort, self._supportedEfforts(model))
        payload = self._payload(model, messages or [], tools, max_tokens or max_completion_tokens, reasoning_effort, session, nice)
        events = self._chunks(payload, model, timeout)
        return events if stream else self._collect(events, model)

    def _beats(self, payload: dict, timeout: Any) -> Iterator[dict | None]:
        """`_events`, plus a None whenever HEARTBEAT_SECONDS pass with nothing from saged. A request waiting its turn
        (one slot, so minutes) or prefilling a big prompt is silent, and Hermes kills a stream that sends it no chunk
        for 900s. The reading is done on a thread so the beat can come while it is blocked."""
        found: queue.Queue = queue.Queue()
        stop = threading.Event()

        def pump():
            try:
                for event in self._events(payload, timeout):
                    if stop.is_set():
                        return                                  # the consumer is gone; leaving closes the response
                    found.put(("event", event))
                found.put(("end", None))
            except BaseException as e:                          # handed to the consumer, who raises it
                found.put(("error", e))

        threading.Thread(target=pump, daemon=True, name="saged-stream").start()
        try:
            while True:
                try:
                    kind, value = found.get(timeout=HEARTBEAT_SECONDS)
                except queue.Empty:
                    yield None
                    continue
                if kind == "event":
                    yield value
                elif kind == "error":
                    raise value
                else:
                    return
        finally:
            stop.set()

    def _chunks(self, payload: dict, model: str | None, timeout: Any) -> Iterator[SimpleNamespace]:
        """saged's events as OpenAI stream chunks. Tool calls come whole in `done`, never as fragments, so they
        are sent as one delta at the end. A queue/loading/prefill event becomes an empty chunk: it says nothing to
        show, but a request that waits its turn is silent for a while and Hermes should see it is alive."""
        yield _chunk(model, _delta(role="assistant"))
        finished = False
        # Read to the end (`[DONE]`), not just to `done`: a client that hangs up before then is a cancellation to saged.
        for event in self._beats(payload, timeout):
            if event is None:
                yield _chunk(model)                  # still waiting: tells Hermes the stream is alive
                continue
            kind = event.get("type")
            if kind == "thinking":
                yield _chunk(model, _delta(reasoning_content=event.get("text", "")))
            elif kind == "content":
                yield _chunk(model, _delta(content=event.get("text", "")))
            elif kind in ("queued", "loading", "prefill"):
                log.info("saged: %s%s", kind, f" (position {event['position']})" if "position" in event else "")
                yield _chunk(model)
            elif kind == "error":
                raise SagedError(event.get("message") or "saged ended the request", 429 if event.get("code") == "quota_exceeded" else 500,
                                 event.get("code"), event.get("limit"))
            elif kind == "done":
                response = event.get("response") or {}
                message = response.get("message") or {}
                calls = message.get("tool_calls") or []
                if calls:
                    yield _chunk(model, _delta(tool_calls=[
                        SimpleNamespace(index=i, id=c.get("id"), type="function",
                                        function=SimpleNamespace(name=c["function"]["name"], arguments=c["function"].get("arguments", "")))
                        for i, c in enumerate(calls)]))
                reason = "length" if response.get("truncated") else ("tool_calls" if calls else FINISH.get(response.get("finish_reason"), "stop"))
                yield _chunk(model, finish=reason)
                yield _chunk(model, usage=_usage(response))
                finished = True
        if finished:
            return
        raise SagedError("saged's response ended before the turn was complete", status_code=502, code="incomplete")

    @staticmethod
    def _collect(chunks: Iterator[SimpleNamespace], model: str | None) -> SimpleNamespace:
        content, reasoning, calls, finish, usage = [], [], [], "stop", None
        for chunk in chunks:
            if chunk.usage is not None:
                usage = chunk.usage
            for choice in chunk.choices:
                d = choice.delta
                content.append(d.content or "")
                reasoning.append(d.reasoning_content or "")
                calls.extend(d.tool_calls or [])
                finish = choice.finish_reason or finish
        message = SimpleNamespace(role="assistant", content="".join(content) or None, tool_calls=calls or None,
                                  reasoning_content="".join(reasoning) or None, reasoning="".join(reasoning) or None,
                                  reasoning_details=None)
        return SimpleNamespace(id="saged", model=model, choices=[SimpleNamespace(index=0, message=message, finish_reason=finish)],
                               usage=usage or SimpleNamespace(prompt_tokens=0, completion_tokens=0, total_tokens=0,
                                                              prompt_tokens_details=SimpleNamespace(cached_tokens=0)))


# ----------------------------------------------------------------------------- profile

class SagedProfile(ProviderProfile):
    """saged: its own client, its own model list, and a session id that keeps one conversation on one slot."""

    def create_client(self, **client_kwargs: Any) -> SagedClient:
        return SagedClient(**client_kwargs)

    def build_api_kwargs_extras(self, *, reasoning_config: dict | None = None, session_id=None, cache_scope_id=None,
                                **context: Any):
        # The compression lineage's root keeps one slot across a context compression; the session id is the fallback.
        scope = cache_scope_id or session_id
        effort = effortFor(reasoning_config)
        return {"saged_session": scope} if scope else {}, ({"reasoning_effort": effort} if effort else {})

    def _models(self, api_key: str | None, base_url: str | None, timeout: float) -> list[dict] | None:
        import httpx
        try:
            r = httpx.get(apiRoot(base_url) + "/sage/v1/models", headers=authHeader(api_key or os.environ.get("SAGED_API_KEY", "")),
                          timeout=timeout, verify=verifyFromEnv())
            r.raise_for_status()
            return r.json().get("models")
        except Exception as e:
            log.debug("saged model list failed: %s", e)
            return None

    def fetch_models(self, *, api_key: str | None = None, base_url: str | None = None, timeout: float = 8.0):
        """The served models, behind "active": the pseudo model that follows whichever one is on the GPUs."""
        models = self._models(api_key, base_url, timeout)
        return [ACTIVE, *(m["name"] for m in models)] if models else None

    _contexts: dict[str, int] = {}
    _contextsAt = 0.0

    def get_model_context_length(self, model: str) -> int | None:
        """The model's window as saged reports it. Hermes asks this first, before it probes the address as a generic
        custom endpoint - a probe that cannot use SAGED_CA_CERT, fails, and lands on its built-in 131072 for any
        "qwen" name. One list per five minutes (a failed one is tried again after thirty seconds)."""
        import time
        age = time.monotonic() - SagedProfile._contextsAt
        if model not in SagedProfile._contexts and age > 30 or age > 300:
            listed = self._models(None, None, 3.0)
            SagedProfile._contextsAt = time.monotonic()
            if listed:
                SagedProfile._contexts = {m["name"]: int(m["context_length"]) for m in listed if m.get("context_length")}
                if (now := activeOf(listed)) and now.get("context_length"):
                    SagedProfile._contexts[ACTIVE] = int(now["context_length"])
        return SagedProfile._contexts.get(model)

    def live_context_length(self, model: str, *, api_key: str = "", base_url: str = "") -> int | None:
        listed = self._models(api_key, base_url, 8.0) or []
        for m in ([activeOf(listed)] if model == ACTIVE and listed else listed):
            if m and (model == ACTIVE or m.get("name") == model) and m.get("context_length"):
                return int(m["context_length"])
        return None


register_provider(SagedProfile(
    name="saged",
    aliases=("sagent", "sage"),
    display_name="saged",
    description="saged, the sagent GPU host, over its own /sage/v1 API",
    env_vars=("SAGED_API_KEY", "SAGED_BASE_URL"),
    base_url="",
    auth_type="api_key",
    classify_api_error=classify,
    supports_vision=False,
    # `hermes doctor` probes /models with a plain HTTPS client that cannot use SAGED_CA_CERT, so on a LAN saged with
    # a private CA it would report a certificate failure that chat itself does not have.
    supports_health_check=False,
))
