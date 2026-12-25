# -*- coding: utf-8 -*-
"""AI Studio lane watchdog + web-lane canned-reply guard (2026-12-02).

AI Studio (lane 1): the gateway picks the account for each request itself (pinned with X-AIStudio-Account), so it
knows which account is slow. Every usable account takes its turn: the account started longest ago goes first, so
10 requests go to 10 different accounts (usable = switched on, ready, offers the model, no quota / AI Studio cooldown
for it, not resting here). It then watches the upstream stream for the first real output (reasoning / text / tool
delta):
  * an account still silent after FIRST_WAIT seconds is put to rest for SLOW_COOLDOWN seconds (other requests skip
    it) and a second account is started next to it; FIRST_WAIT later a third one (TRIES accounts at most). The first
    account that produces output wins, the others are closed. A resting account that answers after all only rests
    60 seconds (it is slow, not stuck), so a short Google-wide stall cannot bench every account for 10 minutes;
  * an account answering 429 / 5xx (e.g. "high demand") or breaking before any output rests BUSY_COOLDOWN seconds
    and the next account is started at once;
  * only when no account produced output (at most TRIES x FIRST_WAIT seconds) does the caller fall back to the next
    lane (Gemini Web, then Antigravity).
Streaming requests are passed through once the first output arrived (nothing is buffered after that).
Non-streamed OpenAI chat requests without tools are fetched as a stream upstream (so silence is visible) and
reassembled into one chat.completion JSON; other non-streamed requests keep the one-shot behaviour but still switch
accounts on 429 / 5xx.

Gemini Web (lane 2): screen_canned() turns a short canned "I am a language model, this is beyond me" reply (which the
web app sends with HTTP 200) into a 502 so the request goes on to the next lane instead of returning it as an answer.

Nothing secret is logged. Switch both off with AGY_STUDIO_WATCH=0.
"""
from __future__ import annotations

import asyncio
import itertools
import json
import logging
import os
import re
import time
import uuid

from fastapi.responses import JSONResponse, StreamingResponse

from studio_provider import STUDIO

log = logging.getLogger("acp-ant.studio-watch")


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name) or default)
    except ValueError:
        return default


ENABLED = (os.environ.get("AGY_STUDIO_WATCH") or "1").strip().lower() not in ("0", "false", "no", "off")
FIRST_WAIT = _env_float("AGY_STUDIO_FIRST_WAIT", 30)          # seconds without any output -> start the next account
TRIES = max(1, int(_env_float("AGY_STUDIO_TRIES", 3)))          # accounts per request in this lane
SLOW_COOLDOWN = _env_float("AGY_STUDIO_SLOW_COOLDOWN", 600)     # a silent account rests 10 minutes
BUSY_COOLDOWN = _env_float("AGY_STUDIO_BUSY_COOLDOWN", 300)     # 429 / 5xx account rests 5 minutes
LATE_COOLDOWN = 60                                              # silent at first but answered after all
MAX_COOLDOWN = _env_float("AGY_STUDIO_MAX_COOLDOWN", 1800)     # failing again and again: rest doubles up to 30 min
RETRY_STATUS = {429, 500, 502, 503, 504, 520, 522, 524, 529}
_ACT_KEYS = frozenset(("content", "text", "thinking", "reasoning", "reasoning_content", "partial_json",
                       "arguments", "refusal", "delta"))

_COOL: dict[str, tuple[float, str]] = {}
_INFLIGHT: dict[str, int] = {}
_STRIKES: dict[str, int] = {}     # email -> failures in a row (reset by a success)
_LAST: dict[str, int] = {}        # email -> sequence number of the last request this gateway started on it
_SEQ = itertools.count(1)
on_event = None   # set by acp_ant: on_event(level, account, text) -> panel "recent events"


def _note(level: str, email: str, text: str) -> None:
    log.warning("%s: %s", email or "-", text)
    if on_event:
        try:
            on_event(level, email, text)
        except Exception:  # noqa: BLE001
            pass


def cooling(email: str) -> bool:
    c = _COOL.get((email or "").lower())
    return bool(c and c[0] > time.time())


def cool(email: str, seconds: float, why: str) -> None:
    _COOL[(email or "").lower()] = (time.time() + seconds, why)


def _penalize(email: str, base: float, why: str) -> float:
    """Rest after a failure; failing again and again doubles the rest (cap MAX_COOLDOWN). A success resets it."""
    e = (email or "").lower()
    n = _STRIKES.get(e, 0) + 1
    _STRIKES[e] = n
    secs = min(MAX_COOLDOWN, base * (2 ** (n - 1)))
    cool(e, secs, why)
    return secs


def _mins(secs: float) -> int:
    return max(1, int(round(secs / 60)))


def cooldowns() -> dict:
    """{email: {"until": epoch, "why": text}} for accounts still resting (panel / diagnostics)."""
    now = time.time()
    return {e: {"until": u, "why": w} for e, (u, w) in _COOL.items() if u > now}


def _active(obj, depth: int = 0) -> bool:
    """Does this SSE event carry real output (not just role / ids / empty blocks)?"""
    if depth > 6:
        return False
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in _ACT_KEYS and isinstance(v, str) and v.strip():
                return True
            if isinstance(v, (dict, list)) and _active(v, depth + 1):
                return True
    elif isinstance(obj, list):
        return any(_active(x, depth + 1) for x in obj[:20])
    return False


class _SSE:
    """Incremental SSE parser: feed raw chunks, get the JSON payloads of complete events ('[DONE]' -> None)."""
    def __init__(self):
        self.buf = ""

    def feed(self, chunk) -> list:
        self.buf += (chunk.decode("utf-8", "replace") if isinstance(chunk, (bytes, bytearray)) else str(chunk)).replace("\r\n", "\n")
        out = []
        while "\n\n" in self.buf:
            block, self.buf = self.buf.split("\n\n", 1)
            data = "\n".join(line[5:].lstrip() for line in block.split("\n") if line.startswith("data:"))
            if not data:
                continue
            if data == "[DONE]":
                out.append(None)
                continue
            try:
                out.append(json.loads(data))
            except ValueError:
                pass
        return out


def _candidates(rows: list, base: str, ultra_only: bool) -> list[str]:
    c = [r for r in rows if r.get("ready") and not r.get("disabled") and r.get("email")]
    if ultra_only:
        c = [r for r in c if str((r.get("quota") or {}).get("plan") or "").lower() == "ultra"]
    c = [r for r in c if not r.get("models") or base in (r.get("models") or [])]
    c = [r for r in c if not any(lim.get("model") in (base, "*") for lim in ((r.get("quota") or {}).get("limits") or []))]
    emails = [str(r["email"]).lower() for r in c if not cooling(str(r["email"]))]
    # strict rotation over every usable account: the one started longest ago goes first (never used = first, in
    # panel order); launch() stamps _LAST the moment it picks, so 10 requests -> 10 different accounts
    order = {e: i for i, e in enumerate(emails)}
    return sorted(emails, key=lambda e: (_LAST.get(e, 0), order[e]))


def _assemble(events: list, model: str) -> dict:
    """OpenAI chat.completion from the chat.completion.chunk events of one stream."""
    content, reasoning, finish, usage = [], [], None, None
    cid, created = "", 0
    for e in events:
        if not isinstance(e, dict):
            continue
        cid = cid or str(e.get("id") or "")
        created = created or int(e.get("created") or 0)
        model = str(e.get("model") or model)
        if e.get("usage"):
            usage = e["usage"]
        for ch in e.get("choices") or []:
            d = ch.get("delta") or ch.get("message") or {}
            if isinstance(d.get("content"), str):
                content.append(d["content"])
            r = d.get("reasoning_content") or d.get("reasoning")
            if isinstance(r, str):
                reasoning.append(r)
            if ch.get("finish_reason"):
                finish = ch["finish_reason"]
    msg = {"role": "assistant", "content": "".join(content)}
    if reasoning:
        msg["reasoning_content"] = "".join(reasoning)
    out = {"id": cid or "chatcmpl-" + uuid.uuid4().hex[:24], "object": "chat.completion", "created": created or int(time.time()),
           "model": model, "choices": [{"index": 0, "message": msg, "finish_reason": finish or "stop"}]}
    if usage:
        out["usage"] = usage
    return out


def _busy(email: str, delta: int) -> None:
    _INFLIGHT[email] = max(0, _INFLIGHT.get(email, 0) + delta)


def _close_late(task) -> None:
    """A forward() that answered after we gave up on it: close its upstream stream."""
    if task.cancelled() or task.exception() is not None:
        return
    resp = task.result()
    if isinstance(resp, StreamingResponse) and hasattr(resp, "aclose"):
        asyncio.ensure_future(resp.aclose())


def _unavailable(message: str, status: int = 503) -> JSONResponse:
    return JSONResponse({"error": {"message": message, "type": "aistudio_unavailable", "provider": "aistudio"}},
                        status_code=status)


def _pass_headers(resp, email: str) -> dict:
    hdrs = {k: v for k, v in resp.headers.items()
            if k.lower() not in ("content-length", "content-type", "x-acp-upstream-account")}
    if email:
        hdrs["X-ACP-Upstream-Account"] = email
    return hdrs


async def _attempt(email: str, path: str, up_body: dict, incoming, timeout, watch: bool) -> dict:
    """One account. {"ok": True, "resp", ...first-output state} | {"ok": True, "final": True, "resp"} (pass on as is)
    | {"ok": False, "kind": busy / invalid / empty / error, "resp"}."""
    ftask = asyncio.ensure_future(STUDIO.forward(path, up_body, incoming, email, timeout=timeout))
    try:
        resp = await asyncio.shield(ftask)        # never cancel forward(): it may be repairing the account page
    except asyncio.CancelledError:
        ftask.add_done_callback(_close_late)
        raise
    except Exception as exc:  # noqa: BLE001
        log.warning("AI Studio watched forward failed: %s", type(exc).__name__)
        return {"ok": False, "kind": "busy", "status": 502, "resp": None}
    status = getattr(resp, "status_code", 502) if resp is not None else 502
    if resp is None or not isinstance(resp, StreamingResponse) or status >= 400:
        if isinstance(resp, StreamingResponse):
            await resp.aclose()
        if resp is None or status in RETRY_STATUS:
            return {"ok": False, "kind": "busy", "status": status, "resp": resp}
        if status == 400 and b"invalid_account" in bytes(getattr(resp, "body", b"") or b""):
            return {"ok": False, "kind": "invalid", "status": status, "resp": resp}
        return {"ok": True, "final": True, "resp": resp}   # non-stream success or a request error: pass it on
    if not watch:
        return {"ok": True, "final": True, "resp": resp}
    parser, prefix, events = _SSE(), [], []
    it = resp.body_iterator.__aiter__()
    try:
        while True:
            try:
                chunk = await it.__anext__()
            except StopAsyncIteration:
                await resp.aclose()
                return {"ok": False, "kind": "empty", "status": 502, "resp": None}
            prefix.append(chunk)
            evs = parser.feed(chunk)
            events.extend(e for e in evs if isinstance(e, dict))
            if any(isinstance(e, dict) and e.get("error") for e in evs):
                await resp.aclose()
                return {"ok": False, "kind": "error", "status": 502, "resp": None}
            if any(isinstance(e, dict) and _active(e) for e in evs):
                return {"ok": True, "resp": resp, "it": it, "prefix": prefix, "parser": parser, "events": events}
    except asyncio.CancelledError:
        await resp.aclose()
        raise
    except Exception:  # noqa: BLE001
        await resp.aclose()
        return {"ok": False, "kind": "error", "status": 502, "resp": None}


_FAIL_TEXT = {"busy": "这次不可用（HTTP %s）", "empty": "没有回内容", "error": "中途报错"}


async def forward(path: str, body: dict, incoming, base: str, timeout=None, ultra_only: bool = False):
    """Serve `body` (already an aistudio/... body) on AI Studio with account watching.
    Returns a successful response, or an error response (status >= 400) when no account produced output."""
    rows, err = await STUDIO.accounts()
    if err:
        return _unavailable(err)
    want_stream = bool(body.get("stream"))
    convert = (not want_stream and path == "/v1/chat/completions" and not body.get("tools") and not body.get("functions")
               and int(body.get("n") or 1) == 1)
    up_body = body
    if convert:
        up_body = dict(body, stream=True, stream_options={**(body.get("stream_options") or {}), "include_usage": True})
    watch = want_stream or convert
    tried: list[str] = []
    running: dict = {}            # task -> email
    t0 = time.time()
    t_launch = [t0]
    last = None

    def launch() -> bool:
        if len(tried) >= TRIES:
            return False
        cands = [e for e in _candidates(rows, base, ultra_only) if e not in tried]   # fresh: sees other requests' cooldowns
        if not cands:
            return False
        e = cands[0]
        _LAST[e] = next(_SEQ)                                    # its turn is used up: back of the queue
        tried.append(e)
        _busy(e, +1)
        running[asyncio.ensure_future(_attempt(e, path, up_body, incoming, timeout, watch))] = e
        t_launch[0] = time.time()
        return True

    if not launch():
        return _unavailable("AI Studio: every account that offers this model is resting")
    winner = None
    try:
        while running and winner is None:
            wait = max(0.0, t_launch[0] + FIRST_WAIT - time.time()) if watch else None
            done, _ = await asyncio.wait(set(running), timeout=wait, return_when=asyncio.FIRST_COMPLETED)
            failed = False
            for t in done:
                e = running.pop(t)
                try:
                    r = t.result()
                except Exception:  # noqa: BLE001
                    r = {"ok": False, "kind": "error", "status": 502, "resp": None}
                if r["ok"] and winner is None:
                    winner = (e, r)
                    continue
                _busy(e, -1)
                if r["ok"]:                                   # a second answer in the same instant: not needed
                    if isinstance(r["resp"], StreamingResponse):
                        await r["resp"].aclose()
                    continue
                failed = True
                if r["kind"] == "invalid":
                    cool(e, 60, "invalid_account")
                else:
                    secs = _penalize(e, BUSY_COOLDOWN, r["kind"])
                    _note("warn", e, "AI Studio 这个号%s，休息 %d 分钟，换下一个号"
                          % (_FAIL_TEXT.get(r["kind"], "不可用") % r.get("status", "-") if r["kind"] == "busy"
                             else _FAIL_TEXT.get(r["kind"], "不可用"), _mins(secs)))
                last = r["resp"] if r["resp"] is not None else _unavailable("AI Studio account failed", 502)
            if winner is not None:
                break
            if not done:                                      # no output FIRST_WAIT seconds after the last start
                live = [e for e in tried if e in running.values()]
                newest = live[-1]
                flagged = (_COOL.get(newest) or (0, ""))[1] != "silent"
                secs = _penalize(newest, SLOW_COOLDOWN, "silent") if flagged else SLOW_COOLDOWN
                if launch():
                    if flagged:
                        _note("warn", newest, "AI Studio 这个号 %d 秒没有任何回应，休息 %d 分钟；同时另开一个号，谁先出字用谁"
                              % (FIRST_WAIT, _mins(secs)))
                else:
                    _note("warn", newest, "AI Studio 这个号 %d 秒没有任何回应，休息 %d 分钟；本路已试 %d 个号都没出字，交给下一路"
                          % (FIRST_WAIT, _mins(secs), len(tried)))
                    last = _unavailable("AI Studio accounts silent")
                    break
            elif failed:
                launch()                                      # replace the failed account right away
    finally:
        if running:
            for t in running:
                t.cancel()
            await asyncio.gather(*running, return_exceptions=True)
            for e in running.values():
                _busy(e, -1)
            running.clear()
    if winner is None:
        return last if last is not None else _unavailable("AI Studio: no account answered")

    email, r = winner
    _STRIKES.pop(email, None)                                 # it answered: failure streak over
    c = _COOL.get(email)
    if c and c[1] == "silent":                               # slow, not stuck: short rest only
        cool(email, LATE_COOLDOWN, "slow")
    if len(tried) > 1:
        _note("info", email, "AI Studio 换号成功：第 %d 个号里由这个号出字（%.0f 秒）" % (len(tried), time.time() - t0))
    resp = r["resp"]
    if r.get("final"):
        _busy(email, -1)
        return resp
    it, prefix, parser, events = r["it"], r["prefix"], r["parser"], r["events"]
    if convert:                                               # read the rest and answer as one JSON
        try:
            async for chunk in it:
                evs = parser.feed(chunk)
                if any(isinstance(e, dict) and e.get("error") for e in evs):
                    raise RuntimeError("stream error")
                events.extend(e for e in evs if isinstance(e, dict))
        except Exception:  # noqa: BLE001
            secs = _penalize(email, BUSY_COOLDOWN, "broken")
            _note("warn", email, "AI Studio 这个号写到一半断了，休息 %d 分钟，交给下一路" % _mins(secs))
            return _unavailable("AI Studio stream broke", 502)
        finally:
            await resp.aclose()
            _busy(email, -1)
        return JSONResponse(_assemble(events, str(body.get("model") or "")),
                            headers={"X-ACP-Provider": "aistudio", "X-ACP-Upstream-Account": email})

    closed_flag = False

    async def close_once():
        nonlocal closed_flag
        if closed_flag:
            return
        closed_flag = True
        try:
            await resp.aclose()
        finally:
            _busy(email, -1)

    async def relay(first=tuple(prefix), rest=it):
        try:
            for ch in first:
                yield ch
            async for ch in rest:
                yield ch
        finally:
            await close_once()

    class _WatchedStream(StreamingResponse):
        async def aclose(self):
            await close_once()

        async def __call__(self, scope, receive, send):
            try:
                await super().__call__(scope, receive, send)
            finally:
                await close_once()

    return _WatchedStream(relay(), status_code=resp.status_code, media_type=resp.media_type,
                          headers=_pass_headers(resp, email))


# ---------------------------------------------------------------------------------------------- lane 2 guard
CANNED_MAX = 80
_CANNED = re.compile(
    r"(?:我|身为|作为)[^，。,.]{0,6}语言模型|只会生成文本|程序逻辑|超出了我的(?:设计|能力)|程序代码的局限|无法提供这方面的帮助"
    r"|没办法提供这方面的帮助|没法办到|帮不了你|没法帮到你|帮不到你|(?:我|身为|作为)[^，。,.]{0,6}文本\s*AI"
    r"|\bI'?m (?:just |only )?a (?:large )?language model\b|\bas a language model\b|\bI'?m a text[- ]based\b"
    r"|\bI'?m designed solely to process\b|outside (?:of )?my (?:capabilities|design)|\bI can'?t help with that\b", re.I)


def is_canned(text: str) -> bool:
    t = (text or "").strip()
    return 0 < len(t) <= CANNED_MAX and bool(_CANNED.search(t))


def _reply_text(obj) -> str:
    """Answer text of one non-streamed reply (OpenAI chat / Anthropic messages / OpenAI responses)."""
    if not isinstance(obj, dict):
        return ""
    out = []
    for ch in obj.get("choices") or []:
        m = (ch or {}).get("message") or {}
        if isinstance(m.get("content"), str):
            out.append(m["content"])
    if isinstance(obj.get("content"), list):
        out += [str(b.get("text") or "") for b in obj["content"] if isinstance(b, dict) and b.get("type") == "text"]
    if isinstance(obj.get("output_text"), str):
        out.append(obj["output_text"])
    for item in obj.get("output") or []:
        if isinstance(item, dict):
            out += [str(c.get("text") or "") for c in item.get("content") or []
                    if isinstance(c, dict) and c.get("type") in ("output_text", "text")]
    return "".join(out)


def _delta_text(e: dict) -> str:
    out = []
    for ch in e.get("choices") or []:
        d = (ch or {}).get("delta") or {}
        if isinstance(d.get("content"), str):
            out.append(d["content"])
    d = e.get("delta")
    if isinstance(d, dict) and d.get("type") == "text_delta":
        out.append(str(d.get("text") or ""))
    if isinstance(d, str) and str(e.get("type") or "").endswith("output_text.delta"):
        out.append(d)
    return "".join(out)


def _tooly(e: dict) -> bool:
    if any(((ch or {}).get("delta") or {}).get("tool_calls") for ch in e.get("choices") or []):
        return True
    d = e.get("delta")
    return (isinstance(d, dict) and d.get("type") == "input_json_delta") or "function_call" in str(e.get("type") or "")


def _has_reasoning(e: dict) -> bool:
    for ch in e.get("choices") or []:
        d = (ch or {}).get("delta") or {}
        if d.get("reasoning_content") or d.get("reasoning"):
            return True
    d = e.get("delta")
    if isinstance(d, dict) and d.get("type") in ("thinking_delta", "reasoning_delta"):
        return True
    return "reasoning" in str(e.get("type") or "")


async def screen_canned(resp, lane: str = "Gemini 网页端"):
    """Lane-2 reply -> the same reply, or a 502 when it is only a short canned refusal (sent with HTTP 200).
    Streams are held back until more than CANNED_MAX characters of answer text (or a tool call) arrived."""
    if resp is None or getattr(resp, "status_code", 500) >= 400:
        return resp

    def refused(text: str):
        _note("warn", "", "%s回了一句套话拒答（%s），不当回答，交给下一路" % (lane, text.strip()[:40]))
        return JSONResponse({"error": {"message": "canned refusal instead of an answer", "type": "upstream_canned_reply",
                                       "provider": "geminiweb"}}, status_code=502)

    if not isinstance(resp, StreamingResponse):
        try:
            obj = json.loads(bytes(getattr(resp, "body", b"") or b"").decode("utf-8", "replace"))
        except ValueError:
            return resp
        text = _reply_text(obj)
        return refused(text) if is_canned(text) else resp
    parser, prefix, parts, size = _SSE(), [], [], 0
    it = resp.body_iterator.__aiter__()
    ended = False
    try:
        while True:
            try:
                chunk = await it.__anext__()
            except StopAsyncIteration:
                ended = True
                break
            prefix.append(chunk)
            size += len(chunk)
            stop = False
            for e in parser.feed(chunk):
                if e is None:
                    ended = stop = True
                elif isinstance(e, dict):
                    parts.append(_delta_text(e))
                    stop = stop or _tooly(e) or _has_reasoning(e)
            if stop or len("".join(parts).strip()) > CANNED_MAX or size > 262144:
                break
    except asyncio.CancelledError:
        await resp.aclose()
        raise
    except Exception:  # noqa: BLE001
        await resp.aclose()
        return JSONResponse({"error": {"message": "web lane stream broke", "type": "upstream_error", "provider": "geminiweb"}},
                            status_code=502)
    if ended and is_canned("".join(parts)):
        await resp.aclose()
        return refused("".join(parts))

    async def relay(first=tuple(prefix), rest=it, owner=resp, finished=ended):
        try:
            for ch in first:
                yield ch
            if not finished:
                async for ch in rest:
                    yield ch
        finally:
            await owner.aclose()

    hdrs = {k: v for k, v in resp.headers.items() if k.lower() not in ("content-length", "content-type")}
    return StreamingResponse(relay(), status_code=resp.status_code, media_type=resp.media_type, headers=hdrs)
