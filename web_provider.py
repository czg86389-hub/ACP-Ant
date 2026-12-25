# -*- coding: utf-8 -*-
"""Gemini Web (gemini.google.com) as ACP-Ant's third source, through ACP-Ant's local acp-geminiweb instance
(xwteam/gemini2api v1.6.57, listening on 127.0.0.1:2052, per-account isolated proxy, non-DBSC server sessions).

Each account's Gemini Web switch is completely independent of its Antigravity and AI Studio switches.
Server-owned configuration (ACPANT_WEB_CONFIG, JSON, mode 600):
  {"base_url": "http://127.0.0.1:2052", "api_key": "<API_KEY>", "admin_key": "<ADMIN_API_KEY>"}
Nothing secret (keys, cookies, proxy credentials) is ever returned to callers or logged.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import subprocess
import time
from pathlib import Path
from urllib.parse import urlsplit

import anyio
from fastapi.responses import JSONResponse, Response

from studio_provider import StudioStreamingResponse
import model_policy

log = logging.getLogger("acp-ant.geminiweb")
PREFIX = "geminiweb/"
PATHS = ("/v1/chat/completions", "/v1/responses", "/v1/messages", "/v1/messages/count_tokens")
NOT_CONFIGURED = "Gemini 网页端通道未配置（检查 ACPANT_WEB_CONFIG）"
DEFAULT_TIMEOUT = int(os.environ.get("AGY_REQUEST_TIMEOUT") or 290)
_LEVEL_RE = re.compile(r"^(.+?)-(xhigh|high|medium|low)$", re.I)
_GEMINI4_RE = re.compile(r"^gemini[\s_-]*(?:4(?:\.0)?[\s_-]*)?(hydrogen|neon|carbon|argon)(?:[\s_-]+(xhigh|high|medium|low))?$", re.I)
_HELIUM_RE = re.compile(r"^gemini[\s_-]*(?:4(?:\.0)?[\s_-]*)?helium(?:[\s_-]+(xhigh|high|medium|low))?$", re.I)
_FAMILY_OF = {
    "gemini-helium": "flash",
    "gemini-4-hydrogen": "flash",
    "gemini-4-neon": "pro",
    "gemini-4-carbon": "carbon",
    "gemini-4-argon": "carbon",
}


def is_web_model(model) -> bool:
    return isinstance(model, str) and model.lower().startswith(PREFIX)


def _clamp_web_level(lv: str | None, allow_xhigh: bool = False) -> str | None:
    if not lv:
        return None
    lv = lv.lower()
    if lv == "xhigh":
        return "xhigh" if allow_xhigh else "high"
    return lv if lv in ("low", "medium", "high") else None


def normalize_web_model(model) -> tuple[str, str | None]:
    """Map 'geminiweb/gemini-4-hydrogen-medium', 'geminiweb/Gemini 4 Neon (High)', 'geminiweb/gemini-4-carbon-xhigh',
    'geminiweb/gemini-auto' -> ('gemini-4-<tier>' | 'gemini-auto', 'low'|'medium'|'high'|None)."""
    s = (model or "").strip()
    if s.lower().startswith(PREFIX):
        s = s[len(PREFIX):].strip()
    if s.lower().startswith("models/"):
        s = s[7:].strip()
    s = re.sub(r"\s*[（(]\s*(xhigh|high|medium|low)\s*[)）]\s*$", r"-\1", s, flags=re.I)
    mh = _HELIUM_RE.match(s)
    if mh:
        return "gemini-helium", _clamp_web_level(mh.group(1))
    mg = _GEMINI4_RE.match(s)
    if mg:
        tier = "carbon" if mg.group(1).lower() == "argon" else mg.group(1).lower()
        return "gemini-4-" + tier, _clamp_web_level(mg.group(2), allow_xhigh=(tier in ("neon", "carbon")))
    ml = _LEVEL_RE.match(s)
    if ml and ml.group(1).lower().startswith("gemini-"):
        base = ml.group(1).lower()
        if base == "gemini-4-argon":
            base = "gemini-4-carbon"
        return base, _clamp_web_level(ml.group(2), allow_xhigh=(base in ("gemini-4-neon", "gemini-4-carbon")))
    if s.lower() == "gemini-4-argon":
        return "gemini-4-carbon", None
    return s, None


class WebProvider:
    def __init__(self, config=None):
        self.error = ""
        if config is None:
            config = {}
            path = os.environ.get("ACPANT_WEB_CONFIG")
            if path:
                try:
                    config = json.loads(Path(path).read_text(encoding="utf-8"))
                    if not isinstance(config, dict):
                        raise ValueError("expected object")
                except (OSError, ValueError):
                    config, self.error = {}, "Gemini Web server configuration could not be read"
        self.base = str(config.get("base_url") or "").rstrip("/")
        if self.base.endswith("/v1"):
            self.base = self.base[:-3]
        self.key = str(config.get("api_key") or "")
        self.admin_key = str(config.get("admin_key") or self.key)
        if self.base:
            try:
                url = urlsplit(self.base)
                valid = (url.scheme in ("http", "https") and url.hostname and not url.username and not url.password
                         and not url.query and not url.fragment and not url.path)
                _ = url.port
            except ValueError:
                valid = False
            if not valid:
                self.error = "Gemini Web base URL must be a server-owned HTTP(S) origin"
        if any(c in self.key + self.admin_key for c in "\r\n"):
            self.error = "Gemini Web credentials contain invalid characters"
        self._models, self._models_at = [], 0.0
        self._accounts, self._accounts_at, self._accounts_error = [], 0.0, ""
        self._open_breakers: set[str] = set()
        self._inflight_total = 0
        self._inflight_by_email: dict[str, int] = {}
        self._lock = asyncio.Lock()
        self.on_event = None
        self.on_usage = None  # optional (email, ok, tok_in, tok_out) -> None

    def _enter_inflight(self, email: str = ""):
        acct = (email or "").strip().lower()
        self._inflight_total += 1
        if acct:
            self._inflight_by_email[acct] = self._inflight_by_email.get(acct, 0) + 1
        released = False

        def release():
            nonlocal released
            if released:
                return
            released = True
            self._inflight_total = max(0, self._inflight_total - 1)
            if acct:
                nxt = max(0, self._inflight_by_email.get(acct, 0) - 1)
                if nxt:
                    self._inflight_by_email[acct] = nxt
                else:
                    self._inflight_by_email.pop(acct, None)
            self._accounts_at = 0.0

        return release

    def inflight_total(self) -> int:
        return self._inflight_total

    def inflight_of(self, email: str) -> int:
        return self._inflight_by_email.get((email or "").strip().lower(), 0)

    def _record_usage(self, email: str, ok: bool, tok_in: int = 0, tok_out: int = 0) -> None:
        if self.on_usage is not None:
            try:
                self.on_usage((email or "").strip().lower(), ok, int(tok_in or 0), int(tok_out or 0))
            except Exception:
                pass

    @property
    def configured(self) -> bool:
        return bool(self.base and self.key and self.admin_key and not self.error)

    def _client(self, timeout=None):
        import httpx
        if timeout is None:
            timeout = DEFAULT_TIMEOUT
        return httpx.AsyncClient(base_url=self.base, timeout=httpx.Timeout(timeout, connect=10),
                                 follow_redirects=False, trust_env=False)

    def _headers(self, incoming=None, account_id: str = "") -> dict:
        headers = {"Authorization": "Bearer " + self.key, "Content-Type": "application/json"}
        for name in ("anthropic-version", "anthropic-beta", "openai-beta"):
            if incoming and incoming.get(name):
                headers[name] = incoming[name]
        if account_id:
            headers["X-Gemini-Account"] = account_id
        return headers

    @staticmethod
    def _error(status: int, message: str, code: str = "geminiweb_unavailable", upstream_status=None):
        error = {"message": message, "type": code, "provider": "geminiweb"}
        if upstream_status is not None:
            error["upstream_status"] = upstream_status
        return JSONResponse({"error": error}, status_code=status, headers={"X-ACP-Provider": "geminiweb"})

    @staticmethod
    def match(rows: list[dict], email: str) -> tuple[str, str]:
        email = (email or "").strip().lower()
        if not email:
            return "", "empty"
        same = [r for r in rows if str(r.get("email") or "").lower() == email or str(r.get("account_id") or "").lower() == email]
        if not same:
            return "", "missing"
        if len(same) > 1:
            return "", "ambiguous"
        r = same[0]
        if r.get("disabled"):
            return "", "disabled"
        if not r.get("ready"):
            return "", "not_ready"
        return str(r["account_id"]), ""

    async def set_enabled(self, email: str, enabled: bool) -> dict:
        if not self.configured:
            raise RuntimeError(self.error or NOT_CONFIGURED)
        rows, err = await self.accounts(force=True)
        if err:
            raise RuntimeError(err)
        low = (email or "").strip().lower()
        target = next((r for r in rows if str(r.get("email") or "").lower() == low or str(r.get("account_id") or "").lower() == low), None)
        if not target:
            raise KeyError(email)
        client = self._client(15)
        try:
            r = await client.post(
                f"/admin/accounts/{target['account_id']}/enabled",
                json={"enabled": bool(enabled)},
                headers={"Authorization": "Bearer " + self.admin_key},
            )
            r.raise_for_status()
            data = r.json()
        finally:
            await client.aclose()
        self._accounts_at = 0.0
        return data

    async def delete(self, email: str) -> None:
        if not self.configured:
            raise RuntimeError(self.error or NOT_CONFIGURED)
        rows, err = await self.accounts(force=True)
        if err:
            raise RuntimeError(err)
        low = (email or "").strip().lower()
        target = next((r for r in rows if str(r.get("email") or "").lower() == low or str(r.get("account_id") or "").lower() == low), None)
        if not target:
            raise KeyError(email)
        client = self._client(15)
        try:
            r = await client.delete(
                f"/admin/accounts/{target['account_id']}",
                headers={"Authorization": "Bearer " + self.admin_key},
            )
            r.raise_for_status()
        finally:
            await client.aclose()
        self._accounts_at = 0.0
        self._models_at = 0.0

    async def bind_cookies(self, cookies, email: str = "", proxy: str = "", kind: str = "", cid: str = "") -> dict:
        """Bind or update a Gemini Web session from pasted Cookie JSON or name=value header string."""
        if not self.configured:
            raise RuntimeError(self.error or NOT_CONFIGURED)
        rows, _ = await self.accounts(force=True)
        low = (email or "").strip().lower()
        existing = next((r for r in rows if low and str(r.get("email") or "").lower() == low), None)
        body: dict = {}
        if isinstance(cookies, list):
            body["cookies"] = cookies
        elif isinstance(cookies, str):
            body["cookie_header"] = cookies
        else:
            raise ValueError("Cookie 格式不正确，请粘贴导出的 JSON 数组或 name=value 字符串")
        client = self._client(60)
        try:
            if existing:
                r = await client.put(
                    f"/admin/accounts/{existing['account_id']}/cookies",
                    json=body,
                    headers={"Authorization": "Bearer " + self.admin_key},
                )
            else:
                body["label"] = low or ("web-" + str(int(time.time())))
                if kind:
                    body["kind"] = kind
                if cid:
                    body["cid"] = cid
                if proxy:
                    body["proxy"] = re.sub(r"^socks5://", "socks5h://", proxy.strip(), flags=re.I)
                r = await client.post(
                    "/admin/accounts",
                    json=body,
                    headers={"Authorization": "Bearer " + self.admin_key},
                )
            data = r.json() if r.content else {}
            if r.status_code >= 400:
                msg = ((data.get("error") or {}).get("message") if isinstance(data, dict) else "") or f"HTTP {r.status_code}"
                raise ValueError(msg)
        finally:
            await client.aclose()
        self._accounts_at = 0.0
        self._models_at = 0.0
        new_rows, _ = await self.accounts(force=True)
        matched = next((x for x in new_rows if low and str(x.get("email") or "").lower() == low), None)
        return {
            "ok": True,
            "email": low or (matched["email"] if matched else body.get("label", "")),
            "ready": bool(matched and matched.get("ready")),
            "state": matched.get("state") if matched else "active",
        }

    async def sync_from_studio(self, email: str = "") -> dict:
        raise RuntimeError("一键派生已永久禁用，请通过粘贴独立 Cookie 接入")

    async def can_serve(self, base: str, email: str = "") -> bool:
        if not base or not self.configured:
            return False
        if base == "gemini-4-argon":
            base = "gemini-4-carbon"
        rows, err = await self.accounts()
        if err:
            return False
        fam = _FAMILY_OF.get(base, "")
        if fam and fam in self._open_breakers:
            return False
        email = (email or "").strip().lower()
        cands = [r for r in rows if r.get("ready") and not r.get("disabled")
                 and (not email or str(r.get("email") or "").lower() == email)]
        if base != "gemini-auto":
            cands = [r for r in cands if base in (r.get("models") or [])]
        return bool(cands)

    async def forward(self, path: str, body: dict, incoming=None, email: str = "", timeout: int | None = None):
        if not is_web_model(body.get("model")):
            return None
        native, level = normalize_web_model(body["model"])
        if not native:
            return self._error(400, "Gemini Web model name is empty", "invalid_request_error")
        if path not in PATHS:
            return self._error(400, "Unsupported Gemini Web API path", "invalid_request_error")
        if not self.configured:
            return self._error(503, self.error or NOT_CONFIGURED)

        account_id = ""
        if email:
            try:
                rows, problem = await self.accounts()
            except ImportError:
                return self._error(503, "Gemini Web integration requires httpx")
            if problem:
                return self._error(503, "Gemini Web account list is unavailable")
            account_id, why = self.match(rows, email)
            if why == "disabled":
                return self._error(400, "The requested account's Gemini Web source is switched off in the panel", "invalid_account")
            if not account_id:
                return self._error(400, "The requested account has no healthy Gemini Web session", "invalid_account")
            row = next((r for r in rows if r["account_id"] == account_id), None)
            if row and native != "gemini-auto" and native not in (row.get("models") or []):
                return self._error(400, f"The requested account does not offer {native} on Gemini Web", "invalid_account")

        try:
            client = self._client(timeout)
        except ImportError:
            return self._error(503, "Gemini Web integration requires httpx")

        payload = dict(body, model=native)
        if native not in ("gemini-4-neon", "gemini-4-carbon"):
            if path == "/v1/chat/completions" and str(payload.get("reasoning_effort") or "").lower() == "xhigh":
                payload["reasoning_effort"] = "high"
            elif path == "/v1/responses" and str((payload.get("reasoning") or {}).get("effort") or "").lower() == "xhigh":
                payload["reasoning"] = {**(payload.get("reasoning") or {}), "effort": "high"}
        if level:
            if path == "/v1/chat/completions":
                if payload.get("reasoning_effort") in (None, ""):
                    payload["reasoning_effort"] = level
            elif path == "/v1/responses":
                cur_eff = (payload.get("reasoning") or {}).get("effort")
                payload["reasoning"] = {**(payload.get("reasoning") or {}), "effort": level if cur_eff in (None, "") else cur_eff}
            elif path == "/v1/messages":
                if payload.get("thinking"):
                    payload["model"] = f"{native}@think={level}"

        track_inflight = (path != "/v1/messages/count_tokens")
        release_inflight = self._enter_inflight(email) if track_inflight else (lambda: None)
        upstream, transferred = None, False
        try:
            upstream = await client.send(
                client.build_request("POST", path, json=payload, headers=self._headers(incoming, account_id)),
                stream=True,
            )
            status = upstream.status_code
            if status == 401:
                if track_inflight:
                    self._record_usage(email, False)
                return self._error(502, "Gemini Web upstream authentication failed", "upstream_auth_error", 401)
            if 300 <= status < 400:
                if track_inflight:
                    self._record_usage(email, False)
                return self._error(502, "Gemini Web upstream redirect was refused", "upstream_redirect", status)
            headers = {"X-ACP-Provider": "geminiweb"}
            if upstream.headers.get("retry-after"):
                headers["Retry-After"] = upstream.headers["retry-after"]
            used_email = email or (upstream.headers.get("x-acp-upstream-account") or "").strip().lower()
            if used_email:
                headers["X-ACP-Upstream-Account"] = used_email
            content_type = upstream.headers.get("content-type") or "application/json"
            if status >= 400 or not body.get("stream"):
                raw = await upstream.aread()
                if status >= 400:
                    self._accounts_at = 0.0
                    if track_inflight:
                        self._record_usage(email, False)
                    for secret_val in (self.key, self.admin_key):
                        if secret_val:
                            raw = raw.replace(secret_val.encode(), b"[REDACTED]")
                    log.warning("fail provider=geminiweb model=%s status=%s", native, status)
                else:
                    if track_inflight:
                        ti = to = 0
                        try:
                            uj = (json.loads(raw).get("usage") or {})
                            ti = int(uj.get("prompt_tokens") or uj.get("input_tokens") or 0)
                            to = int(uj.get("completion_tokens") or uj.get("output_tokens") or 0)
                        except Exception:
                            pass
                        self._record_usage(used_email or email, True, ti, to)
                    log.info("ok provider=geminiweb model=%s status=%s", native, status)
                return Response(raw, status_code=status, media_type=content_type, headers=headers)
            log.info("ok provider=geminiweb model=%s stream=1 status=%s", native, status)
            headers.update({"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
            sse_buf = [""]
            usage_acc = [0, 0, 0]  # [in, out, chars]

            def sniff_chunk(chunk):
                sse_buf[0] += (chunk.decode("utf-8", "replace") if isinstance(chunk, (bytes, bytearray)) else str(chunk)).replace("\r\n", "\n")
                while "\n\n" in sse_buf[0]:
                    blk, sse_buf[0] = sse_buf[0].split("\n\n", 1)
                    for ln in blk.split("\n"):
                        if ln.startswith("data:"):
                            dt = ln[5:].strip()
                            if dt and dt != "[DONE]":
                                try:
                                    ev = json.loads(dt)
                                    u = ev.get("usage") or (ev.get("response") or {}).get("usage") or {}
                                    if u:
                                        usage_acc[0] = int(u.get("prompt_tokens") or u.get("input_tokens") or usage_acc[0])
                                        usage_acc[1] = int(u.get("completion_tokens") or u.get("output_tokens") or usage_acc[1])
                                    for ch in ev.get("choices") or []:
                                        c = ((ch or {}).get("delta") or {}).get("content")
                                        if isinstance(c, str):
                                            usage_acc[2] += len(c)
                                except Exception:
                                    pass

            def on_stream_close():
                release_inflight()
                if track_inflight:
                    ti, to, chars = usage_acc
                    if to == 0 and chars > 0:
                        to = max(1, chars // 3)
                    self._record_usage(used_email or email, True, ti, to)

            response = StudioStreamingResponse(
                upstream, client, on_close=on_stream_close, on_chunk=sniff_chunk,
                status_code=status, media_type=content_type, headers=headers,
            )
            transferred = True
            return response
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if track_inflight:
                self._record_usage(email, False)
            log.warning("Gemini Web transport failed: %s", type(exc).__name__)
            return self._error(502, "Gemini Web upstream connection or response failed", "upstream_error")
        finally:
            if not transferred:
                release_inflight()
                with anyio.CancelScope(shield=True):
                    try:
                        if upstream is not None:
                            await upstream.aclose()
                    finally:
                        await client.aclose()

    async def models(self) -> list[dict]:
        if not self.configured:
            return []
        if time.monotonic() - self._models_at < 60 and self._models:
            return [dict(m) for m in self._models]
        try:
            client = self._client(10)
            try:
                r = await client.get("/v1/models", headers={"Authorization": "Bearer " + self.key})
                r.raise_for_status()
                items = r.json().get("data") or []
            finally:
                await client.aclose()
            self._models = [
                {
                    "id": PREFIX + str(m["id"]),
                    "object": "model",
                    "type": "model",
                    "created": 0,
                    "display_name": str(m["id"]) + " · Gemini Web",
                    "owned_by": "google",
                    "source": "geminiweb",
                    "provider": "geminiweb",
                }
                for m in items if isinstance(m, dict) and m.get("id")
            ]
            self._models_at = time.monotonic()
        except Exception as exc:
            log.warning("Gemini Web catalog unavailable: %s", type(exc).__name__)
        return [dict(m) for m in self._models]

    async def accounts(self, force: bool = False) -> tuple[list[dict], str]:
        """[(row)], error. Never exposes cookies, PSIDs, keys, or proxy credentials."""
        if not self.configured:
            return [], self.error or NOT_CONFIGURED
        async with self._lock:
            if not force and self._accounts_at and time.monotonic() - self._accounts_at < 10:
                return [dict(r) for r in self._accounts], self._accounts_error
            try:
                client = self._client(15)
                try:
                    r = await client.get("/admin/status", headers={"Authorization": "Bearer " + self.admin_key})
                    r.raise_for_status()
                    data = r.json()
                finally:
                    await client.aclose()
                breakers = data.get("model_breakers") or {}
                open_b = set()
                if isinstance(breakers, dict):
                    for fam, binfo in breakers.items():
                        if isinstance(binfo, dict) and binfo.get("state") == "open":
                            open_b.add(str(fam).lower())
                self._open_breakers = open_b
                rows = []
                for a in data.get("accounts") or []:
                    if not isinstance(a, dict) or not a.get("id"):
                        continue
                    label = str(a.get("label") or a["id"]).strip()
                    email = label.lower() if "@" in label else ""
                    st = str(a.get("status") or "unknown")
                    disabled = (st == "disabled")
                    models = sorted(a.get("models") or [])
                    ready = (not disabled) and st == "active" and bool(a.get("is_healthy")) and not bool(a.get("cooling_down"))
                    akind = str(a.get("kind") or "").lower()
                    pol = model_policy.get_policy()
                    cur_lbl = pol["short_label"]
                    is_free_task = (akind == "pro" and "gemini-4-neon" not in models)
                    skipped = pol["enabled"] and ("geminiweb" in pol["lanes"]) and (pol["base"] not in models)
                    if akind == "enterprise":
                        tier = f"Google 商业版网页端（当前输出：{cur_lbl}）"
                    elif is_free_task:
                        tier = f"Google 免费网页端 · 任务模式（无 {pol['base']} 权限，自动跳过）" if skipped else f"Google 免费网页端 · 任务模式（当前输出：{cur_lbl}）"
                    elif akind == "pro":
                        tier = f"Google Pro / Ultra 网页端（无 {pol['base']} 权限，自动跳过）" if skipped else f"Google Pro / Ultra 网页端（当前输出：{cur_lbl}）"
                    elif "gemini-4-carbon" in models:
                        tier = "Pro / Ultra（满血 4 系）"
                    elif "gemini-4-hydrogen" in models:
                        tier = "Standard（4 系）"
                    else:
                        tier = "Free（仅 Auto）"
                    rows.append({
                        "account_id": str(a["id"]),
                        "label": label,
                        "email": email,
                        "kind": akind or ("pro" if email.endswith("@gmail.com") else "enterprise"),
                        "state": st,
                        "ready": ready,
                        "disabled": disabled,
                        "models": models,
                        "tier": tier,
                        "error": str(a.get("last_error") or "")[:200],
                        "exit": str(a.get("exit") or ""),
                        "requests": int(a.get("request_count") or a.get("requests") or 0),
                        "errors": int(a.get("error_count") or a.get("errors") or 0),
                        "active_requests": int(a.get("active_requests") or 0),
                        "last_used": a.get("last_used"),
                        "last_success_at": a.get("last_success_at"),
                    })
                self._accounts = rows
                self._accounts_error = ""
            except Exception as exc:
                log.warning("Gemini Web account status unavailable: %s", type(exc).__name__)
                self._accounts, self._accounts_error = [], "Gemini 网页端服务暂时连不上"
            self._accounts_at = time.monotonic()
            return [dict(r) for r in self._accounts], self._accounts_error


WEB = WebProvider()
