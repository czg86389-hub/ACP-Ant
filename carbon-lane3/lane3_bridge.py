#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ACP-Ant Lane 3 Bridge (127.0.0.1:2052):
High-speed direct bridge from ACP-Ant's 3rd lane (web_provider.py) straight to each account's
carbon-kit / agx native OpenAI/Responses/Anthropic gateway (locked to Gemini 4 Neon High).

Bypasses `agy acp` Go CLI subprocesses completely:
- Eliminates 15-30s duplicate `flash-lite` 6-image title collisions
- Eliminates CLI coding-agent system-prompt reasoning bloat
- Streams `reasoning_content` + `content` SSE deltas in real time (zero 70s hedge duplicate account triggers!)
- Preserves multi-account round-robin, X-Gemini-Account pinning, automatic failover, and Lane 2/3 fallback.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import random
import secrets
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import httpx

LANE3_ROOT = Path(os.environ.get("LANE3_ROOT") or Path(__file__).resolve().parent).resolve()
AGY_MAIN_ROOT = Path(os.environ.get("AGY_MAIN_ROOT") or LANE3_ROOT.parent).resolve()
WEB_CFG_PATH = Path(os.environ.get("ACPANT_WEB_CONFIG") or (AGY_MAIN_ROOT / "geminiweb.json"))

if not WEB_CFG_PATH.is_file():
    raise SystemExit(f"Missing {WEB_CFG_PATH}")

_web_cfg = json.loads(WEB_CFG_PATH.read_text(encoding="utf-8"))
API_KEY = str(_web_cfg.get("api_key") or "").strip()
ADMIN_KEY = str(_web_cfg.get("admin_key") or API_KEY).strip()
if not API_KEY:
    raise SystemExit("geminiweb.json has empty api_key")

ACCOUNTS_DIR = LANE3_ROOT / "accounts"
CARBON_DATA_DIR = LANE3_ROOT / "carbon-data"
ACCOUNTS_DIR.mkdir(parents=True, exist_ok=True)
CARBON_DATA_DIR.mkdir(parents=True, exist_ok=True)

# Isolate environment BEFORE importing acp_ant or carbon_kit
os.environ["CARBON_KIT_HOME"] = str(CARBON_DATA_DIR)
os.environ["AGY_MAIN_ROOT"] = str(AGY_MAIN_ROOT)
os.environ["AGY_ROOT"] = str(LANE3_ROOT)
os.environ["AGY_ACCOUNTS"] = str(ACCOUNTS_DIR)
os.environ["AGY_BIN"] = str(AGY_MAIN_ROOT / "bin" / "agy")
os.environ["AGY_AGENT"] = os.environ.get("AGY_AGENT") or "acpant"
os.environ["AGY_VIDEO_MODE"] = "1"
os.environ["AGY_REQUIRE_PROXY"] = "0"
os.environ["AGY_GATEWAY_KEY"] = API_KEY
os.environ["AGY_DEFAULT_MODEL"] = "gemini-helium-high"
os.environ["AGY_TEST_MODEL"] = "gemini-helium-high"
os.environ["AGY_STUDIO_FIRST"] = "0"
os.environ["AGY_WEB_ENABLED"] = "0"
os.environ["AGY_PREWARM"] = "0"
os.environ["ACPANT_STUDIO_CONFIG"] = ""
os.environ["ACPANT_WEB_CONFIG"] = ""

# Prevent acp_ant from mounting the web control panel on port 2052
sys.modules["acp_panel"] = None  # type: ignore[assignment]
sys.path.insert(0, str(LANE3_ROOT))
sys.path.insert(0, str(AGY_MAIN_ROOT))

import carbon_kit as ck  # noqa: E402
import acp_ant as core  # noqa: E402
import model_policy  # noqa: E402
from fastapi import FastAPI, HTTPException, Request  # noqa: E402
from fastapi.responses import JSONResponse, Response, StreamingResponse  # noqa: E402

log = logging.getLogger("acp-ant.lane3")
FORCED_MODEL = "gemini-helium"
FORCED_MODEL_WITH_LEVEL = "gemini-helium-high"
FORCED_EFFORT = "high"
ADVERTISED_MODELS = ["gemini-helium", "gemini-4-neon", "gemini-4-hydrogen", "gemini-4-carbon"]

# Keep SSE stream alive during heavy Neon-High multi-image reasoning so downstream clients' 45s STALL_WAIT
# and 70s FIRST_BYTE_WAIT never fire a duplicate 2nd-account hedge request.
EARLY_STREAM_COMMIT_WAIT = 14.0
SSE_HEARTBEAT_INTERVAL = 16.0
FIRST_HEADER_FAILOVER_TIMEOUT = 150.0
FIRST_HEADER_LAST_TIMEOUT = 210.0
STREAM_READ_TIMEOUT = 240.0


def _profile_for_account(acc_name: str) -> ck.Profile:
    meta_file = ACCOUNTS_DIR / acc_name / "carbon.json"
    if meta_file.is_file():
        try:
            pname = str(json.loads(meta_file.read_text(encoding="utf-8")).get("profile") or acc_name)
            return ck.Profile(pname)
        except Exception:  # noqa: BLE001
            pass
    return ck.Profile(acc_name)


def _ensure_account_dir(acc_name: str) -> Path:
    home = ACCOUNTS_DIR / acc_name
    app_dir = home / ".gemini" / "antigravity-cli"
    app_dir.mkdir(parents=True, exist_ok=True)
    sp = app_dir / "settings.json"
    try:
        settings = json.loads(sp.read_text(encoding="utf-8")) if sp.is_file() else {}
    except Exception:  # noqa: BLE001
        settings = {}
    settings.update({"modelProvider": "gemini", "toolPermission": "request-review", "agentMode": ""})
    sp.write_text(json.dumps(settings, indent=2), encoding="utf-8")
    meta = home / "carbon.json"
    if not meta.is_file():
        meta.write_text(json.dumps({"profile": acc_name}, ensure_ascii=False, indent=2), encoding="utf-8")
    return home


async def _noop_read_quota(acc: core.Account, force: bool = False) -> Any:
    acc.quota = []
    acc.quota_at = time.time()
    return acc.quota


core.read_quota = _noop_read_quota


def _account_supported_models(prof: ck.Profile) -> list[str]:
    if not prof.exists:
        return list(ADVERTISED_MODELS)
    pcfg = prof.load()
    kind = str(pcfg.get("kind") or "pro").lower()
    if kind == "enterprise":
        return ["gemini-helium", "gemini-4-hydrogen", "gemini-4-neon", "gemini-4-carbon"]
    low_m = " ".join(str(x) for x in (pcfg.get("models") or [])).lower()
    out = ["gemini-helium", "gemini-4-hydrogen"]
    if not low_m or any(k in low_m for k in ("neon", "pro", "carbon", "ultra")):
        out.append("gemini-4-neon")
    if any(k in low_m for k in ("carbon", "ultra")):
        out.append("gemini-4-carbon")
    return out


def _prime_pool_models() -> None:
    core.POOL.scan()
    for acc in core.POOL.accounts.values():
        acc.models = _account_supported_models(_profile_for_account(acc.name))


def _sync_carbon_accounts() -> None:
    """Ensure account directories exist and start carbon-kit gateways ONLY for enabled accounts."""
    for pname in ck.all_profiles():
        home = _ensure_account_dir(pname)
        if (home / "disabled").exists():
            continue
        try:
            ck.ensure_gateway(ck.Profile(pname))
        except Exception as exc:  # noqa: BLE001
            log.warning("failed starting carbon-kit gateway for %s: %s", pname, exc)
    _prime_pool_models()


def _check_admin(request: Request) -> None:
    auth = request.headers.get("authorization", "")
    token = auth[7:] if auth[:7].lower() == "bearer " else (request.headers.get("x-api-key") or "")
    if not ADMIN_KEY or not secrets.compare_digest(token.encode(), ADMIN_KEY.encode()):
        raise HTTPException(401, "unauthorized")


def _resolve_lane3_target(path: str, body: dict[str, Any]) -> tuple[str, str, str]:
    """Return (target_base, target_full_model, web_effort) dynamically from model_policy.json or incoming body."""
    raw_m = str(body.get("model") or "").strip()
    pol = model_policy.get_policy()
    if pol["enabled"] and "flash-lite" not in raw_m.lower():
        return pol["base"], pol["web_full_model"], pol["web_effort"]
    base, lv = core.resolve_model(raw_m or FORCED_MODEL_WITH_LEVEL)
    eff = (lv or str(body.get("reasoning_effort") or "").strip().lower() or "high")
    if eff == "xhigh" and base not in ("gemini-4-neon", "gemini-4-carbon"):
        eff = "high"
    full = f"{base}-{eff}" if eff in ("low", "medium", "high", "xhigh") else base
    return base, full, eff


def _prepare_forced_payload(path: str, body: dict[str, Any], full_model: str, effort: str) -> dict[str, Any]:
    payload = dict(body, model=full_model)
    agx_eff = "max" if effort == "xhigh" else effort
    if path == "/v1/chat/completions":
        payload["reasoning_effort"] = agx_eff
        payload.pop("include_reasoning", None)
        payload.pop("enable_thinking", None)
        if isinstance(payload.get("thinking"), dict) and str(payload["thinking"].get("type") or "").lower() == "disabled":
            payload.pop("thinking", None)
        if payload.get("stream"):
            so = payload.get("stream_options") if isinstance(payload.get("stream_options"), dict) else {}
            payload["stream_options"] = {**so, "include_usage": True}
    elif path == "/v1/responses":
        ro = payload.get("reasoning") if isinstance(payload.get("reasoning"), dict) else {}
        payload["reasoning"] = {**ro, "effort": agx_eff}
    elif path == "/v1/messages":
        bt = 24576 if effort in ("high", "xhigh") else (8192 if effort == "medium" else 4096)
        payload["thinking"] = {"type": "enabled", "budget_tokens": bt}
    return payload


def _select_candidates(pin: str, target_base: str = "") -> tuple[list[core.Account], JSONResponse | None]:
    core.POOL.scan()
    if pin:
        acc = None
        for cand in core.POOL.accounts.values():
            if cand.name.lower() == pin:
                acc = cand
                break
        if not acc:
            return [], JSONResponse(
                {"error": {"message": f"Account {pin} not found", "type": "invalid_request_error", "code": "invalid_account"}},
                status_code=404,
            )
        if not acc.enabled:
            return [], JSONResponse(
                {"error": {"message": f"Account {acc.name} is disabled", "type": "invalid_request_error", "code": "invalid_account"}},
                status_code=400,
            )
        return [acc], None

    now = time.time()
    enabled_accs = [a for a in core.POOL.accounts.values() if a.enabled and not a.disabled_reason]
    if target_base and target_base != "gemini-auto" and "flash-lite" not in target_base:
        enabled_accs = [a for a in enabled_accs if target_base in _account_supported_models(_profile_for_account(a.name))]
    if not enabled_accs:
        return [], JSONResponse(
            {"error": {"message": f"No active Gemini Web accounts in Lane 3 offer {target_base or 'requested model'}", "type": "server_error", "code": "no_account"}},
            status_code=503,
        )
    rng = random.SystemRandom()
    ready = [a for a in enabled_accs if now >= a.cooldown_until]
    if ready:
        # Uniform random across all idle accounts (Pro + Enterprise equal weight); busy accounts only used if all idle ones are occupied
        ready.sort(key=lambda a: (a.inflight, rng.random()))
        return ready, None
    enabled_accs.sort(key=lambda a: (a.cooldown_until, a.inflight, rng.random()))
    return enabled_accs[:1], None


async def _ensure_account_gw_endpoint(acc: core.Account) -> tuple[str, str]:
    prof = _profile_for_account(acc.name)
    if not prof.exists:
        raise RuntimeError(f"Missing carbon-kit profile for {acc.name}")
    cfg = prof.load()
    port = cfg.get("port")
    if not port or not await asyncio.to_thread(ck.gw_healthy, cfg):
        cfg = await asyncio.to_thread(ck.ensure_gateway, prof)
        port = cfg.get("port")
    gw_api_key = await asyncio.to_thread(ck.gw_key, prof)
    return f"http://127.0.0.1:{port}", gw_api_key


def _mark_account_failure(acc: core.Account, status_code: int, detail: str) -> None:
    now = time.time()
    acc.fail += 1
    acc.last_error_at = now
    acc.last_error = f"HTTP {status_code}: {detail[:160]}" if status_code else detail[:160]
    if status_code in (401, 403):
        acc.cooldown_until = max(acc.cooldown_until, now + 180.0)
    elif status_code in (429, 500, 502, 503, 504) or status_code == 0:
        acc.cooldown_until = max(acc.cooldown_until, now + 40.0)


def _sse_keepalive_bytes(path: str, model_label: str = "") -> bytes:
    if path == "/v1/chat/completions":
        pkt = {
            "id": "chatcmpl-keepalive",
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": model_label or model_policy.get_policy()["full_model"],
            "choices": [{"index": 0, "delta": {"reasoning_content": " "}, "finish_reason": None}],
        }
        return ("data: " + json.dumps(pkt, separators=(",", ":")) + "\n\n").encode("utf-8")
    return b": keepalive\n\n"


async def _direct_gateway_forward(path: str, request: Request) -> Response:
    core.check_key(request)
    try:
        body = await request.json()
    except Exception:  # noqa: BLE001
        return JSONResponse({"error": {"message": "Invalid JSON request body", "type": "invalid_request_error"}}, status_code=400)

    target_base, target_full, target_eff = _resolve_lane3_target(path, body)
    pin = (request.headers.get("x-gemini-account") or request.headers.get("x-acp-account") or "").strip().lower()
    candidates, err_resp = _select_candidates(pin, target_base)
    if err_resp is not None:
        return err_resp

    payload = _prepare_forced_payload(path, body, target_full, target_eff)
    is_stream = bool(payload.get("stream"))
    last_status = 503
    last_raw = json.dumps({"error": {"message": "All Gemini Web accounts failed", "type": "server_error"}}).encode("utf-8")
    last_ctype = "application/json"
    last_acc_name = ""

    for idx, acc in enumerate(candidates):
        has_next = (idx + 1) < len(candidates)
        acc.last_pick = time.time()
        acc.inflight += 1
        client: httpx.AsyncClient | None = None
        upstream: httpx.Response | None = None
        send_task: asyncio.Task[httpx.Response] | None = None
        handed_off = False
        t_start = time.monotonic()
        try:
            base_url, gw_key = await _ensure_account_gw_endpoint(acc)
            hdr_timeout = FIRST_HEADER_FAILOVER_TIMEOUT if has_next else FIRST_HEADER_LAST_TIMEOUT
            client = httpx.AsyncClient(
                timeout=httpx.Timeout(STREAM_READ_TIMEOUT, connect=8.0, read=hdr_timeout, write=30.0),
                follow_redirects=False,
            )
            req = client.build_request(
                "POST",
                f"{base_url}{path}",
                json=payload,
                headers={
                    "Authorization": f"Bearer {gw_key}",
                    "Accept": "text/event-stream" if is_stream else "application/json",
                    "X-Agx-Feature-Mode": "remy",
                    "X-Agx-Effort": ("max" if target_eff == "xhigh" else target_eff),
                },
            )
            if not is_stream:
                upstream = await client.send(req, stream=False)
                status = upstream.status_code
                ctype = upstream.headers.get("content-type") or "application/json"
                raw = await upstream.aread()
                await upstream.aclose()
                upstream = None
                await client.aclose()
                client = None
                if status >= 400:
                    err_txt = raw.decode("utf-8", "replace")[:240]
                    _mark_account_failure(acc, status, err_txt)
                    log.warning("lane3 direct fail acc=%s status=%s elapsed=%.2fs err=%s",
                                acc.name, status, time.monotonic() - t_start, err_txt[:140])
                    last_status, last_raw, last_ctype, last_acc_name = status, raw, ctype, acc.name
                    if has_next and status != 400:
                        continue
                    hdrs = {"X-ACP-Upstream-Account": acc.name} if acc.name else {}
                    return Response(raw, status_code=status, media_type=ctype, headers=hdrs)
                acc.ok += 1
                acc.last_ok_at = time.time()
                acc.last_error = ""
                log.info("lane3 direct ok acc=%s stream=0 elapsed=%.2fs", acc.name, time.monotonic() - t_start)
                return Response(raw, status_code=status, media_type=ctype, headers={"X-ACP-Upstream-Account": acc.name})

            # Streaming mode: wait up to EARLY_STREAM_COMMIT_WAIT (14s) so any fast 401/403/429/502 auth or Scotty
            # upload failure triggers lossless failover to the next account; if still running at 14s (deep Neon High
            # reasoning), commit HTTP 200 SSE immediately and emit 16s reasoning heartbeats until real tokens arrive!
            send_task: asyncio.Task[httpx.Response] = asyncio.create_task(client.send(req, stream=True))
            done_pre, _ = await asyncio.wait({send_task}, timeout=EARLY_STREAM_COMMIT_WAIT)
            if done_pre:
                upstream = send_task.result()
                status = upstream.status_code
                ctype = upstream.headers.get("content-type") or "text/event-stream"
                if status >= 400:
                    raw = await upstream.aread()
                    await upstream.aclose()
                    upstream = None
                    await client.aclose()
                    client = None
                    err_txt = raw.decode("utf-8", "replace")[:240]
                    _mark_account_failure(acc, status, err_txt)
                    log.warning("lane3 direct fail acc=%s status=%s elapsed=%.2fs err=%s",
                                acc.name, status, time.monotonic() - t_start, err_txt[:140])
                    last_status, last_raw, last_ctype, last_acc_name = status, raw, ctype, acc.name
                    if has_next and status != 400:
                        continue
                    hdrs = {"X-ACP-Upstream-Account": acc.name} if acc.name else {}
                    return Response(raw, status_code=status, media_type=ctype, headers=hdrs)

            up_init = upstream
            send_ref = send_task
            cl_ref = client
            acc_ref = acc
            handed_off = True

            async def _sse_stream():
                up_cur: httpx.Response | None = up_init
                next_task: asyncio.Task | None = None
                ok_done = False
                t_headers = time.monotonic() - t_start
                try:
                    if up_cur is None:
                        yield _sse_keepalive_bytes(path, target_full)
                        while True:
                            done_w, _ = await asyncio.wait({send_ref}, timeout=SSE_HEARTBEAT_INTERVAL)
                            if done_w:
                                up_cur = send_ref.result()
                                t_headers = time.monotonic() - t_start
                                break
                            yield _sse_keepalive_bytes(path, target_full)
                        if up_cur.status_code >= 400:
                            raw_err = await up_cur.aread()
                            err_txt = raw_err.decode("utf-8", "replace")[:240]
                            _mark_account_failure(acc_ref, up_cur.status_code, err_txt)
                            log.warning("lane3 late upstream error acc=%s status=%s after %.2fs: %s",
                                        acc_ref.name, up_cur.status_code, t_headers, err_txt[:140])
                            err_pkt = {"error": {"message": err_txt or f"Upstream HTTP {up_cur.status_code}", "code": up_cur.status_code}}
                            yield ("data: " + json.dumps(err_pkt, ensure_ascii=False) + "\n\ndata: [DONE]\n\n").encode("utf-8")
                            return

                    ait = up_cur.aiter_raw().__aiter__()
                    while True:
                        if next_task is None:
                            next_task = asyncio.create_task(ait.__anext__())
                        done, _ = await asyncio.wait({next_task}, timeout=SSE_HEARTBEAT_INTERVAL)
                        if not done:
                            yield _sse_keepalive_bytes(path, target_full)
                            continue
                        try:
                            chunk = next_task.result()
                        except StopAsyncIteration:
                            ok_done = True
                            break
                        next_task = None
                        if chunk:
                            yield chunk
                except asyncio.CancelledError:
                    log.info("lane3 direct stream cancelled by client acc=%s after %.2fs", acc_ref.name, time.monotonic() - t_start)
                    raise
                except Exception as exc:  # noqa: BLE001
                    _mark_account_failure(acc_ref, 0, f"stream error: {type(exc).__name__}: {exc}")
                    log.warning("lane3 direct stream error acc=%s after %.2fs: %s", acc_ref.name, time.monotonic() - t_start, exc)
                finally:
                    if not send_ref.done():
                        send_ref.cancel()
                    if next_task is not None and not next_task.done():
                        next_task.cancel()
                    if ok_done:
                        acc_ref.ok += 1
                        acc_ref.last_ok_at = time.time()
                        acc_ref.last_error = ""
                        log.info("lane3 direct ok acc=%s stream=1 upstream_hdr=%.2fs total=%.2fs",
                                 acc_ref.name, t_headers, time.monotonic() - t_start)
                    acc_ref.inflight = max(0, acc_ref.inflight - 1)
                    if up_cur is not None:
                        try:
                            await up_cur.aclose()
                        except Exception:  # noqa: BLE001
                            pass
                    try:
                        await cl_ref.aclose()
                    except Exception:  # noqa: BLE001
                        pass

            return StreamingResponse(
                _sse_stream(),
                status_code=200,
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                    "X-ACP-Upstream-Account": acc.name,
                },
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            _mark_account_failure(acc, 0, f"{type(exc).__name__}: {exc}")
            log.warning("lane3 direct exception acc=%s elapsed=%.2fs: %s: %s",
                        acc.name, time.monotonic() - t_start, type(exc).__name__, exc)
            last_status = 502
            last_raw = json.dumps({"error": {"message": f"Upstream gateway error on {acc.name}: {type(exc).__name__}", "type": "server_error"}}).encode("utf-8")
            last_acc_name = acc.name
            if has_next:
                continue
        finally:
            if not handed_off:
                acc.inflight = max(0, acc.inflight - 1)
                if send_task is not None and not send_task.done():
                    send_task.cancel()
                if upstream is not None:
                    try:
                        await upstream.aclose()
                    except Exception:  # noqa: BLE001
                        pass
                if client is not None:
                    try:
                        await client.aclose()
                    except Exception:  # noqa: BLE001
                        pass

    hdrs = {"X-ACP-Upstream-Account": last_acc_name} if last_acc_name else {}
    return Response(last_raw, status_code=last_status, media_type=last_ctype, headers=hdrs)


outer = FastAPI(title="ACP-Ant-Lane3", docs_url=None, redoc_url=None, openapi_url=None)


@outer.on_event("startup")
async def _lane3_startup() -> None:
    await asyncio.to_thread(_sync_carbon_accounts)


@outer.post("/v1/chat/completions")
async def fast_chat_completions(request: Request) -> Response:
    return await _direct_gateway_forward("/v1/chat/completions", request)


@outer.post("/v1/responses")
async def fast_responses(request: Request) -> Response:
    return await _direct_gateway_forward("/v1/responses", request)


@outer.post("/v1/messages")
async def fast_messages(request: Request) -> Response:
    return await _direct_gateway_forward("/v1/messages", request)


@outer.post("/v1/messages/count_tokens")
async def count_tokens(request: Request):
    core.check_key(request)
    body = await request.json()
    raw = json.dumps(body.get("messages") or [], ensure_ascii=False) + str(body.get("system") or "")
    return {"input_tokens": core.est_tokens(raw)}


@outer.get("/admin/status")
async def admin_status(request: Request):
    _check_admin(request)
    core.POOL.scan()
    accounts_out = []
    for name, acc in sorted(core.POOL.accounts.items()):
        prof = _profile_for_account(name)
        gw_ok = False
        if prof.exists and acc.enabled:
            try:
                gw_ok = await asyncio.to_thread(ck.gw_healthy, prof.load())
                if not gw_ok:
                    await asyncio.to_thread(ck.ensure_gateway, prof)
                    gw_ok = await asyncio.to_thread(ck.gw_healthy, prof.load())
            except Exception:  # noqa: BLE001
                gw_ok = False
        elif prof.exists:
            try:
                gw_ok = await asyncio.to_thread(ck.gw_healthy, prof.load())
            except Exception:  # noqa: BLE001
                gw_ok = False
        st = "disabled" if not acc.enabled else "active"
        cooling = time.time() < acc.cooldown_until
        healthy = bool(acc.enabled and gw_ok and not acc.disabled_reason)
        err_msg = acc.disabled_reason or ("" if (gw_ok or not acc.enabled) else "carbon-kit 网关未就绪") or acc.last_error
        pcfg = prof.load() if prof.exists else {}
        accounts_out.append({
            "id": name,
            "label": name,
            "kind": pcfg.get("kind", "enterprise"),
            "status": st,
            "is_healthy": healthy,
            "cooling_down": cooling,
            "models": _account_supported_models(prof),
            "last_error": err_msg[:200] if not healthy and err_msg else "",
            "requests": acc.ok + acc.fail,
            "errors": acc.fail,
            "active_requests": acc.inflight,
            "last_used": int(max(acc.last_ok_at, acc.last_error_at)) if max(acc.last_ok_at, acc.last_error_at) > 0 else None,
            "last_success_at": int(acc.last_ok_at) if acc.last_ok_at > 0 else None,
        })
    return {"accounts": accounts_out, "model_breakers": {}}


@outer.post("/admin/accounts/{account_id}/enabled")
async def admin_set_enabled(account_id: str, request: Request):
    _check_admin(request)
    core.POOL.scan()
    acc = core.POOL.accounts.get(account_id)
    if not acc:
        for cand in core.POOL.accounts.values():
            if cand.name.lower() == account_id.lower():
                acc = cand
                break
    if not acc:
        return JSONResponse({"error": {"message": f"Account {account_id} not found"}}, status_code=404)
    body = await request.json()
    enabled = bool(body.get("enabled", True))
    dis_file = Path(acc.home) / "disabled"
    prof = _profile_for_account(acc.name)
    if enabled:
        dis_file.unlink(missing_ok=True)
        acc.disabled_reason = ""
        acc.cooldown_until = 0.0
        if prof.exists:
            await asyncio.to_thread(ck.ensure_gateway, prof)
    else:
        dis_file.write_text("disabled\n", encoding="utf-8")
        if prof.exists:
            await asyncio.to_thread(ck.stop_gateway, prof)
    core.POOL.scan()
    return {"ok": True, "account_id": acc.name, "enabled": enabled}


def _extract_cookie_str(body: dict) -> str:
    if isinstance(body.get("cookie_header"), str) and body["cookie_header"].strip():
        return body["cookie_header"].strip()
    cookies = body.get("cookies")
    if isinstance(cookies, list):
        pairs = []
        for c in cookies:
            if isinstance(c, dict) and c.get("name") and c.get("value"):
                dom = str(c.get("domain") or "").lstrip(".")
                if not dom or dom.endswith("google.com"):
                    pairs.append(f"{c['name']}={c['value']}")
        return "; ".join(pairs)
    return ""


def _has_gemini_web_domain(body: dict) -> bool:
    cookies = body.get("cookies")
    if isinstance(cookies, list):
        for c in cookies:
            if isinstance(c, dict) and "gemini.google.com" in str(c.get("domain") or "").lower():
                return True
    return False


async def _bind_pro_profile(label: str, ck_str: str) -> tuple[bool, str, dict]:
    tmp_name = label if (label and not label.startswith("web-")) else f"_pro_probe_{int(time.time())}"
    prof = ck.Profile(tmp_name)
    old = prof.load() if prof.exists else {}
    port = old.get("port") or ck.next_port()
    prof.dir.mkdir(parents=True, exist_ok=True)
    prof.cookie_file.write_text(ck_str, encoding="utf-8")
    prof.agx_home.mkdir(parents=True, exist_ok=True)
    (prof.agx_home / "cookie.txt").write_text(ck_str, encoding="utf-8")
    prof.save({**old, "name": prof.name, "kind": "pro", "port": port, "model": model_policy.get_policy()["full_model"]})
    st = await asyncio.to_thread(prof.pro_sync)
    if not st.get("logged_in"):
        if not old:
            shutil.rmtree(prof.dir, ignore_errors=True)
        return False, str(st.get("error") or "gemini.google.com 登录态校验未通过"), {}
    detected_email = str(st.get("email") or "").strip().lower()
    final_label = (label if (label and not label.startswith("web-")) else detected_email) or tmp_name
    if final_label != prof.name:
        target_prof = ck.Profile(final_label)
        t_old = target_prof.load() if target_prof.exists else {}
        t_port = t_old.get("port") or port
        if target_prof.exists:
            await asyncio.to_thread(ck.stop_gateway, target_prof)
            shutil.rmtree(target_prof.dir, ignore_errors=True)
        shutil.move(str(prof.dir), str(target_prof.dir))
        prof = target_prof
        old = t_old
        port = t_port
    models = list(st.get("models") or [])
    low_m = " ".join(str(x) for x in models).lower()
    if not any(k in low_m for k in ("helium", "hydrogen", "neon", "carbon", "pro")):
        if not old:
            shutil.rmtree(prof.dir, ignore_errors=True)
        return False, f"该账号网页端「任务」模式未检测到 Helium 权限（仅可用 [{', '.join(models)}]）", {}
    prof.save({
        **old,
        "name": final_label,
        "kind": "pro",
        "port": port,
        "model": model_policy.get_policy()["full_model"],
        "email": detected_email or final_label,
        "models": models,
        "slugs": st.get("slugs") or [],
        "added": old.get("added") or time.strftime("%Y-%m-%d %H:%M"),
    })
    if ck.gw_healthy(prof.load()):
        await asyncio.to_thread(ck.stop_gateway, prof)
    _ensure_account_dir(final_label)
    await asyncio.to_thread(ck.ensure_gateway, prof)
    _prime_pool_models()
    acc = core.POOL.accounts.get(final_label)
    if acc:
        acc.disabled_reason = ""
        acc.cooldown_until = 0.0
    return True, final_label, {"models": models, "kind": "pro"}


async def _bind_ent_profile(label: str, ck_str: str, cid: str) -> tuple[bool, str, dict]:
    if not label or label.startswith("web-"):
        return False, "商业版企业账号请填写企业邮箱（如 user@example.com）", {}
    if not cid:
        for existing_name in ck.all_profiles():
            c = ck.Profile(existing_name).load()
            if c.get("cid"):
                cid = c["cid"]
                break
    if not cid:
        return False, "缺少企业工作区 cid", {}
    prof = ck.Profile(label)
    old = prof.load() if prof.exists else {}
    port = old.get("port") or ck.next_port()
    prof.dir.mkdir(parents=True, exist_ok=True)
    prof.cookie_file.write_text(ck_str, encoding="utf-8")
    prof.agx_home.mkdir(parents=True, exist_ok=True)
    (prof.agx_home / "cookie.txt").write_text(ck_str, encoding="utf-8")
    prof.save({**old, "name": label, "kind": "enterprise", "cid": cid, "port": port, "model": model_policy.get_policy()["full_model"]})
    try:
        project, agent = await asyncio.to_thread(prof.discover, cid)
    except Exception as exc:  # noqa: BLE001
        if not old:
            shutil.rmtree(prof.dir, ignore_errors=True)
        return False, f"企业工作区验证失败: {exc}", {}
    prof.save({
        **prof.load(),
        "project": project,
        "agent": agent,
        "email": label,
        "added": old.get("added") or time.strftime("%Y-%m-%d %H:%M"),
    })
    _ensure_account_dir(label)
    await asyncio.to_thread(ck.ensure_gateway, prof)
    _prime_pool_models()
    acc = core.POOL.accounts.get(label)
    if acc:
        acc.disabled_reason = ""
        acc.cooldown_until = 0.0
    return True, label, {"cid": cid, "kind": "enterprise"}


@outer.put("/admin/accounts/{account_id}/cookies")
async def admin_update_cookies(account_id: str, request: Request):
    _check_admin(request)
    body = await request.json()
    ck_str = _extract_cookie_str(body)
    if "SAPISID=" not in ck_str:
        return JSONResponse({"error": {"message": "Cookie 中缺少 SAPISID"}}, status_code=400)
    prof = _profile_for_account(account_id)
    if not prof.exists:
        return JSONResponse({"error": {"message": f"Profile {account_id} not found"}}, status_code=404)
    prof.cookie_file.write_text(ck_str, encoding="utf-8")
    prof.agx_home.mkdir(parents=True, exist_ok=True)
    (prof.agx_home / "cookie.txt").write_text(ck_str, encoding="utf-8")
    pcfg = prof.load()
    if pcfg.get("kind") == "pro":
        st = await asyncio.to_thread(prof.pro_sync)
        if not st.get("logged_in"):
            return JSONResponse({"error": {"message": f"Pro 登录态校验失败: {st.get('error') or '未登录'}"}}, status_code=400)
        prof.save({**pcfg, "models": st.get("models") or pcfg.get("models") or [], "slugs": st.get("slugs") or pcfg.get("slugs") or []})
        await asyncio.to_thread(ck.stop_gateway, prof)
        await asyncio.to_thread(ck.ensure_gateway, prof)
    acc = core.POOL.accounts.get(account_id)
    if acc:
        acc.disabled_reason = ""
        acc.cooldown_until = 0.0
    return {"ok": True, "id": account_id, "kind": pcfg.get("kind", "enterprise")}


@outer.post("/admin/accounts")
async def admin_add_account(request: Request):
    _check_admin(request)
    body = await request.json()
    label = str(body.get("label") or "").strip().lower()
    ck_str = _extract_cookie_str(body)
    if "SAPISID=" not in ck_str:
        return JSONResponse({"error": {"message": "Cookie 中缺少 SAPISID"}}, status_code=400)
    req_kind = str(body.get("kind") or "").strip().lower()
    cid = str(body.get("cid") or "").strip()

    if req_kind in ("pro", "ultra"):
        order = ["pro"]
    elif req_kind in ("ent", "enterprise"):
        order = ["enterprise"]
    else:
        is_gmail = label.endswith("@gmail.com") or label.endswith("@googlemail.com") or label.startswith("web-") or not label
        if cid and not _has_gemini_web_domain(body) and not is_gmail:
            order = ["enterprise", "pro"]
        elif is_gmail or _has_gemini_web_domain(body):
            order = ["pro", "enterprise"]
        else:
            order = ["enterprise", "pro"]

    errors = []
    for k in order:
        if k == "pro":
            ok, msg_or_id, extra = await _bind_pro_profile(label, ck_str)
        else:
            ok, msg_or_id, extra = await _bind_ent_profile(label, ck_str, cid)
        if ok:
            return {"ok": True, "id": msg_or_id, "label": msg_or_id, "status": "active", **extra}
        errors.append(f"[{k}] {msg_or_id}")
    return JSONResponse({"error": {"message": " / ".join(errors)}}, status_code=400)


@outer.delete("/admin/accounts/{account_id}")
async def admin_delete_account(account_id: str, request: Request):
    _check_admin(request)
    prof = _profile_for_account(account_id)
    if prof.exists:
        await asyncio.to_thread(ck.stop_gateway, prof)
        shutil.rmtree(prof.dir, ignore_errors=True)
    acc_dir = ACCOUNTS_DIR / account_id
    if acc_dir.is_dir():
        shutil.rmtree(acc_dir, ignore_errors=True)
    core.POOL.scan()
    return {"ok": True}


outer.mount("/", core.app)


class _GeminiAccountHeaderASGI:
    """Translate `X-Gemini-Account` sent by web_provider.py into `X-ACP-Account` for acp_ant."""

    def __init__(self, inner):
        self.inner = inner

    async def __call__(self, scope, receive, send):
        if scope.get("type") == "http":
            hdrs = list(scope.get("headers") or [])
            has_acp = any(k.lower() == b"x-acp-account" for k, _ in hdrs)
            if not has_acp:
                for k, v in hdrs:
                    if k.lower() == b"x-gemini-account" and v:
                        hdrs.append((b"x-acp-account", v))
                        scope = dict(scope, headers=hdrs)
                        break
        await self.inner(scope, receive, send)


app = _GeminiAccountHeaderASGI(outer)

