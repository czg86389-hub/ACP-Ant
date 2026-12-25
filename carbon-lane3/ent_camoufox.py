#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Server-Side Camoufox (Linux Firefox, Zero-DBSC) Login Console & 24/7 Keepalive Daemon.

- Listens on 127.0.0.1:18899 (tunnel via `ssh -L 18899:127.0.0.1:18899 Server`).
- Logs into commercial Google Enterprise accounts (`enterprise.gemini.google.com`) inside Linux Camoufox
  routed through the user's trusted US SOCKS5 proxy so sessions have ZERO Windows Chrome DBSC hardware lock.
- Persists full Playwright `storage_state` (cookies + localStorage) on disk (`$LANE3_ROOT/firefox-states/`).
- Background 45-minute keepalive loop headlessly refreshes every bound account right on 24/7/365,
  completely independent of the user's laptop.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import random
import re
import secrets
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import quote, unquote, urlsplit

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("ent-camoufox")

LANE3_ROOT = Path(os.environ.get("LANE3_ROOT") or Path(__file__).resolve().parent).resolve()
AGY_MAIN_ROOT = Path(os.environ.get("AGY_MAIN_ROOT") or LANE3_ROOT.parent).resolve()
STATES_DIR = LANE3_ROOT / "firefox-states"
STATES_DIR.mkdir(parents=True, exist_ok=True)
PROXY_CFG_FILE = LANE3_ROOT / "firefox-proxy.json"
CAMOUFOX_BIN = os.environ.get("ACPANT_CAMOUFOX_BIN") or str(AGY_MAIN_ROOT / "camoufox-bin" / "camoufox")
WEB_CFG_PATH = AGY_MAIN_ROOT / "geminiweb.json"

DEFAULT_ACCOUNTS = [x.strip() for x in os.environ.get("ACPANT_ENT_ACCOUNTS", "").split(",") if x.strip()]
CID_RE = re.compile(r"enterprise\.gemini\.google\.com/cid/([0-9a-fA-F-]{36})")
SIGNIN_RE = re.compile(r"accounts\.google\.com/(?:v3/)?signin|ServiceLogin", re.I)


def _admin_key() -> str:
    cfg = json.loads(WEB_CFG_PATH.read_text(encoding="utf-8"))
    return str(cfg.get("admin_key") or cfg.get("api_key") or "").strip()


def _get_proxy_url() -> str:
    env_p = (os.environ.get("ENT_SOCKS5_PROXY") or "").strip()
    if env_p:
        return env_p
    if PROXY_CFG_FILE.is_file():
        try:
            return str(json.loads(PROXY_CFG_FILE.read_text(encoding="utf-8")).get("proxy") or "").strip()
        except Exception:
            pass
    return ""


def _state_path(email: str) -> Path:
    safe = re.sub(r"[^a-zA-Z0-9_.@-]", "_", email.strip().lower())
    return STATES_DIR / f"{safe}.json"


def _meta_path(email: str) -> Path:
    safe = re.sub(r"[^a-zA-Z0-9_.@-]", "_", email.strip().lower())
    return STATES_DIR / f"{safe}.meta.json"


class _LocalSocksRelay:
    """Ephemeral 127.0.0.1 SOCKS5 no-auth listener forwarding to authenticated upstream SOCKS5."""

    def __init__(self, host: str, port: int, username: str, password: str) -> None:
        self.host = host
        self.port = port
        self.username = username.encode("utf-8")
        self.password = password.encode("utf-8")
        self._server: asyncio.AbstractServer | None = None

    async def start(self) -> str:
        self._server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        port = self._server.sockets[0].getsockname()[1]
        return f"socks5://127.0.0.1:{port}"

    async def close(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

    async def _handle(self, cr: asyncio.StreamReader, cw: asyncio.StreamWriter) -> None:
        uw = None
        try:
            hdr = await cr.readexactly(2)
            if hdr[0] != 5:
                return
            await cr.readexactly(hdr[1])
            cw.write(b"\x05\x00")
            await cw.drain()

            req = await cr.readexactly(4)
            atyp = req[3]
            if atyp == 1:
                addr_raw = await cr.readexactly(4)
            elif atyp == 3:
                ln = await cr.readexactly(1)
                addr_raw = ln + await cr.readexactly(ln[0])
            elif atyp == 4:
                addr_raw = await cr.readexactly(16)
            else:
                return
            port_raw = await cr.readexactly(2)

            ur, uw = await asyncio.wait_for(asyncio.open_connection(self.host, self.port), 15)
            uw.write(b"\x05\x02\x00\x02")
            await uw.drain()
            uhdr = await ur.readexactly(2)
            if uhdr[1] == 2:
                uw.write(bytes([1, len(self.username)]) + self.username + bytes([len(self.password)]) + self.password)
                await uw.drain()
                ures = await ur.readexactly(2)
                if ures[1] != 0:
                    cw.write(b"\x05\x01\x00\x01\x00\x00\x00\x00\x00\x00")
                    await cw.drain()
                    return
            elif uhdr[1] != 0:
                return

            uw.write(req + addr_raw + port_raw)
            await uw.drain()
            urep = await ur.readexactly(4)
            uatyp = urep[3]
            if uatyp == 1:
                ubnd = await ur.readexactly(6)
            elif uatyp == 3:
                uln = await ur.readexactly(1)
                ubnd = uln + await ur.readexactly(uln[0] + 2)
            else:
                ubnd = await ur.readexactly(18)
            cw.write(urep + ubnd)
            await cw.drain()
            if urep[1] != 0:
                return

            async def pipe(r: asyncio.StreamReader, w: asyncio.StreamWriter) -> None:
                try:
                    while True:
                        chunk = await r.read(32768)
                        if not chunk:
                            break
                        w.write(chunk)
                        await w.drain()
                except Exception:
                    pass
                finally:
                    try:
                        w.close()
                    except Exception:
                        pass

            await asyncio.gather(pipe(cr, uw), pipe(ur, cw))
        except Exception:
            pass
        finally:
            for w in (cw, uw):
                if w is not None:
                    try:
                        w.close()
                    except Exception:
                        pass


def _build_proxy(proxy_url: str) -> tuple[dict[str, str] | None, _LocalSocksRelay | None]:
    if not proxy_url:
        return None, None
    s = re.sub(r"^socks5h://", "socks5://", proxy_url.strip(), flags=re.I)
    u = urlsplit(s)
    if u.scheme.lower() == "socks5" and u.username is not None:
        return None, _LocalSocksRelay(u.hostname or "", int(u.port or 1080), unquote(u.username), unquote(u.password or ""))
    out = {"server": f"{u.scheme}://{u.hostname}:{u.port}"}
    if u.username is not None:
        out["username"] = unquote(u.username)
        out["password"] = unquote(u.password or "")
    return out, None


def _cookies_to_header(raw_cookies: list[dict[str, Any]]) -> str:
    pairs = []
    seen = {}
    for c in raw_cookies:
        dom = str(c.get("domain") or "").lstrip(".")
        name = str(c.get("name") or "")
        val = str(c.get("value") or "")
        if name and val and (not dom or dom.endswith("google.com")):
            seen[name] = val
    for k, v in seen.items():
        pairs.append(f"{k}={v}")
    return "; ".join(pairs)


def _push_to_lane3(email: str, cid: str, cookie_header: str) -> dict[str, Any]:
    akey = _admin_key()
    # Try PUT /cookies first if account already exists, else POST /admin/accounts
    body_put = json.dumps({"cookie_header": cookie_header}).encode("utf-8")
    req_put = urllib.request.Request(
        f"http://127.0.0.1:2052/admin/accounts/{quote(email, safe='@._-')}/cookies",
        data=body_put,
        method="PUT",
        headers={"Authorization": f"Bearer {akey}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req_put, timeout=25) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        if e.code != 404:
            raise RuntimeError(f"Lane3 PUT cookies HTTP {e.code}: {e.read().decode('utf-8', 'replace')}") from None
    body_post = json.dumps({"label": email, "cid": cid, "cookie_header": cookie_header}).encode("utf-8")
    req_post = urllib.request.Request(
        "http://127.0.0.1:2052/admin/accounts",
        data=body_post,
        method="POST",
        headers={"Authorization": f"Bearer {akey}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req_post, timeout=45) as r:
        return json.loads(r.read().decode("utf-8"))


def _verify_enterprise_cookie(email: str) -> bool:
    os.environ["CARBON_FORCE_IPV4"] = "1"
    os.environ["CARBON_KIT_HOME"] = str(LANE3_ROOT / "carbon-data")
    if str(LANE3_ROOT) not in sys.path:
        sys.path.insert(0, str(LANE3_ROOT))
    import carbon_kit as ck  # noqa: E402
    p = ck.Profile(email)
    if not p.exists:
        return False
    cfg = p.load()
    r = p.http("POST", f"{ck.DE}/locations/global:lookupAppConfig", {"configId": cfg["cid"]}, _retry=False)
    return bool(r.get("engine"))


_CAMOUFOX_LOCK = asyncio.Lock()


class EntLoginSession:
    def __init__(self, view: str, email: str, proxy_url: str) -> None:
        self.view = view
        self.email = email.strip().lower()
        self.proxy_url = proxy_url
        self.state = "starting"  # starting -> waiting -> saving -> done | failed | cancelled
        self.error = ""
        self.cid = ""
        self.started = time.time()
        self.page: Any = None
        self.context: Any = None
        self._stop = asyncio.Event()
        self._input_lock = asyncio.Lock()
        self._task: asyncio.Task | None = None

    def cancel(self) -> None:
        if self.state not in ("done", "failed", "cancelled"):
            self.state = "cancelled"
        self._stop.set()

    async def run(self) -> None:
        from camoufox.async_api import AsyncCamoufox

        pw_proxy, relay = _build_proxy(self.proxy_url)
        target_url = (
            "https://accounts.google.com/ServiceLogin?hl=zh-CN"
            "&continue=https%3A%2F%2Fenterprise.gemini.google.com%2F"
            + ("&Email=" + quote(self.email, safe="") if self.email else "")
        )
        try:
            async with _CAMOUFOX_LOCK:
                if relay is not None:
                    local_srv = await relay.start()
                    pw_proxy = {"server": local_srv}
                async with AsyncCamoufox(
                    executable_path=CAMOUFOX_BIN,
                    headless=True,
                    os="linux",
                    window=(1280, 800),
                    proxy=pw_proxy,
                    locale="en-US",
                    i_know_what_im_doing=True,
                    config={"timezone": "America/Los_Angeles"},
                ) as browser:
                    context = await browser.new_context(
                        viewport={"width": 1280, "height": 800},
                        locale="zh-CN",
                        timezone_id="America/Los_Angeles",
                    )
                    self.context = context
                    page = await context.new_page()
                    self.page = page
                    self.state = "waiting"
                    await page.goto(target_url, wait_until="domcontentloaded", timeout=45000)

                    if self.email:
                        try:
                            await asyncio.sleep(1.0)
                            inp = page.locator('input[type="email"]')
                            if await inp.count() > 0 and await inp.first.is_visible():
                                cur_val = await inp.first.input_value()
                                if not cur_val.strip():
                                    await inp.first.fill(self.email)
                                await page.keyboard.press("Enter")
                        except Exception:
                            pass

                    deadline = time.time() + 900
                    while not self._stop.is_set() and time.time() < deadline:
                        await asyncio.sleep(1.2)
                        cur_url = str(page.url or "")
                        m = CID_RE.search(cur_url)
                        if not m or SIGNIN_RE.search(cur_url):
                            continue
                        cid = m.group(1)
                        raw_cookies = await context.cookies()
                        ck_hdr = _cookies_to_header(raw_cookies)
                        if "SAPISID=" not in ck_hdr or "__Secure-1PSID=" not in ck_hdr:
                            continue
                        self.state = "saving"
                        await asyncio.sleep(3.0)
                        raw_cookies = await context.cookies()
                        ck_hdr = _cookies_to_header(raw_cookies)

                        sp = _state_path(self.email)
                        tmp_sp = sp.with_suffix(".json.tmp")
                        await context.storage_state(path=str(tmp_sp))
                        os.chmod(tmp_sp, 0o600)
                        os.replace(tmp_sp, sp)

                        await asyncio.to_thread(_push_to_lane3, self.email, cid, ck_hdr)
                        ok = await asyncio.to_thread(_verify_enterprise_cookie, self.email)
                        if not ok:
                            raise RuntimeError("Cookie 已保存但 lookupAppConfig 校验未通过")

                        mp = _meta_path(self.email)
                        mp.write_text(json.dumps({
                            "email": self.email,
                            "cid": cid,
                            "bound_at": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
                            "last_refresh_at": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
                            "refresh_ok": True,
                            "non_dbsc": True,
                        }, ensure_ascii=False, indent=2), encoding="utf-8")
                        self.cid = cid
                        self.state = "done"
                        log.info("Successfully bound non-DBSC Firefox profile for %s (cid=%s)", self.email, cid)
                        self._stop.set()
                        return

                    if self.state not in ("done", "cancelled", "failed"):
                        self.state = "failed"
                        self.error = "等待登录超时（15 分钟）"
        except asyncio.CancelledError:
            self.state = "cancelled"
        except Exception as exc:
            log.exception("Camoufox login error for %s", self.email)
            if self.state not in ("done", "cancelled"):
                self.state = "failed"
                self.error = str(exc)[:260]
        finally:
            self.page = None
            self.context = None
            self._stop.set()
            if relay is not None:
                await relay.close()

    async def handle_input(self, msg: dict) -> None:
        page = self.page
        if page is None or self.state != "waiting":
            return
        async with self._input_lock:
            t = msg.get("type")
            try:
                if t == "pointer":
                    act = msg.get("action")
                    x, y = float(msg.get("x") or 0), float(msg.get("y") or 0)
                    btn = {0: "left", 1: "middle", 2: "right"}.get(int(msg.get("button") or 0), "left")
                    if act == "move":
                        await page.mouse.move(x, y)
                    elif act == "down":
                        await page.mouse.down(button=btn)
                    elif act == "up":
                        await page.mouse.up(button=btn)
                elif t == "wheel":
                    await page.mouse.wheel(float(msg.get("dx") or 0), float(msg.get("dy") or 0))
                elif t == "text":
                    txt = str(msg.get("text") or "")
                    if txt:
                        await page.keyboard.insert_text(txt)
                        if msg.get("enter"):
                            await asyncio.sleep(0.15)
                            await page.keyboard.press("Enter")
                elif t == "key":
                    key = str(msg.get("key") or "")
                    act = msg.get("action")
                    if not key:
                        return
                    if len(key) == 1:
                        if act == "down":
                            await page.keyboard.insert_text(key)
                    else:
                        if act == "down":
                            await page.keyboard.down(key)
                        elif act == "up":
                            await page.keyboard.up(key)
            except Exception:
                pass


async def refresh_one_headless(email: str) -> tuple[bool, str]:
    """Open headless Camoufox on using saved storage_state, let Firefox rotate Google cookies,
    save updated storage_state, and hot-push fresh cookies to Lane 3."""
    from camoufox.async_api import AsyncCamoufox

    sp = _state_path(email)
    mp = _meta_path(email)
    if not sp.is_file():
        return False, "no storage_state file"
    meta = json.loads(mp.read_text(encoding="utf-8")) if mp.is_file() else {}
    cid = str(meta.get("cid") or "44a179c5-e533-453d-b994-cd4f5e381a3a")
    pw_proxy, relay = _build_proxy(_get_proxy_url())
    try:
        async with _CAMOUFOX_LOCK:
            if relay is not None:
                local_srv = await relay.start()
                pw_proxy = {"server": local_srv}
            async with AsyncCamoufox(
                executable_path=CAMOUFOX_BIN,
                headless=True,
                os="linux",
                window=(1280, 800),
                proxy=pw_proxy,
                locale="en-US",
                i_know_what_im_doing=True,
                config={"timezone": "America/Los_Angeles"},
            ) as browser:
                context = await browser.new_context(
                    viewport={"width": 1280, "height": 800},
                    locale="zh-CN",
                    timezone_id="America/Los_Angeles",
                    storage_state=str(sp),
                )
                page = await context.new_page()
                await page.goto(f"https://enterprise.gemini.google.com/cid/{cid}", wait_until="domcontentloaded", timeout=45000)
                await asyncio.sleep(7.0)
                cur_url = str(page.url or "")
                if SIGNIN_RE.search(cur_url):
                    return False, f"redirected to signin: {cur_url[:120]}"
                raw_cookies = await context.cookies()
                ck_hdr = _cookies_to_header(raw_cookies)
                if "SAPISID=" not in ck_hdr:
                    return False, "missing SAPISID after headless load"

                tmp_sp = sp.with_suffix(".json.tmp")
                await context.storage_state(path=str(tmp_sp))
                os.chmod(tmp_sp, 0o600)
                os.replace(tmp_sp, sp)

                await asyncio.to_thread(_push_to_lane3, email, cid, ck_hdr)
                ok = await asyncio.to_thread(_verify_enterprise_cookie, email)
                meta.update({
                    "email": email,
                    "cid": cid,
                    "last_refresh_at": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
                    "refresh_ok": bool(ok),
                    "last_error": "" if ok else "lookupAppConfig returned false",
                })
                mp.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
                return bool(ok), ("OK" if ok else "lookupAppConfig failed")
    except Exception as exc:
        err = str(exc)[:240]
        meta.update({
            "last_refresh_at": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
            "refresh_ok": False,
            "last_error": err,
        })
        mp.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return False, err
    finally:
        if relay is not None:
            await relay.close()


SESSIONS: dict[str, EntLoginSession] = {}
app = FastAPI(title="ACP-Ant-Ent-Camoufox", docs_url=None, redoc_url=None)


async def _keepalive_daemon() -> None:
    await asyncio.sleep(60)
    while True:
        # Refresh every 42-48 minutes
        await asyncio.sleep(random.uniform(42 * 60, 48 * 60))
        # Skip while an interactive login is running
        if any(not s._stop.is_set() for s in SESSIONS.values()):
            continue
        state_files = sorted(p for p in STATES_DIR.glob("*.json") if not p.name.endswith(".meta.json"))
        for sp in state_files:
            if any(not s._stop.is_set() for s in SESSIONS.values()):
                break
            mp = sp.with_suffix(".meta.json")
            email = sp.stem
            if mp.is_file():
                try:
                    email = str(json.loads(mp.read_text(encoding="utf-8")).get("email") or email)
                except Exception:
                    pass
            log.info("Auto-refreshing non-DBSC Firefox session for %s ...", email)
            ok, msg = await refresh_one_headless(email)
            log.info("Auto-refresh %s -> ok=%s (%s)", email, ok, msg)
            await asyncio.sleep(4.0)


@app.on_event("startup")
async def _on_startup() -> None:
    # Cookie rotation is owned exclusively by carbon_kit.py's 15-min RotateCookies loop
    # (non-DBSC Firefox sessions renew __Secure-1PSIDTS directly over HTTPS; dual-rotation must never occur).
    log.info("Ent Camoufox login console ready (single-owner RotateCookies active in carbon_kit)")


@app.get("/api/accounts")
async def api_accounts():
    seen = list(DEFAULT_ACCOUNTS)
    for mp in sorted(STATES_DIR.glob("*.meta.json")):
        try:
            em = str(json.loads(mp.read_text(encoding="utf-8")).get("email") or "").strip().lower()
            if em and em not in seen:
                seen.append(em)
        except Exception:
            pass
    out = []
    for em in seen:
        sp = _state_path(em)
        mp = _meta_path(em)
        meta = json.loads(mp.read_text(encoding="utf-8")) if mp.is_file() else {}
        out.append({
            "email": em,
            "bound": sp.is_file() and bool(meta.get("refresh_ok", True)),
            "bound_at": meta.get("bound_at", ""),
            "last_refresh_at": meta.get("last_refresh_at", ""),
            "last_error": meta.get("last_error", ""),
        })
    return {"accounts": out, "proxy": bool(_get_proxy_url())}


@app.post("/api/start")
async def api_start(req: Request):
    body = await req.json()
    email = str(body.get("email") or "").strip().lower()
    if not email or "@" not in email:
        return JSONResponse({"error": "请输入有效邮箱"}, status_code=400)
    # Cancel any existing active session first so _CAMOUFOX_LOCK frees immediately
    for old in list(SESSIONS.values()):
        if not old._stop.is_set():
            old.cancel()
            if old._task and not old._task.done():
                old._task.cancel()
    await asyncio.sleep(0.5)
    view = "ent-" + secrets.token_urlsafe(12)
    sess = EntLoginSession(view, email, _get_proxy_url())
    SESSIONS[view] = sess
    sess._task = asyncio.create_task(sess.run())
    return {"ok": True, "view": view, "email": email}


@app.post("/api/cancel/{view}")
async def api_cancel(view: str):
    s = SESSIONS.get(view)
    if s:
        s.cancel()
        if s._task and not s._task.done():
            s._task.cancel()
    return {"ok": True}


@app.post("/api/test-refresh")
async def api_test_refresh(req: Request):
    body = await req.json()
    email = str(body.get("email") or "").strip().lower()
    ok, msg = await refresh_one_headless(email)
    return {"ok": ok, "message": msg}


@app.websocket("/ws/{view}")
async def ws_relay(websocket: WebSocket, view: str):
    await websocket.accept()
    s = SESSIONS.get(view)
    if not s:
        await websocket.close(code=4404)
        return

    async def sender() -> None:
        last_st = ""
        while not s._stop.is_set():
            if s.state != last_st:
                last_st = s.state
                await websocket.send_text(json.dumps({"type": "status", "status": last_st, "error": s.error}))
            page = s.page
            if page is not None and s.state in ("waiting", "saving"):
                try:
                    jpg = await page.screenshot(type="jpeg", quality=68, timeout=5000)
                    await websocket.send_bytes(jpg)
                except Exception:
                    pass
            await asyncio.sleep(0.28)
        await websocket.send_text(json.dumps({"type": "status", "status": s.state, "error": s.error}))

    async def receiver() -> None:
        while not s._stop.is_set():
            raw = await websocket.receive_text()
            try:
                msg = json.loads(raw)
            except ValueError:
                continue
            if isinstance(msg, dict):
                await s.handle_input(msg)

    t1 = asyncio.create_task(sender())
    t2 = asyncio.create_task(receiver())
    try:
        await asyncio.wait({t1, t2}, return_when=asyncio.FIRST_COMPLETED)
    except WebSocketDisconnect:
        pass
    finally:
        for t in (t1, t2):
            if not t.done():
                t.cancel()


INDEX_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>服务器端 Firefox 永久脱机绑定控制台</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, "Microsoft YaHei", sans-serif; background: #0f172a; color: #e2e8f0; padding: 18px 24px; }
  h1 { font-size: 20px; margin: 0 0 6px; color: #38bdf8; }
  .sub { font-size: 13px; color: #94a3b8; margin-bottom: 16px; }
  .grid { display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 16px; }
  .card { background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 12px 14px; min-width: 230px; display: flex; flex-direction: column; gap: 8px; }
  .card.done { border-color: #10b981; background: #064e3b44; }
  .email { font-weight: 600; font-size: 14px; }
  .badge { font-size: 12px; color: #fbbf24; }
  .card.done .badge { color: #34d399; }
  button { background: #2563eb; color: #fff; border: none; border-radius: 6px; padding: 7px 12px; font-size: 13px; cursor: pointer; font-weight: 600; }
  button:hover { background: #1d4ed8; }
  button.sec { background: #475569; }
  .toolbar { display: flex; gap: 8px; align-items: center; background: #1e293b; padding: 10px 14px; border-radius: 10px; margin-bottom: 12px; flex-wrap: wrap; }
  input[type=text], input[type=password] { background: #0f172a; border: 1px solid #475569; color: #f8fafc; padding: 7px 10px; border-radius: 6px; font-size: 13px; width: 260px; }
  #statusBox { font-size: 14px; font-weight: 600; color: #38bdf8; margin-left: auto; }
  #stageWrap { position: relative; width: 1024px; max-width: 100%; border: 2px solid #334155; border-radius: 10px; overflow: hidden; background: #020617; }
  canvas { display: block; width: 100%; height: auto; outline: none; cursor: pointer; }
</style>
</head>
<body>
  <h1>服务器端 Firefox（免 DBSC 硬件锁）永久绑定控制台</h1>
  <div class="sub">在这里登录的商业号直接保存在 服务器硬盘并每 45 分钟由服务器自动无头续期，<b>全部显示绿色「已永久绑定」后，你的笔记本即可随时关机！</b></div>

  <div class="grid" id="accGrid">加载中...</div>

  <div class="toolbar">
    <span>快捷输入栏（防止远程输入法吞字，输入密码或验证码点发送即可）：</span>
    <input type="text" id="pasteTxt" placeholder="在此粘贴密码 / 文本...">
    <button onclick="sendQuickText(true)">填入并按回车 ↵</button>
    <button class="sec" onclick="sendQuickText(false)">仅填入</button>
    <button class="sec" onclick="cancelCur()">关闭当前窗口</button>
    <span id="statusBox">请点击上方任意账号的「开始服务器登录」</span>
  </div>

  <div id="stageWrap">
    <canvas id="screen" width="1280" height="800" tabindex="0"></canvas>
  </div>

<script>
let curView = null, ws = null;
const canvas = document.getElementById('screen');
const ctx = canvas.getContext('2d');

async function loadAccounts() {
  const r = await fetch('/api/accounts');
  const d = await r.json();
  const g = document.getElementById('accGrid');
  g.innerHTML = '';
  for (const a of d.accounts) {
    const div = document.createElement('div');
    div.className = 'card' + (a.bound ? ' done' : '');
    div.innerHTML = `
      <div class="email">${a.email}</div>
      <div class="badge">${a.bound ? '✅ 已永久绑定服务器 Firefox' : '⏳ 待服务器端登录'}</div>
      <button onclick="startLogin('${a.email}')">${a.bound ? '重新登录' : '开始服务器登录'}</button>
    `;
    g.appendChild(div);
  }
}

async function startLogin(email) {
  document.getElementById('statusBox').textContent = '正在 启动 Firefox（美国代理出口）: ' + email + ' ...';
  if (ws) { try { ws.close(); } catch(e){} ws = null; }
  const r = await fetch('/api/start', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({email})});
  const d = await r.json();
  if (!d.ok) { alert(d.error || '启动失败'); return; }
  curView = d.view;
  ws = new WebSocket(`ws://${location.host}/ws/${curView}`);
  ws.binaryType = 'blob';
  ws.onmessage = async (ev) => {
    if (typeof ev.data === 'string') {
      const m = JSON.parse(ev.data);
      if (m.type === 'status') {
        const sb = document.getElementById('statusBox');
        if (m.status === 'waiting') sb.textContent = '🟢 已打开 Google 登录页（' + email + '），请输入密码完成登录';
        else if (m.status === 'saving') sb.textContent = '⏳ 检测到进入企业工作区，正在保存持久化存档并校验...';
        else if (m.status === 'done') {
          sb.textContent = '🎉 ' + email + ' 已永久焊死在 服务器！请继续点下一个账号';
          ctx.fillStyle = '#064e3b'; ctx.fillRect(0,0,1280,800);
          ctx.fillStyle = '#34d399'; ctx.font = 'bold 34px sans-serif';
          ctx.fillText('✅ ' + email + ' 已永久绑定至 服务器！', 220, 400);
          loadAccounts();
        } else if (m.status === 'failed') {
          sb.textContent = '❌ 失败: ' + (m.error || '');
        }
      }
    } else {
      const bmp = await createImageBitmap(ev.data);
      ctx.drawImage(bmp, 0, 0, 1280, 800);
      bmp.close();
    }
  };
  canvas.focus();
}

async function cancelCur() {
  if (curView) await fetch('/api/cancel/' + curView, {method:'POST'});
  if (ws) { try { ws.close(); } catch(e){} ws = null; }
  document.getElementById('statusBox').textContent = '已关闭当前窗口';
}

function sendQuickText(enter) {
  const inp = document.getElementById('pasteTxt');
  if (!ws || ws.readyState !== 1 || !inp.value) return;
  ws.send(JSON.stringify({type:'text', text: inp.value, enter: !!enter}));
  inp.value = '';
  canvas.focus();
}

document.getElementById('pasteTxt').addEventListener('keydown', (e) => {
  if (e.key === 'Enter') { e.preventDefault(); sendQuickText(true); }
});

function coords(e) {
  const rect = canvas.getBoundingClientRect();
  return { x: (e.clientX - rect.left) * (1280 / rect.width), y: (e.clientY - rect.top) * (800 / rect.height) };
}
canvas.addEventListener('mousedown', (e) => {
  canvas.focus();
  if (!ws || ws.readyState !== 1) return;
  const p = coords(e);
  ws.send(JSON.stringify({type:'pointer', action:'move', x:p.x, y:p.y}));
  ws.send(JSON.stringify({type:'pointer', action:'down', x:p.x, y:p.y, button:e.button}));
});
canvas.addEventListener('mouseup', (e) => {
  if (!ws || ws.readyState !== 1) return;
  const p = coords(e);
  ws.send(JSON.stringify({type:'pointer', action:'up', x:p.x, y:p.y, button:e.button}));
});
canvas.addEventListener('mousemove', (e) => {
  if (!ws || ws.readyState !== 1) return;
  const p = coords(e);
  ws.send(JSON.stringify({type:'pointer', action:'move', x:p.x, y:p.y}));
});
canvas.addEventListener('wheel', (e) => {
  if (!ws || ws.readyState !== 1) return;
  e.preventDefault();
  ws.send(JSON.stringify({type:'wheel', dx:e.deltaX, dy:e.deltaY}));
}, {passive:false});
canvas.addEventListener('keydown', (e) => {
  if (!ws || ws.readyState !== 1) return;
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'v') return;
  e.preventDefault();
  ws.send(JSON.stringify({type:'key', action:'down', key:e.key}));
});
canvas.addEventListener('keyup', (e) => {
  if (!ws || ws.readyState !== 1) return;
  if (e.key.length > 1) { e.preventDefault(); ws.send(JSON.stringify({type:'key', action:'up', key:e.key})); }
});
window.addEventListener('paste', (e) => {
  if (document.activeElement === document.getElementById('pasteTxt')) return;
  if (!ws || ws.readyState !== 1) return;
  const txt = (e.clipboardData || window.clipboardData).getData('text');
  if (txt) { e.preventDefault(); ws.send(JSON.stringify({type:'text', text:txt})); }
});

loadAccounts();
setInterval(loadAccounts, 4000);
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
async def index_page():
    return INDEX_HTML
