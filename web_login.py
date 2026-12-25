# -*- coding: utf-8 -*-
"""Isolated server-side Camoufox (anti-detect Firefox) interactive login for Gemini Web (3rd lane).
- Zero shared state with AI Studio (ephemeral in-memory browser context; never touches $AGY_ROOT/aistudio).
- Zero Windows Chrome DBSC hardware lock (runs Linux Firefox via account's own SOCKS5 proxy).
- Captures full RFC-6265 Google cookie jar (gemini.google.com OSID + accounts.google.com 730-day LSID + .google.com 1PSID)
  and binds directly into acp-geminiweb on completion.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import secrets
import subprocess
import time
from typing import Any
from urllib.parse import quote, unquote, urlsplit

from studio_provider import LOCALES

log = logging.getLogger("acp-ant.weblogin")
_ROOT_DIR = os.environ.get("AGY_ROOT") or os.path.dirname(os.path.abspath(__file__))
CAMOUFOX_BIN = os.environ.get("ACPANT_CAMOUFOX_BIN") or os.path.join(_ROOT_DIR, "camoufox-bin", "camoufox")
SIGNIN_RE = re.compile(r"accounts\.google\.com/(?:v3/)?signin|ServiceLogin", re.I)
CID_URL_RE = re.compile(r"enterprise\.gemini\.google\.com/cid/([0-9a-fA-F-]{36})")
EMAIL_IN_HTML_RE = re.compile(r"[a-zA-Z0-9._%+-]+@(?:gmail\.com|googlemail\.com)", re.I)
ANY_EMAIL_RE = re.compile(r'"([a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,24})"')


class _LocalSocksRelay:
    """Ephemeral 127.0.0.1 SOCKS5 no-auth listener that forwards to an authenticated upstream SOCKS5 server."""

    def __init__(self, host: str, port: int, username: str, password: str) -> None:
        self.host = host
        self.port = port
        self.username = username.encode("utf-8")
        self.password = password.encode("utf-8")
        self._server: asyncio.AbstractServer | None = None
        self.local_port = 0

    async def start(self) -> str:
        self._server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        self.local_port = self._server.sockets[0].getsockname()[1]
        return f"socks5://127.0.0.1:{self.local_port}"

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


def _parse_proxy(proxy_url: str) -> tuple[dict[str, str] | None, _LocalSocksRelay | None]:
    s = (proxy_url or "").strip()
    if not s:
        return None, None
    s = re.sub(r"^socks5h://", "socks5://", s, flags=re.I)
    u = urlsplit(s)
    if not u.scheme or not u.hostname or not u.port:
        raise ValueError("代理地址格式不正确")
    if u.scheme.lower() == "socks5" and u.username is not None:
        relay = _LocalSocksRelay(u.hostname, u.port, unquote(u.username), unquote(u.password or ""))
        return None, relay
    out: dict[str, str] = {"server": f"{u.scheme}://{u.hostname}:{u.port}"}
    if u.username is not None:
        out["username"] = unquote(u.username)
    if u.password is not None:
        out["password"] = unquote(u.password)
    return out, None


def _probe_exit(proxy_url: str) -> dict[str, str] | None:
    s = re.sub(r"^socks5://", "socks5h://", (proxy_url or "").strip(), flags=re.I)
    cmd = ["curl", "-s", "-m", "18", "https://ipinfo.io/json"] + (["-x", s] if s else [])
    try:
        raw = subprocess.run(cmd, capture_output=True, text=True, timeout=22).stdout or "{}"
        data = json.loads(raw)
        if data.get("ip"):
            return {
                "ip": str(data.get("ip") or ""),
                "country": str(data.get("country") or "US"),
                "timezone": str(data.get("timezone") or "America/Los_Angeles"),
            }
    except Exception:
        pass
    return None


class WebLoginSession:
    def __init__(self, view: str, email: str, proxy: str, exit_info: dict[str, str] | None, kind: str = ""):
        self.view = view
        self.email = email
        self.proxy = proxy
        if kind in ("pro", "enterprise"):
            self.kind = kind
        elif email and not (email.endswith("@gmail.com") or email.endswith("@googlemail.com")):
            self.kind = "enterprise"
        else:
            self.kind = "pro" 
        self.exit_info = exit_info or {"ip": "", "country": "US", "timezone": "America/Los_Angeles"}
        self.state = "starting"     # starting -> waiting -> saving -> done | failed | cancelled
        self.error = ""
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

    async def run(self, web_provider) -> None:
        from camoufox.async_api import AsyncCamoufox

        pw_proxy, relay = _parse_proxy(self.proxy)
        locale = LOCALES.get(self.exit_info.get("country", "US"), "en-US")
        tz = self.exit_info.get("timezone") or "America/Los_Angeles"
        cont = "https%3A%2F%2Fenterprise.gemini.google.com%2F" if self.kind == "enterprise" else "https%3A%2F%2Fgemini.google.com%2Fagent"
        target_url = f"https://accounts.google.com/ServiceLogin?hl=zh-CN&continue={cont}"
        if self.email:
            target_url += "&Email=" + quote(self.email, safe="")
        try:
            if relay is not None:
                local_srv = await relay.start()
                pw_proxy = {"server": local_srv}
            async with AsyncCamoufox(
                executable_path=CAMOUFOX_BIN,
                headless=True,
                os="linux",
                window=(1280, 800),
                proxy=pw_proxy,
                locale=locale,
                i_know_what_im_doing=True,
                config={"timezone": tz},
            ) as browser:
                context = await browser.new_context(
                    viewport={"width": 1280, "height": 800},
                    locale="zh-CN",
                    timezone_id=tz,
                )
                self.context = context
                page = await context.new_page()
                self.page = page
                self.state = "waiting"
                await page.goto(target_url, wait_until="domcontentloaded", timeout=45000)
                # Auto-fill email and advance to password screen if email input is visible
                if self.email:
                    try:
                        inp = page.locator('input[type="email"]')
                        if await inp.count() > 0 and await inp.first.is_visible():
                            cur_val = await inp.first.input_value()
                            if not cur_val.strip():
                                await inp.first.fill(self.email)
                            await page.keyboard.press("Enter")
                    except Exception:
                        pass

                deadline = time.time() + 900  # 15 minutes max interactive login window
                while not self._stop.is_set() and time.time() < deadline:
                    await asyncio.sleep(1.5)
                    cur_url = str(page.url or "")
                    if SIGNIN_RE.search(cur_url):
                        continue
                    cid_m = CID_URL_RE.search(cur_url)
                    is_ent_ready = bool(cid_m)
                    is_pro_ready = cur_url.startswith("https://gemini.google.com/app") or cur_url.startswith("https://gemini.google.com/agent")
                    if not (is_ent_ready or is_pro_ready):
                        continue
                    raw_cookies = await context.cookies()
                    has_sapisid = any(c.get("name") in ("SAPISID", "__Secure-3PAPISID") and c.get("value") for c in raw_cookies)
                    if not has_sapisid:
                        continue
                    try:
                        html = await page.content()
                    except Exception:
                        continue
                    if SIGNIN_RE.search(html[:4000]):
                        continue
                    if is_pro_ready and '"SNlM0e":"' not in html:
                        continue
                    if is_ent_ready:
                        await asyncio.sleep(2.5)
                        raw_cookies = await context.cookies()

                    found_emails = {m.lower() for m in EMAIL_IN_HTML_RE.findall(html)}
                    if not found_emails:
                        for cand_em in ANY_EMAIL_RE.findall(html):
                            cl = cand_em.lower()
                            if not any(cl.endswith(bad) for bad in ("@google.com", "@gstatic.com", "@googleusercontent.com", ".png", ".js", ".svg")):
                                found_emails.add(cl)
                    if self.email and found_emails and self.email.lower() not in found_emails:
                        if all(not e.endswith("@" + self.email.split("@")[-1]) for e in found_emails):
                            self.state = "failed"
                            self.error = f"当前登录的账号（{sorted(found_emails)[0]}）与目标账号 {self.email} 不一致，未覆盖保存"
                            self._stop.set()
                            return
                    actual_email = self.email or (sorted(found_emails)[0] if found_emails else "")
                    det_kind = "enterprise" if is_ent_ready else "pro"
                    det_cid = cid_m.group(1) if cid_m else ""
                    self.state = "saving"
                    out_cookies = []
                    for c in raw_cookies:
                        dom = str(c.get("domain") or "")
                        if "google" not in dom or not c.get("name") or not c.get("value"):
                            continue
                        item: dict[str, Any] = {
                            "name": c["name"],
                            "value": c["value"],
                            "domain": dom,
                            "path": c.get("path") or "/",
                            "secure": bool(c.get("secure", True)),
                            "httpOnly": bool(c.get("httpOnly", False)),
                        }
                        exp = c.get("expires")
                        if isinstance(exp, (int, float)) and exp > 0:
                            item["expirationDate"] = float(exp)
                        out_cookies.append(item)
                    res_bind = await web_provider.bind_cookies(out_cookies, actual_email, self.proxy, kind=det_kind, cid=det_cid)
                    bound_email = str(res_bind.get("email") or actual_email or self.email).strip().lower()
                    if bound_email:
                        try:
                            from pathlib import Path as _P
                            st_dir = _P(_ROOT_DIR) / "carbon-lane3" / "firefox-states"
                            st_dir.mkdir(parents=True, exist_ok=True)
                            safe_fn = re.sub(r"[^a-zA-Z0-9_.@-]", "_", bound_email)
                            await context.storage_state(path=str(st_dir / f"{safe_fn}.json"))
                        except Exception:
                            pass
                    self.email = bound_email or self.email
                    self.state = "done"
                    self._stop.set()
                    return
                if self.state not in ("done", "cancelled", "failed"):
                    self.state = "failed"
                    self.error = "登录等待超时（15 分钟），请重新打开"
        except asyncio.CancelledError:
            self.state = "cancelled"
        except Exception as exc:
            log.warning("Gemini Web browser login failed: %s", exc)
            if self.state not in ("done", "cancelled"):
                self.state = "failed"
                self.error = str(exc)[:220]
        finally:
            self.page = None
            self.context = None
            self._stop.set()
            if relay is not None:
                await relay.close()

    async def handle_input(self, msg: dict) -> None:
        page = self.page
        if page is None or self.state not in ("waiting",):
            return
        async with self._input_lock:
            t = msg.get("type")
            try:
                if t == "pointer":
                    act = msg.get("action")
                    x = float(msg.get("x") or 0)
                    y = float(msg.get("y") or 0)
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


class WebLoginManager:
    def __init__(self) -> None:
        self.sessions: dict[str, WebLoginSession] = {}

    def _gc(self) -> None:
        now = time.time()
        for k, s in list(self.sessions.items()):
            if now - s.started > 1200 and s._stop.is_set():
                self.sessions.pop(k, None)

    async def start(self, email: str, proxy: str, web_provider, kind: str = "") -> dict[str, Any]:
        self._gc()
        email = (email or "").strip().lower()
        active = [s for s in self.sessions.values() if not s._stop.is_set()]
        if len(active) >= 2:
            raise ValueError("当前已有正在进行的网页端浏览器登录窗口，请先完成或关闭它")
        exit_info = None
        if proxy:
            exit_info = await asyncio.to_thread(_probe_exit, proxy)
            if exit_info is None:
                raise ValueError("该账号绑定的代理当前连不上外网，请先检查代理状态")
        view = "gwl-" + secrets.token_urlsafe(18)
        sess = WebLoginSession(view, email, proxy, exit_info, kind=kind)
        self.sessions[view] = sess
        sess._task = asyncio.create_task(sess.run(web_provider))
        return {
            "ok": True,
            "view": view,
            "email": email,
            "exit_ip": (exit_info or {}).get("ip", ""),
            "country": (exit_info or {}).get("country", ""),
            "timezone": (exit_info or {}).get("timezone", ""),
            "used_proxy": bool(proxy),
        }

    def state(self, view: str) -> dict[str, Any]:
        s = self.sessions.get(view)
        if not s:
            raise KeyError(view)
        return {"state": s.state, "error": s.error, "email": s.email}

    async def cancel(self, view: str) -> None:
        s = self.sessions.get(view)
        if not s:
            return
        s.cancel()
        if s._task and not s._task.done():
            s._task.cancel()

    async def relay(self, websocket, view: str) -> None:
        s = self.sessions.get(view)
        if not s:
            await websocket.close(code=4404)
            return

        async def sender() -> None:
            last_status = ""
            while not s._stop.is_set():
                if s.state != last_status:
                    last_status = s.state
                    await websocket.send_text(json.dumps({"type": "status", "status": last_status}))
                page = s.page
                if page is not None and s.state in ("waiting", "saving"):
                    try:
                        jpg = await page.screenshot(type="jpeg", quality=62, timeout=5000)
                        await websocket.send_text(json.dumps({"type": "frame", "width": 1280, "height": 800, "context": "main"}))
                        await websocket.send_bytes(jpg)
                    except Exception:
                        pass
                await asyncio.sleep(0.28)
            if s.state != last_status:
                await websocket.send_text(json.dumps({"type": "status", "status": s.state}))

        async def receiver() -> None:
            while not s._stop.is_set():
                raw = await websocket.receive_text()
                try:
                    msg = json.loads(raw)
                except ValueError:
                    continue
                if isinstance(msg, dict):
                    await s.handle_input(msg)

        send_task = asyncio.create_task(sender())
        recv_task = asyncio.create_task(receiver())
        try:
            await asyncio.wait({send_task, recv_task}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for t in (send_task, recv_task):
                if not t.done():
                    t.cancel()


WEB_LOGIN = WebLoginManager()

