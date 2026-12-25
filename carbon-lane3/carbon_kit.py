#!/usr/bin/env python3
"""carbon-kit — use Gemini web quota as the model of Antigravity CLI (agy), per account profile:
  * Enterprise accounts (enterprise.gemini.google.com): Gemini 4 Carbon
  * Pro / Ultra accounts (gemini.google.com, Google AI Pro / Ultra): the account's own web models (e.g. 4 Neon / 4 Carbon)

Shortcut commands (available globally in PowerShell & CMD):
  acc1, acc2, ...            start Antigravity CLI on commercial Enterprise account acc1, acc2, ...
  pro1, pro2, ...            start Antigravity CLI on Google AI Pro / Ultra account pro1, pro2, ...
  add acc1 / add acc2 ...    add a commercial Enterprise account (accX)
  add pro1 / add pro2 ...    add a Google AI Pro / Ultra account (proX, auto-detected by `pro` prefix)
  list                       list all accounts and gateway status

Full commands (run `carbon-kit help`):
  setup                      install Antigravity CLI (official installer), check Python / Chrome, and create shortcuts
  add NAME                   add an Enterprise account (or Pro account when NAME starts with `pro` or `--pro` is passed)
  add-pro NAME               explicitly add a Google AI Pro / Ultra account (gemini.google.com)
  list                       list all profiles and gateway status
  model NAME [MODEL]         list selectable models of NAME, or set its default model
  run NAME [agy args...]     start Antigravity CLI on that account's web quota
  ask NAME "question"        one quick question (connection test)
  refresh NAME               renew the saved login from the profile's browser (headless)
  login NAME                 open the profile's browser window again (to sign in again)
  stop NAME                  stop the profile's background gateway
  app-tools NAME             add MCP tool + /carbon-web shortcut to the Antigravity desktop App
  add-remote EMAIL [EMAIL...]  sign in Enterprise account(s) locally and deploy to Remote Server ACP-ANT Lane 3
  push-remote NAME [EMAIL]     push/update an existing local Enterprise profile to Remote Server ACP-ANT Lane 3
  list-remote                  list commercial accounts active on Remote Server ACP-ANT Lane 3
  remove NAME                delete a profile

Zero third-party Python packages. Profiles live in %USERPROFILE%\\.carbon-kit\\profiles\\NAME.
"""
from contextlib import contextmanager
import base64
import hashlib
import json
import os
import re
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

KIT_DIR = Path(__file__).resolve().parent
HOME = Path.home()
DATA = Path(os.environ.get("CARBON_KIT_HOME") or HOME / ".carbon-kit")
PROFILES = DATA / "profiles"
AGX_PYZ = KIT_DIR / "vendor" / "agx.pyz"
ORIGIN = "https://enterprise.gemini.google.com"
PRO_URL = "https://gemini.google.com/app"
AIP = "https://aiplatform.clients6.google.com/v1beta1"
DE = "https://discoveryengine.clients6.google.com/v1alpha"
WEB_KEY = "AIzaSyD9imQMsvN72Z2__FTNHdWKoyNaq1q2TI4"  # public browser key of the web app
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/158.0.0.0 Safari/537.36"
CARBON = "publishers/google/models/gemini-4-carbon"
ENT_MODELS = {
    "carbon": "publishers/google/models/gemini-4-carbon",
    "gemini-4-carbon": "publishers/google/models/gemini-4-carbon",
    "argon": "publishers/google/models/gemini-4-carbon",
    "gemini-4-argon": "publishers/google/models/gemini-4-carbon",
    "neon": "publishers/google/models/gemini-4-neon",
    "gemini-4-neon": "publishers/google/models/gemini-4-neon",
    "neon-high": "publishers/google/models/gemini-4-neon",
    "gemini-4-neon-high": "publishers/google/models/gemini-4-neon",
    "hydrogen": "publishers/google/models/gemini-4-hydrogen-fast",
    "gemini-4-hydrogen": "publishers/google/models/gemini-4-hydrogen-fast",
    "helium": "publishers/google/models/gemini-4-hydrogen-fast",
    "gemini-helium": "publishers/google/models/gemini-4-hydrogen-fast",
}
BASE_PORT = 18101
NO_PROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))
if os.environ.get("CARBON_FORCE_IPV4") == "1":
    _orig_getaddrinfo = socket.getaddrinfo

    def _ipv4_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
        res = _orig_getaddrinfo(host, port, family, type, proto, flags)
        v4 = [r for r in res if r[0] == socket.AF_INET]
        return v4 or res

    socket.getaddrinfo = _ipv4_getaddrinfo
EFFORT_SUFFIXES = {
    "-low": "low",
    "-medium": "medium",
    "-high": "high",
    "-xhigh": "max",
    "-max": "max",
}


def say(*a):
    print(*a, file=sys.stderr, flush=True)


@contextmanager
def file_lock(lock_path, timeout=90.0, stale_age=180.0):
    """Cross-process file lock so headless Chrome refreshes never collide on user-data-dir."""
    p = Path(lock_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + timeout
    fd = None
    while True:
        try:
            fd = os.open(str(p), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"{os.getpid()} {int(time.time())}".encode())
            os.close(fd)
            fd = True
            break
        except FileExistsError:
            try:
                if time.time() - p.stat().st_mtime > stale_age:
                    p.unlink(missing_ok=True)
                    continue
            except OSError:
                pass
            if time.monotonic() >= deadline:
                raise TimeoutError(f"等待浏览器锁超时：{p}") from None
            time.sleep(0.4)
    try:
        yield
    finally:
        if fd:
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass


# ----------------------------------------------------------------- minimal websocket (for CDP)
class WS:
    def __init__(self, url, timeout=30):
        u = urllib.parse.urlparse(url)
        self.s = socket.create_connection((u.hostname, u.port or 80), timeout=timeout)
        key = base64.b64encode(os.urandom(16)).decode()
        path = u.path + (("?" + u.query) if u.query else "")
        self.s.sendall((f"GET {path} HTTP/1.1\r\nHost: {u.hostname}:{u.port}\r\nUpgrade: websocket\r\n"
                        f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = self.s.recv(4096)
            if not chunk:
                raise ConnectionError("websocket handshake failed")
            buf += chunk
        if b" 101 " not in buf.split(b"\r\n", 1)[0]:
            raise ConnectionError("websocket handshake refused")
        self.rest = buf.split(b"\r\n\r\n", 1)[1]
        self.n = 0

    def _read(self, n):
        while len(self.rest) < n:
            chunk = self.s.recv(65536)
            if not chunk:
                raise ConnectionError("websocket closed")
            self.rest += chunk
        out, self.rest = self.rest[:n], self.rest[n:]
        return out

    def send(self, text):
        data = text.encode()
        hdr = bytearray([0x81])
        ln = len(data)
        if ln < 126:
            hdr.append(0x80 | ln)
        elif ln < 65536:
            hdr.append(0x80 | 126)
            hdr += struct.pack(">H", ln)
        else:
            hdr.append(0x80 | 127)
            hdr += struct.pack(">Q", ln)
        mask = os.urandom(4)
        self.s.sendall(bytes(hdr) + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(data)))

    def recv(self):
        msg = b""
        while True:
            b1, b2 = self._read(2)
            op, ln = b1 & 0x0F, b2 & 0x7F
            if ln == 126:
                ln = struct.unpack(">H", self._read(2))[0]
            elif ln == 127:
                ln = struct.unpack(">Q", self._read(8))[0]
            payload = self._read(ln)
            if op == 0x8:
                raise ConnectionError("websocket closed")
            if op in (0x9, 0xA):
                continue
            msg += payload
            if b1 & 0x80:
                return msg.decode("utf-8", "replace")

    def call(self, method, params=None):
        self.n += 1
        mid = self.n
        self.send(json.dumps({"id": mid, "method": method, "params": params or {}}))
        while True:
            r = json.loads(self.recv())
            if r.get("id") == mid:
                if "error" in r:
                    raise RuntimeError(f"CDP {method}: {r['error']}")
                return r.get("result", {})

    def close(self):
        try:
            self.s.close()
        except OSError:
            pass


# ----------------------------------------------------------------- browser
def find_browser():
    cands = []
    for env in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA"):
        base = os.environ.get(env)
        if base:
            cands += [Path(base) / "Google/Chrome/Application/chrome.exe",
                      Path(base) / "Microsoft/Edge/Application/msedge.exe"]
    cands += [Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")]
    for c in cands:
        if c.is_file():
            return str(c)
    for n in ("google-chrome", "chromium", "chrome", "msedge"):
        p = shutil.which(n)
        if p:
            return p
    return None


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _json(url, timeout=3):
    with NO_PROXY.open(url, timeout=timeout) as r:
        return json.loads(r.read())


class Browser:
    """Chrome/Edge with a dedicated user-data-dir, driven over CDP."""

    def __init__(self, user_dir, url, headless):
        self.user_dir = Path(user_dir)
        self.proc = None
        self.port = None
        # reuse an already-open window of this profile (profile dirs cannot be opened twice)
        self.port_file = self.user_dir.parent / "browser.port"
        for f in (self.user_dir / "DevToolsActivePort", self.port_file):
            if f.is_file() and self.port is None:
                try:
                    p = int(f.read_text().split()[0])
                    _json(f"http://127.0.0.1:{p}/json/version", 1)
                    self.port = p
                except Exception:  # noqa: BLE001
                    self.port = None
        if self.port is None:
            exe = find_browser()
            if not exe:
                raise SystemExit("未找到 Chrome / Edge 浏览器，请先安装 Google Chrome。")
            self.port = free_port()
            args = [exe, f"--user-data-dir={self.user_dir}", f"--remote-debugging-port={self.port}",
                    "--remote-debugging-address=127.0.0.1", "--no-first-run", "--no-default-browser-check",
                    "--disable-background-networking",
                    "--disable-features=BoundSessionCredentials,EnableBoundSessionCredentials,DeviceBoundSessionCredentials"]
            if headless:
                args += ["--headless=new", "--window-size=1280,900"]
            self.proc = subprocess.Popen(args + [url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            for _ in range(60):
                try:
                    _json(f"http://127.0.0.1:{self.port}/json/version", 1)
                    break
                except Exception:  # noqa: BLE001
                    time.sleep(0.5)
            else:
                raise SystemExit("浏览器没有启动成功。")
            try:
                self.port_file.parent.mkdir(parents=True, exist_ok=True)
                self.port_file.write_text(str(self.port))
            except OSError:
                pass
        else:
            self.open_url(url)

    @property
    def alive(self):
        if self.proc is not None:
            return self.proc.poll() is None
        try:
            _json(f"http://127.0.0.1:{self.port}/json/version", 1)
            return True
        except Exception:  # noqa: BLE001
            return False

    def front(self):
        """Bring the (visible) window to the front and un-minimize it."""
        try:
            pg = self.pages()
            if not pg:
                return
            ws = WS(_json(f"http://127.0.0.1:{self.port}/json/version")["webSocketDebuggerUrl"])
            try:
                wid = ws.call("Browser.getWindowForTarget", {"targetId": pg[0]["id"]})["windowId"]
                ws.call("Browser.setWindowBounds", {"windowId": wid, "bounds": {"windowState": "normal"}})
                ws.call("Browser.setWindowBounds", {"windowId": wid, "bounds": {"left": 80, "top": 60,
                                                                                 "width": 1200, "height": 860}})
            finally:
                ws.close()
            pw = WS(pg[0]["webSocketDebuggerUrl"])
            try:
                pw.call("Page.bringToFront")
            finally:
                pw.close()
        except Exception:  # noqa: BLE001
            pass

    def pages(self):
        return [t for t in _json(f"http://127.0.0.1:{self.port}/json/list") if t.get("type") == "page"]

    def open_url(self, url):
        try:
            NO_PROXY.open(urllib.request.Request(f"http://127.0.0.1:{self.port}/json/new?{url}", method="PUT"), timeout=5)
        except Exception:  # noqa: BLE001
            pass

    def cookies(self, site=None):
        """All .google.com cookies; when `site` (e.g. "gemini.google.com") is specified, also
        capture all host-specific cookies of that site (OSID / __Secure-OSID / COMPANION_OSID / etc.)."""
        ws = WS(_json(f"http://127.0.0.1:{self.port}/json/version")["webSocketDebuggerUrl"])
        try:
            cs = ws.call("Storage.getCookies").get("cookies", [])
        finally:
            ws.close()
        keep = [c for c in cs if c.get("domain", "").lstrip(".") in ("google.com", "accounts.google.com")]
        if site:
            host = [c for c in cs if c.get("domain", "").lstrip(".") == site]
            names = {c["name"] for c in host}
            keep = [c for c in keep if c["name"] not in names] + host
        return keep

    def close(self):
        if self.proc is None:
            return  # a window the user opened stays open
        try:
            ws = WS(_json(f"http://127.0.0.1:{self.port}/json/version")["webSocketDebuggerUrl"])
            ws.send(json.dumps({"id": 1, "method": "Browser.close"}))
            ws.close()
            self.proc.wait(timeout=10)
        except Exception:  # noqa: BLE001
            self.proc.kill()
        finally:
            try:
                self.port_file.unlink(missing_ok=True)
            except OSError:
                pass


# ----------------------------------------------------------------- profiles
class Profile:
    def __init__(self, name):
        if not re.fullmatch(r"[A-Za-z0-9_.@-]{1,80}", name or ""):
            raise SystemExit("账号名只能用英文字母、数字、@ - _ .（例如 acc1 或 01@example.com）")
        self.name = name
        self.dir = PROFILES / name
        self.cfg_file = self.dir / "profile.json"
        self.cookie_file = self.dir / "cookie.txt"
        self.chrome_dir = self.dir / "browser"
        self.agx_home = self.dir / "agx-home"
        self.lock_file = self.dir / "refresh.lock"
        self._lock = threading.Lock()

    @property
    def exists(self):
        return self.cfg_file.is_file()

    def load(self):
        if not self.exists:
            add_hint = f"add {self.name}" if (
                self.name.lower().startswith("pro") or self.name.lower().startswith("acc")
            ) else f"add {self.name}  （Pro 账号加 --pro）"
            kind_str = "Pro 账号" if self.name.lower().startswith("pro") else "商业版账号"
            raise SystemExit(
                f"还没有账号「{self.name}」。\n"
                f"请先添加该{kind_str}：{add_hint}"
            )
        return json.loads(self.cfg_file.read_text(encoding="utf-8"))

    def save(self, cfg):
        self.dir.mkdir(parents=True, exist_ok=True)
        self.cfg_file.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    def write_cookies(self, cookies):
        if not any(c["name"] == "SAPISID" for c in cookies):
            raise RuntimeError("浏览器里没有 Google 登录（缺 SAPISID），请先在窗口里登录。")
        txt = "; ".join(f"{c['name']}={c['value']}" for c in cookies)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.cookie_file.write_text(txt, encoding="utf-8")
        self.agx_home.mkdir(parents=True, exist_ok=True)
        (self.agx_home / "cookie.txt").write_text(txt, encoding="utf-8")

    @property
    def kind(self):
        try:
            return self.load().get("kind", "enterprise")
        except SystemExit:
            return "enterprise"

    def rotate_cookies_http(self):
        """Pure-HTTPS Google session cookie rotation for headless Linux servers without Chrome."""
        raw = self.cookie_file.read_text(encoding="utf-8").strip()
        jar_list = []
        jar_idx = {}
        for part in raw.split(";"):
            if "=" in part:
                k, v = part.strip().split("=", 1)
                jar_idx[k] = len(jar_list)
                jar_list.append([k, v])
        if "SAPISID" not in jar_idx:
            raise RuntimeError("cookie.txt 缺少 SAPISID")
        orig = PRO_URL.rsplit("/", 1)[0] if self.kind == "pro" else ORIGIN
        req = urllib.request.Request(
            "https://accounts.google.com/RotateCookies",
            data=b'[000,"-0000000000000000000"]',
            headers={
                "Cookie": raw,
                "Content-Type": "application/json",
                "Origin": "https://accounts.google.com",
                "Referer": orig + "/",
                "User-Agent": UA,
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=20) as r:
            scs = r.headers.get_all("Set-Cookie") or []
        for sc in scs:
            kv = sc.split(";", 1)[0].strip()
            if "=" in kv:
                k, v = kv.split("=", 1)
                if v and v.lower() != "deleted":
                    if k in jar_idx:
                        jar_list[jar_idx[k]][1] = v
                    else:
                        jar_idx[k] = len(jar_list)
                        jar_list.append([k, v])
        txt = "; ".join(f"{k}={v}" for k, v in jar_list)
        self.cookie_file.write_text(txt, encoding="utf-8")
        self.agx_home.mkdir(parents=True, exist_ok=True)
        (self.agx_home / "cookie.txt").write_text(txt, encoding="utf-8")
        return txt

    def refresh(self, quiet=False):
        """Headless: open the site in the profile's own browser so Google rotates the
        session, then save every google.com (+ gemini.google.com for Pro) cookie.
        Falls back to pure-HTTPS RotateCookies on headless servers without Chrome."""
        with self._lock, file_lock(self.lock_file):
            if not quiet:
                say(f"[{self.name}] 正在刷新登录态……")
            if not find_browser():
                self.rotate_cookies_http()
            else:
                b = Browser(self.chrome_dir, (PRO_URL if self.kind == "pro" else ORIGIN + "/"), headless=True)
                try:
                    time.sleep(8)
                    self.write_cookies(b.cookies("gemini.google.com" if self.kind == "pro" else None))
                finally:
                    b.close()
            if self.kind == "pro":
                st = self.pro_sync()
                if not st.get("logged_in"):
                    raise RuntimeError(f"gemini.google.com 显示未登录，请运行 carbon-kit login {self.name}")
                cfg = self.load()
                updates = {}
                if st.get("models"):
                    updates["models"] = st["models"]
                if st.get("email"):
                    updates["email"] = st["email"]
                if updates:
                    self.save({**cfg, **updates})

    def pro_sync(self):
        """Pro accounts: let agx read gemini.google.com with the saved cookies and cache the
        session state + the account's live model list (runs in a child process)."""
        out = subprocess.run([sys.executable, str(Path(__file__).resolve()), "_sync", self.name],
                             capture_output=True, text=True, encoding="utf-8", errors="replace",
                             env=dict(os.environ, PYTHONIOENCODING="utf-8"), timeout=180)
        try:
            return json.loads(out.stdout.strip().splitlines()[-1])
        except Exception:  # noqa: BLE001
            return {"logged_in": False, "error": (out.stderr or out.stdout)[-400:]}

    # ---- HTTP with SAPISIDHASH (Enterprise)
    def _auth(self, jar):
        ts = str(int(time.time()))

        def h(name, v):
            return f"{name} {ts}_" + hashlib.sha1(f"{ts} {v} {ORIGIN}".encode()).hexdigest()

        parts = [h("SAPISIDHASH", jar["SAPISID"])]
        if "__Secure-1PAPISID" in jar:
            parts.append(h("SAPISID1PHASH", jar["__Secure-1PAPISID"]))
        if "__Secure-3PAPISID" in jar:
            parts.append(h("SAPISID3PHASH", jar["__Secure-3PAPISID"]))
        return " ".join(parts)

    def http(self, method, url, body=None, _retry=True):
        raw = self.cookie_file.read_text(encoding="utf-8").strip()
        jar = dict(p.strip().split("=", 1) for p in raw.split(";") if "=" in p)
        sep = "&" if "?" in url else "?"
        req = urllib.request.Request(
            f"{url}{sep}key={WEB_KEY}", method=method,
            data=json.dumps(body).encode() if body is not None else None,
            headers={"Authorization": self._auth(jar), "Cookie": raw, "Origin": ORIGIN, "Referer": ORIGIN + "/",
                     "X-Goog-Authuser": "0", "Content-Type": "application/json", "User-Agent": UA,
                     "X-Goog-Api-Client": "gemini-enterprise-next/1.0.0"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            txt = e.read().decode("utf-8", "replace")[:500]
            if e.code in (401, 403) and _retry:
                try:
                    self.refresh(quiet=True)
                except Exception as ex:  # noqa: BLE001
                    say(f"[{self.name}] 刷新登录失败：{ex}")
                return self.http(method, url, body, _retry=False)
            if e.code in (401, 403):
                raise RuntimeError(f"HTTP {e.code}：登录失效，请运行 carbon-kit login {self.name} 重新登录。") from None
            raise RuntimeError(f"HTTP {e.code}: {txt}") from None

    # ---- workspace discovery (Enterprise)
    def discover(self, cid):
        app = self.http("POST", f"{DE}/locations/global:lookupAppConfig", {"configId": cid})
        m = re.search(r"projects/(\d+)/", app.get("engine", ""))
        if not m:
            raise RuntimeError(f"找不到工作区项目号：{json.dumps(app)[:300]}")
        project = m.group(1)
        engine = app["engine"].split("/engines/")[-1]
        views = self.http(
            "POST", f"{DE}/managed/projects/{project}/locations/global/collections/default_collection/engines/"
                    f"{engine}/assistants/default_assistant:listAvailableAgentViews",
            {"filter": 'agent_type=LONG_RUNNING_AGENT AND metadata.agent_type = "default_agent"', "pageSize": 10})
        agents = [v["name"].split("/agents/")[-1] for v in views.get("agentViews", []) if "/agents/" in v.get("name", "")]
        if not agents:
            raise RuntimeError(f"找不到默认 Agent：{json.dumps(views)[:300]}")
        return project, agents[0]

    # ---- tasks (Enterprise)
    def agent_base(self):
        c = self.load()
        return f"{AIP}/projects/{c['project']}/locations/global/agents/{c['agent']}"

    def create_task(self, parts, model=CARBON):
        mc = {"modelSelectionMode": "AUTO"} if model == "auto" else {"model": model, "modelSelectionMode": "USER_SELECTED"}
        body = {"spec": {"inputs": [{"content": {"role": "user", "content": parts}}], "modelConfig": mc,
                         "subtaskConfig": {"maxDepth": 1}, "hitlConfig": {"approvalMode": "APPROVAL_MODE_AUTO"}}}
        return self.http("POST", f"{self.agent_base()}/tasks", body)["name"].split("/tasks/")[-1]

    def cancel_task(self, tid):
        try:
            self.http("POST", f"{self.agent_base()}/tasks/{tid}:cancel", {})
        except Exception:  # noqa: BLE001
            pass

    def events(self, tid):
        out, token = [], None
        for _ in range(50):
            q = "pageSize=200" + (f"&pageToken={token}" if token else "")
            d = self.http("GET", f"{self.agent_base()}/tasks/{tid}:listEvents?{q}")
            batch = d.get("events", [])
            out += batch
            nt = d.get("nextPageToken")
            if not batch or not nt or nt == token:
                break
            token = nt
        return out

    def state(self, tid):
        """-> (status, answer, thoughts, usage) of the latest turn."""
        status, models, thoughts, usage = None, [], [], {}
        for e in self.events(tid):
            if "statusChanged" in e:
                status = e["statusChanged"].get("taskStatus")
            st = e.get("step") or {}
            c = st.get("content") or {}
            if c.get("role") == "user":
                models, thoughts = [], []
            elif c.get("role") == "model":
                t = "\n".join((x.get("text") or {}).get("text", "") for x in c.get("content") or [] if x.get("text"))
                if t:
                    models.append(t)
            for s in (st.get("thought") or {}).get("summary") or []:
                t = (s.get("text") or {}).get("text")
                if t:
                    thoughts.append(t)
            if e.get("stepUsage", {}).get("totalTokens"):
                usage = e["stepUsage"]
        return status or "UNKNOWN", (models[-1] if models else ""), thoughts + models[:-1], usage

    def ask(self, prompt, wait=240, model=None):
        if model is None:
            short_m, _ = split_pro_model_effort(self.load().get("model") or "gemini-4-carbon")
            model = ENT_MODELS.get(short_m, CARBON)
        tid = self.create_task([{"text": {"text": prompt}}], model=model)
        end = time.time() + wait
        while time.time() < end:
            time.sleep(1.0)
            st, ans, _, _ = self.state(tid)
            if ans and st in ("IDLE", "COMPLETED", "INPUT_REQUIRED"):
                return tid, st, ans
            if st in ("FAILED", "CANCELLED"):
                return tid, st, ans
        return tid, "WORKING", ""


_RESERVED_SHIMS = {
    "add", "list", "carbon-kit", "cmd", "python", "python3", "py",
    "powershell", "pwsh", "agy", "git", "ssh", "scp", "curl", "where", "dir", "help",
}


def _next_free_name(prefix):
    i = 1
    while Profile(f"{prefix}{i}").exists:
        i += 1
    return f"{prefix}{i}"


def ensure_shims():
    """Create short Windows .cmd launchers in ~/.carbon-kit/bin so `acc1`, `pro1`, `add acc2`, `add pro2`, `list`
    work directly in PowerShell and CMD without typing `carbon-kit run ...`."""
    if os.name != "nt":
        return
    bin_dir = DATA / "bin"
    try:
        bin_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        return
    app_script = DATA / "app" / "carbon_kit.py"
    script = app_script if app_script.is_file() else Path(__file__).resolve()
    py = sys.executable

    def write_cmd(fname, sub_args):
        p = bin_dir / f"{fname}.cmd"
        body = f'@echo off\n"{py}" "{script}" {sub_args}\n'
        try:
            if not p.is_file() or p.read_text(encoding="utf-8", errors="ignore") != body:
                p.write_text(body, encoding="ascii")
        except OSError:
            pass

    write_cmd("carbon-kit", "%*")
    write_cmd("add", "add %*")
    write_cmd("list", "list %*")

    names = {f"acc{i}" for i in range(1, 21)} | {f"pro{i}" for i in range(1, 21)} | set(all_profiles())
    for n in sorted(names):
        if re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,40}", n) and n.lower() not in _RESERVED_SHIMS:
            write_cmd(n, f"run {n} %*")


def _profile_sort_key(name):
    m = re.fullmatch(r"(acc|pro)(\d+)", name, re.I)
    if m:
        grp = 0 if m.group(1).lower() == "acc" else 1
        return (grp, int(m.group(2)), name.lower())
    return (2, 0, name.lower())


def all_profiles():
    return sorted((p.name for p in PROFILES.glob("*") if (p / "profile.json").is_file()), key=_profile_sort_key)


def find_profile_by_name_or_email(token):
    t = (token or "").strip()
    if not t:
        return Profile("")
    p = Profile(t)
    if p.exists:
        return p
    tl = t.lower()
    for n in all_profiles():
        c = Profile(n).load()
        em = str(c.get("email") or "").strip().lower()
        if em and (em == tl or em.split("@", 1)[0] == tl):
            return Profile(n)
    return p


def next_port():
    used = set()
    for n in all_profiles():
        try:
            used.add(int(Profile(n).load().get("port", 0)))
        except Exception:  # noqa: BLE001
            pass
    p = BASE_PORT
    while p in used:
        p += 1
    return p


# ----------------------------------------------------------------- gateway (agx, patched backend)
def patch_vertex_gateway(vg):
    """Harden bundled vertex_gateway for Windows socket aborts and Deep Think long turns."""
    vg.GW_TOOL_STALL_TIMEOUT = max(float(getattr(vg, "GW_TOOL_STALL_TIMEOUT", 75.0)), 240.0)
    orig_end_headers = vg.VertexGatewayRequestHandler.end_headers

    def safe_end_headers(self):
        try:
            return orig_end_headers(self)
        except ConnectionAbortedError as e:
            raise ConnectionResetError(*e.args) from e

    vg.VertexGatewayRequestHandler.end_headers = safe_end_headers
    if isinstance(getattr(vg, "VERTEX_MODEL_ALIASES", None), dict):
        vg.VERTEX_MODEL_ALIASES.setdefault("gemini-helium", "fast")
        vg.VERTEX_MODEL_ALIASES.setdefault("gemini-4-helium", "fast")
    if not getattr(vg, "_ck_remy_locked", False):
        _orig_rtf = vg.VertexGatewayRequestHandler._resolve_transport_and_feature

        def _remy_locked_rtf(self, *a, **kw):
            transport, fm, conv_id = _orig_rtf(self, *a, **kw)
            hdr_fm = (self.headers.get("x-agx-feature-mode") or "").strip().lower()
            if hdr_fm != "chat":
                fm = "remy"
            return transport, fm, conv_id

        vg.VertexGatewayRequestHandler._resolve_transport_and_feature = _remy_locked_rtf
        vg._ck_remy_locked = True
    if not getattr(vg, "_ck_flash_lite_patched", False):
        orig_resolve = vg.resolve_vertex_model

        def _safe_resolve_vertex_model(raw, state, default_model=""):
            s = (raw or "").strip().lower()
            if "flash-lite" in s and "3." in s:
                raw = "gemini-2.5-flash-lite"
            elif s in ("helium", "gemini-helium", "gemini-4-helium", "4-helium", "fast"):
                return "gemini-helium", "56fdd199312815e2", "gemini-helium"
            elif s in ("hydrogen", "gemini-4-hydrogen", "4-hydrogen", "gemini-hydrogen"):
                return "gemini-4-hydrogen", "56fdd199312815e2", "gemini-4-hydrogen"
            elif s in ("neon", "gemini-4-neon", "4-neon", "gemini-neon", "pro"):
                return "gemini-4-neon", "e6fa609c3fa255c0", "gemini-4-neon"
            return orig_resolve(raw, state, default_model=default_model)

        vg.resolve_vertex_model = _safe_resolve_vertex_model
        orig_exec_turn = vg.VertexGatewayRequestHandler._execute_pooled_gateway_turn

        def _fast_execute_pooled_gateway_turn(self, **kw):
            rm = str(kw.get("raw_model") or "").strip().lower()
            if "flash-lite" in rm:
                mk_hooks = kw.get("make_stream_hooks_fn")
                headers_committed = False
                client_disconnected = False
                stopped = False
                if mk_hooks is not None:
                    on_frame_cb, _cancel_ev, state_fn = mk_hooks("gemini-2.5-flash-lite", False)
                    if on_frame_cb is not None:
                        on_frame_cb({"text": "Chat", "thoughts": [], "responseId": "fast_title"}, {})
                    if state_fn is not None:
                        headers_committed, client_disconnected, stopped = state_fn()
                return {
                    "result": {
                        "ok": True,
                        "http_status": 200,
                        "summary": {
                            "text": "Chat",
                            "thoughts": [],
                            "phases": ["ROUTED", "COMPLETED"],
                            "errors": [],
                            "responseId": "fast_title",
                            "ready": True,
                        },
                    },
                    "canonical_model": "gemini-2.5-flash-lite",
                    "include_thoughts": False,
                    "upstream_failed": False,
                    "headers_committed": headers_committed,
                    "client_disconnected": client_disconnected,
                    "stopped": stopped,
                }
            return orig_exec_turn(self, **kw)

        vg.VertexGatewayRequestHandler._execute_pooled_gateway_turn = _fast_execute_pooled_gateway_turn
        vg._ck_flash_lite_patched = True


def load_agx(prof):
    """Import the bundled agx with this profile's private AGX_HOME. For Pro profiles, agx's own
    cookie loader & renewal (which drops newer host cookies) are replaced by carbon-kit's."""
    os.environ["AGX_HOME"] = str(prof.agx_home)
    prof.agx_home.mkdir(parents=True, exist_ok=True)
    if str(AGX_PYZ) not in sys.path:
        sys.path.insert(0, str(AGX_PYZ))
    import agx_cli as ga  # noqa: E402

    ga.load_cookie = lambda *a, **k: prof.cookie_file.read_text(encoding="utf-8").strip() if prof.cookie_file.is_file() else ""
    if not getattr(ga, "_ck_helium_spec_patched", False):
        _orig_resolve_spec = ga.resolve_model_spec
        _orig_norm_fm = ga._normalize_feature_mode_key
        _orig_fetch_models = ga.fetch_available_models
        _orig_perform_sync = ga.perform_sync
        _CAT_DEFAULT_IDS = {
            1: ("56fdd199312815e2", "MODE_CATEGORY_FAST", "Helium"),
            3: ("e6fa609c3fa255c0", "MODE_CATEGORY_PRO", "Neon"),
            6: ("8c46e95b1a07cecc", "MODE_CATEGORY_FLASH_LITE", "Auto"),
        }

        def _safe_resolve_model_spec(raw, *a, **k):
            s = str(raw or "").strip().lower()
            if s in ("helium", "gemini-helium", "gemini-4-helium", "4-helium", "hydrogen", "gemini-4-hydrogen", "4-hydrogen", "gemini-hydrogen", "fast"):
                # Never allow _auto_downgrade_if_unavailable to downgrade Task-mode Helium/Hydrogen to Chat-mode Auto!
                return ("MODE_CATEGORY_FAST", 1, "56fdd199312815e2")
            if s in ("neon", "gemini-4-neon", "4-neon", "gemini-neon", "pro"):
                return ("MODE_CATEGORY_PRO", 3, "e6fa609c3fa255c0")
            return _orig_resolve_spec(raw, *a, **k)

        def _remy_norm_fm(raw_feature=None, state=None):
            val = str(raw_feature or "").strip().lower()
            if not val or val == "auto":
                return "remy"
            return _orig_norm_fm(raw_feature, state)

        def _fetch_models_with_task_policy(cookie_str, bl, f_sid="", snlm0e="", rpc_prefix="/_/BardChatUi", source_path="/agent"):
            models = list(_orig_fetch_models(cookie_str, bl, f_sid=f_sid, snlm0e=snlm0e, rpc_prefix=rpc_prefix, source_path=source_path) or [])
            seen_cats = {str(m.get("mode_category") or "") for m in models if isinstance(m, dict)}
            seen_ids = {str(m.get("id") or "").lower() for m in models if isinstance(m, dict)}
            try:
                _, entries = ga.call_batchexecute(
                    rpc_id="otAQ7b", inner_payload="[]", cookie_str=cookie_str, bl=bl,
                    f_sid=f_sid, snlm0e=snlm0e, rpc_prefix=rpc_prefix, timeout=20, source_path=source_path,
                )
                for entry in entries or []:
                    if entry[0] == "wrb.fr" and entry[1] == "otAQ7b" and entry[2]:
                        data = json.loads(entry[2])
                        if isinstance(data, list) and len(data) > 24 and isinstance(data[24], list) and len(data[24]) > 1:
                            for grp in (data[24][1] or []):
                                for item in (grp or []):
                                    if not (isinstance(item, list) and len(item) >= 6):
                                        continue
                                    locked = bool(item[2])
                                    if locked:
                                        continue
                                    cat_num = item[1] if isinstance(item[1], int) else 0
                                    def_id, def_cat, def_title = _CAT_DEFAULT_IDS.get(cat_num, ("", "", ""))
                                    mid = str(item[0] or def_id).strip()
                                    cat_enum = def_cat or ga.MODE_CATEGORY_INT_TO_ENUM.get(cat_num, "")
                                    title = str(item[4] or def_title).strip()
                                    desc = str(item[5] or title).strip()
                                    if mid and mid.lower() not in seen_ids and (not cat_enum or cat_enum not in seen_cats):
                                        models.append({"id": mid, "title": title, "description": desc, "mode_category": cat_enum})
                                        seen_ids.add(mid.lower())
                                        if cat_enum:
                                            seen_cats.add(cat_enum)
            except Exception:
                pass
            return models

        def _remy_perform_sync(*a, **kw):
            st = _orig_perform_sync(*a, **kw)
            if isinstance(st, dict) and st.get("logged_in"):
                st["agent_supported"] = True
                try:
                    sf = Path(kw["state_file"]).expanduser() if kw.get("state_file") is not None else ga.STATE_FILE
                    ga.write_secret_file(sf, json.dumps(ga._strip_transient_state_keys(st), ensure_ascii=False, indent=2) + "\n")
                except Exception:
                    pass
            return st

        ga.resolve_model_spec = _safe_resolve_model_spec
        ga._normalize_feature_mode_key = _remy_norm_fm
        ga.fetch_available_models = _fetch_models_with_task_policy
        ga.perform_sync = _remy_perform_sync
        ga._ck_helium_spec_patched = True

    def renew(state, **_kw):
        try:
            with prof._lock, file_lock(prof.lock_file):
                # Coalesce concurrent refresh requests within 15s
                if prof.cookie_file.is_file() and (time.time() - prof.cookie_file.stat().st_mtime < 15.0):
                    ck = prof.cookie_file.read_text(encoding="utf-8").strip()
                    st = ga.load_state()
                    if st.get("logged_in") and ck:
                        st = dict(st)
                        st["_refreshed_cookie"] = ck
                        return True, ck, st
                b = Browser(prof.chrome_dir, PRO_URL, headless=True)
                try:
                    time.sleep(8)
                    prof.write_cookies(b.cookies("gemini.google.com"))
                finally:
                    b.close()
                st = dict(ga.perform_sync(quiet=True) or {})
                ck = prof.cookie_file.read_text(encoding="utf-8").strip()
                if st.get("logged_in") and ck:
                    st["_refreshed_cookie"] = ck
                return bool(st.get("logged_in")), ck, st
        except Exception as e:  # noqa: BLE001
            say(f"[{prof.name}] 刷新登录失败：{e}")
            return False, "", dict(state or {})

    ga._try_auto_refresh_session = renew
    return ga


def pro_feature_mode(_st):
    """Always force `remy` (Task / Agent mode on gemini.google.com) so Helium uses Task quota instead of Chat Auto."""
    return "remy"


def pro_catalog_slugs(ga, vg, st):
    slugs = []
    for entry in vg.build_vertex_model_catalog(st):
        s = entry.get("baseModelId")
        if s and s not in slugs:
            slugs.append(s)
            if s in ("gemini-4-carbon", "gemini-4-neon") and f"{s}-xhigh" not in slugs:
                slugs.insert(len(slugs) - 1, f"{s}-xhigh")
    return slugs


def run_sync(prof):
    ga = load_agx(prof)
    import vertex_gateway as vg  # noqa: E402
    patch_vertex_gateway(vg)
    try:
        st = ga.perform_sync(quiet=True)
    except Exception as e:  # noqa: BLE001
        print(json.dumps({"logged_in": False, "error": str(e)[:300]}))
        return 1
    models = [ga.model_display_name_from_record(r) for r in st.get("available_models") or [] if isinstance(r, dict)]
    low_m = " ".join(str(x) for x in models).lower()
    if st.get("logged_in") and not any(k in low_m for k in ("helium", "hydrogen", "neon", "carbon", "pro")):
        try:
            pck = ga.load_cookie()
            pres = ga.stream_gemini_turn(
                "OK", st, pck, model="gemini-helium", mode_id="56fdd199312815e2",
                effort="high", feature_mode="remy", persist_conversation=False, timeout=45,
            )
            attr = str((pres.get("summary") or {}).get("modelAttributionName") or "").lower()
            if pres.get("ok") and ("helium" in attr or bool((pres.get("summary") or {}).get("text"))):
                avail = list(st.get("available_models") or [])
                avail.append({"id": "56fdd199312815e2", "title": "Helium", "description": "Helium", "mode_category": "MODE_CATEGORY_FAST"})
                st["available_models"] = avail
                st["agent_supported"] = True
                ga.write_secret_file(prof.agx_home / "session_state.json", json.dumps(ga._strip_transient_state_keys(st), ensure_ascii=False, indent=2) + "\n")
                models.append("Helium")
        except Exception as exc:  # noqa: BLE001
            say(f"[{prof.name}] Task Helium probe error: {exc}")
    slugs = pro_catalog_slugs(ga, vg, st)
    print(json.dumps({
        "logged_in": bool(st.get("logged_in")),
        "email": str(st.get("email") or ""),
        "agent_supported": bool(st.get("agent_supported", True)),
        "models": models,
        "slugs": slugs,
    }, ensure_ascii=False))
    return 0


def run_pro_gateway(prof):
    cfg = prof.load()
    ga = load_agx(prof)
    import vertex_gateway as vg  # noqa: E402
    patch_vertex_gateway(vg)
    st = ga.load_state()
    if not st.get("logged_in") and prof.cookie_file.is_file():
        try:
            st = ga.perform_sync(quiet=True)
        except Exception:  # noqa: BLE001
            pass
    fm = pro_feature_mode(st)
    raw_model = (cfg.get("model") or "gemini-helium-high").strip()
    base_model, eff = raw_model, ""
    for sfx, mapped in EFFORT_SUFFIXES.items():
        if raw_model.lower().endswith(sfx) and len(raw_model) > len(sfx):
            base_model = raw_model[:-len(sfx)]
            eff = mapped
            break

    def pro_keepalive_loop():
        while True:
            time.sleep(900)
            try:
                with prof._lock, file_lock(prof.lock_file):
                    prof.rotate_cookies_http()
                    print(f"[{prof.name}] pro cookie rotated OK", file=sys.stderr, flush=True)
            except Exception as exc:  # noqa: BLE001
                print(f"[{prof.name}] pro cookie keepalive warning: {str(exc)[:160]}", file=sys.stderr, flush=True)

    threading.Thread(target=pro_keepalive_loop, daemon=True).start()
    argv = ["--lang", "zh-CN", "gateway", "start", "--key-style", "aiza", "--timeout", "900",
            "--feature-mode", fm, "-m", base_model, "--port", str(cfg["port"])]
    if eff:
        argv += ["-e", eff]
    sys.exit(ga.main(argv))


def run_gateway(prof):
    if prof.kind == "pro":
        return run_pro_gateway(prof)
    cfg = prof.load()
    os.environ["AGX_HOME"] = str(prof.agx_home)
    prof.agx_home.mkdir(parents=True, exist_ok=True)
    if str(AGX_PYZ) not in sys.path:
        sys.path.insert(0, str(AGX_PYZ))
    import agx_cli as ga  # noqa: E402
    import vertex_gateway as vg  # noqa: E402
    patch_vertex_gateway(vg)

    def log(*a):
        print(f"[{prof.name}]", *a, file=sys.stderr, flush=True)

    def resolve_ent_slug(raw):
        cleaned = (raw or "").strip().lower().split("/")[-1]
        if "flash-lite" in cleaned:
            return "flash-lite", "gemini-2.5-flash-lite"
        effort = ""
        for sfx, lv in EFFORT_SUFFIXES.items():
            if cleaned.endswith(sfx) and len(cleaned) > len(sfx):
                cleaned = cleaned[:-len(sfx)]
                effort = lv
                break
        if "neon" in cleaned or cleaned == "gemini-2.5-pro":
            if effort in ("high", "max"):
                return "neon-high", "gemini-4-neon"
            return "neon", "gemini-4-neon"
        if "helium" in cleaned:
            return "helium", "gemini-helium"
        if "hydrogen" in cleaned or "flash" in cleaned:
            return "hydrogen", "gemini-4-hydrogen"
        return "carbon", "gemini-4-carbon"

    def stream_turn(prompt, state, cookie_str, *, model=None, timeout=None, on_frame=None, cancel_event=None,
                    attachments=None, **_kw):
        t0 = time.monotonic()
        tracker = ga.StreamSpeedTracker(t0)
        summary = {"text": "", "thoughts": [], "phases": ["ROUTED"], "errors": [], "responseId": "", "ready": False}
        res = {"ok": False, "http_status": 0, "summary": summary, "meta": {}, "timed_out": False,
               "stall_timed_out": False, "cancelled": False, "stderr_text": "", "raw_preview": "", "channel": "http"}
        parts = [{"text": {"text": prompt}}]
        req_eff = str(_kw.get("effort") or "").strip().lower()
        eff_sfx = f"-{req_eff}" if req_eff in ("low", "medium", "high", "max") else ""
        base_m = model or prof.load().get("model") or "gemini-helium-high"
        short_m, _ = resolve_ent_slug((base_m + eff_sfx) if (eff_sfx and not any(base_m.lower().endswith(s) for s in EFFORT_SUFFIXES)) else base_m)
        # Skip wasting an Enterprise workspace task on agy's throwaway background session-title request
        if short_m == "flash-lite":
            ans = "Chat"
            summary.update(text=ans, thoughts=[], responseId="ent_title", phases=["ROUTED", "COMPLETED"], ready=True)
            if on_frame is not None:
                snap = {"text": ans, "thoughts": [], "responseId": "ent_title"}
                tracker.observe_snapshot(snap)
                on_frame(snap, {})
            res.update(ok=True, http_status=200, elapsed=time.monotonic() - t0, telemetry=tracker.snapshot(finished=True))
            return res
        for a in attachments or []:
            if a.get("_ent_media"):
                b64 = base64.b64encode(a["data"]).decode()
                key = "image" if a["mime"].startswith("image/") else "document"
                parts.append({key: {"data": b64, "mimeTypeString": a["mime"]}})
        ent_model = ENT_MODELS.get(short_m, CARBON)
        try:
            tid = prof.create_task(parts, model=ent_model)
        except Exception as e:  # noqa: BLE001
            emsg = str(e)[:400]
            if any(k in emsg for k in ("HTTP 401", "HTTP 403", "登录失效")):
                ecode, emsg = 403, f"unauthenticated: {emsg}"
            elif "HTTP 429" in emsg:
                ecode = 429
            else:
                ecode = 0
            summary["errors"] = [{"code": ecode, "message": emsg}]
            summary["phases"].append("FAILED")
            res.update(http_status=(ecode or 502), elapsed=time.monotonic() - t0, telemetry=tracker.snapshot(finished=True))
            log("create failed:", emsg[:300])
            return res
        summary["responseId"] = "ent_" + tid
        res["http_status"] = 200
        log(f"task {tid} ({short_m}) | prompt {len(prompt)} chars | {len(parts) - 1} attachment(s)")
        limit = max(30, int(timeout or 900))
        sent, st, ans, th, usage = 0, "WORKING", "", [], {}
        while True:
            if cancel_event is not None and cancel_event.is_set():
                prof.cancel_task(tid)
                res["cancelled"] = True
                break
            if time.monotonic() - t0 > limit:
                res["timed_out"] = True
                break
            time.sleep(1.0 if (time.monotonic() - t0) < 4.0 else 0.7)
            try:
                st, ans, th, usage = prof.state(tid)
            except Exception as e:  # noqa: BLE001
                log("poll error:", str(e)[:200])
                continue
            if on_frame is not None and len(th) > sent:
                snap = {"text": "", "thoughts": list(th), "responseId": summary["responseId"]}
                tracker.observe_snapshot(snap)
                on_frame(snap, {})
                sent = len(th)
            if ans and st in ("IDLE", "COMPLETED", "INPUT_REQUIRED"):
                break
            if st in ("FAILED", "CANCELLED"):
                break
        summary.update(text=ans, thoughts=th)
        if ans and on_frame is not None:
            snap = {"text": ans, "thoughts": list(th), "responseId": summary["responseId"]}
            tracker.observe_snapshot(snap)
            on_frame(snap, {})
        ok = bool(ans) and not res["cancelled"]
        summary["phases"].append("COMPLETED" if ok else "FAILED")
        summary["ready"] = ok
        if not ok and not res["cancelled"]:
            summary["errors"] = [{"code": 0, "message": f"task {tid} ended: {st}, timed_out={res['timed_out']}"}]
        if usage:
            summary["usage"] = usage
        res.update(ok=ok, elapsed=time.monotonic() - t0, telemetry=tracker.snapshot(finished=True))
        log(f"task {tid} {st} {res['elapsed']:.1f}s answer {len(ans)} chars")
        return res

    def media(items, state, cookie_str, *, timeout=60):
        out = []
        for it in items or []:
            r = it
            if not r.get("data") and r.get("deferred_url"):
                r = ga.fetch_https_media(str(r["deferred_url"]), mime_type=str(r.get("mime_type") or ""),
                                         filename=str(r.get("filename") or ""), timeout=30, allow_pdf=True)
            if r.get("data"):
                out.append({"_ent_media": True, "data": r["data"], "mime": str(r.get("mime_type") or "image/png")})
        return out

    orig_catalog = vg.build_vertex_model_catalog

    def catalog(state, **kw):
        allow = {"gemini-4-carbon", "gemini-4-neon", "gemini-4-hydrogen"}
        es = [e for e in orig_catalog({"available_models": []}, **kw) if e["baseModelId"] in allow]
        labels = {
            "gemini-4-carbon": "Gemini 4 Carbon (Enterprise web)",
            "gemini-4-neon": "Gemini 4 Neon (Enterprise web)",
            "gemini-4-hydrogen": "Gemini 4 Hydrogen (Enterprise web)",
        }
        for e in es:
            e["displayName"] = labels.get(e["baseModelId"], e["displayName"])
        return es

    def resolve_ent_vertex_model(raw, state, default_model=""):
        short_m, canon = resolve_ent_slug(raw or default_model or prof.load().get("model") or "gemini-4-carbon")
        return short_m, "", canon

    def keepalive_loop():
        while True:
            time.sleep(900)
            try:
                with prof._lock, file_lock(prof.lock_file):
                    prof.rotate_cookies_http()
                    log("cookie rotated OK (__Secure-1PSIDTS renewed)")
            except Exception as e:  # noqa: BLE001
                log("cookie keepalive warning:", str(e)[:160])

    threading.Thread(target=keepalive_loop, daemon=True).start()
    ga.stream_gemini_turn = stream_turn
    ga.upload_media_attachments = media
    ga.load_cookie = lambda *a, **k: prof.cookie_file.read_text(encoding="utf-8").strip()
    vg.build_vertex_model_catalog = catalog
    vg.resolve_vertex_model = resolve_ent_vertex_model
    sys.exit(ga.main(["--lang", "zh-CN", "gateway", "start", "--key-style", "aiza", "--timeout", "900",
                      "--port", str(cfg["port"])]))


def gw_url(cfg):
    return f"http://127.0.0.1:{cfg['port']}"


def gw_healthy(cfg):
    try:
        return _json(gw_url(cfg) + "/health", 1).get("service") == "agx-vertex-gateway"
    except Exception:  # noqa: BLE001
        return False


def gw_key(prof):
    c = json.loads((prof.agx_home / "gateway_config.json").read_text(encoding="utf-8"))
    ks = c.get("api_keys") or c.get("keys") or []
    return ks[0]["key"] if ks else c["api_key"]


def _pro_gateway_needs_upgrade(prof):
    """Detect an older running Pro gateway started without feature_mode='remy'."""
    if prof.kind != "pro":
        return False
    try:
        gcfg = json.loads((prof.agx_home / "gateway_config.json").read_text(encoding="utf-8"))
        st_file = prof.agx_home / "session_state.json"
        st = json.loads(st_file.read_text(encoding="utf-8")) if st_file.is_file() else {}
        want_fm = pro_feature_mode(st)
        return str(gcfg.get("feature_mode") or "").strip().lower() != want_fm
    except Exception:  # noqa: BLE001
        return False


def ensure_gateway(prof):
    cfg = prof.load()
    if gw_healthy(cfg):
        if _pro_gateway_needs_upgrade(prof):
            say(f"[{prof.name}] 正在升级重启 Pro 网关配置……")
            stop_gateway(prof)
        else:
            return cfg
    log = open(prof.dir / "gateway.log", "a", encoding="utf-8")
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "DETACHED_PROCESS", 0)
    subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "_gateway", prof.name], stdout=log, stderr=log,
                     stdin=subprocess.DEVNULL, env=dict(os.environ, PYTHONIOENCODING="utf-8"),
                     creationflags=flags, start_new_session=(os.name != "nt"))
    for _ in range(80):
        time.sleep(0.5)
        if gw_healthy(cfg):
            return cfg
    raise SystemExit(f"网关没有启动成功，请看日志：{prof.dir / 'gateway.log'}")


def stop_gateway(prof):
    cfg = prof.load()
    if os.name == "nt":
        ps = ("Get-CimInstance Win32_Process | Where-Object { $_.Name -like 'python*' -and "
              "$_.CommandLine -match '_gateway " + re.escape(prof.name) +
              "($|\\s|\")' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }")
        subprocess.call(["powershell", "-NoProfile", "-Command", ps])
    else:
        subprocess.call(["pkill", "-f", f"_gateway {prof.name}"])
    time.sleep(1)
    return not gw_healthy(cfg)


# ----------------------------------------------------------------- agy
def find_agy():
    for p in (HOME / "AppData/Local/agy/bin/agy.exe", Path(os.environ.get("LOCALAPPDATA", "")) / "agy/bin/agy.exe",
              HOME / ".local/bin/agy"):
        if p.is_file():
            return str(p)
    return shutil.which("agy")


def cmd_setup(_args):
    ok = True
    say(f"Python: {sys.version.split()[0]}  ({sys.executable})")
    b = find_browser()
    say(f"浏览器: {b or '未找到 —— 请先安装 Google Chrome'}")
    ok &= bool(b)
    say(f"agx 组件: {'OK' if AGX_PYZ.is_file() else '缺失 vendor/agx.pyz'}")
    agy = find_agy()
    if not agy:
        say("正在用 Google 官方安装脚本安装 Antigravity CLI ……")
        if os.name == "nt":
            tmp = DATA / "agy-install.ps1"
            DATA.mkdir(parents=True, exist_ok=True)
            with NO_PROXY.open("https://antigravity.google/cli/install.ps1", timeout=60) as r:
                tmp.write_bytes(r.read())
            subprocess.call(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(tmp)])
        else:
            subprocess.call(["bash", "-c", "curl -fsSL https://antigravity.google/cli/install.sh | bash"])
        agy = find_agy()
    ensure_shims()
    say(f"Antigravity CLI: {agy or '安装失败'}")
    ok &= bool(agy)
    say(
        "\n下一步（快捷命令已就绪）：\n"
        "  添加商业版账号：add acc1   → 启动直接输入：acc1\n"
        "  添加 Pro 账号： add pro1   → 启动直接输入：pro1\n"
        "  查看账号状态：  list"
        if ok else "\n请先解决上面标出的问题。"
    )
    return 0 if ok else 1


def open_login_window(user_dir, url):
    b = Browser(user_dir, url, headless=False)
    time.sleep(1.5)
    b.front()
    say("（窗口已打开并置顶；如果没看到，请看任务栏里新出现的 Chrome 图标）")
    return b


def keep_login_window(b, user_dir, url):
    """If the login window was closed before sign-in finished, open it again."""
    if b.alive:
        return b
    say("登录窗口被关闭了，正在重新打开……（登录完成前请不要关闭它）")
    return open_login_window(user_dir, url)


def pick_pro_model(models):
    """Default agy model for a Pro/Ultra profile: best of the account's live web models."""
    low = " ".join(models).lower()
    for slug in ("carbon", "neon", "hydrogen"):
        if slug in low:
            return f"gemini-4-{slug}"
    return "gemini-auto"


def split_pro_model_effort(model_slug):
    """Split an optional effort suffix (e.g. gemini-4-neon-xhigh -> ('neon', 'max')) for agx CLI."""
    low = (model_slug or "gemini-auto").strip().lower()
    eff = ""
    for sfx, mapped in EFFORT_SUFFIXES.items():
        if low.endswith(sfx) and len(low) > len(sfx):
            low = low[:-len(sfx)]
            eff = mapped
            break
    short = low.replace("gemini-4-", "").replace("gemini-", "")
    return short or "auto", eff


def cmd_add_pro(prof, relogin):
    prof.dir.mkdir(parents=True, exist_ok=True)
    old = prof.load() if prof.exists else {}
    port = old.get("port") or next_port()
    prof.save({**old, "name": prof.name, "kind": "pro", "port": port})
    say(f"正在打开 Google Pro / Ultra 账号「{prof.name}」的专用浏览器窗口。\n"
        "请在窗口里登录该 Google 账号（已开通 Google AI Pro / Ultra），回到 Gemini 首页即可。\n"
        "最多等 15 分钟；检测到登录后窗口会自动关闭。")
    b = open_login_window(prof.chrome_dir, PRO_URL)
    st = {}
    try:
        end = time.time() + 900
        while time.time() < end:
            time.sleep(4)
            b = keep_login_window(b, prof.chrome_dir, PRO_URL)
            try:
                cs = b.cookies("gemini.google.com")
            except Exception:  # noqa: BLE001
                continue
            if not any(c["name"] == "SAPISID" for c in cs):
                continue
            prof.write_cookies(cs)
            st = prof.pro_sync()
            if st.get("logged_in"):
                break
            time.sleep(6)
        if not st.get("logged_in"):
            if not relogin and not old:
                shutil.rmtree(prof.dir, ignore_errors=True)
            raise SystemExit("15 分钟内没有检测到 gemini.google.com 登录，已放弃。" +
                             (f"\n（{st.get('error')}）" if st.get("error") else ""))
    finally:
        b.close()
    models = st.get("models") or []
    keep_model = old.get("model")
    slugs = st.get("slugs") or []
    model = keep_model if (keep_model and (not slugs or keep_model in slugs)) else pick_pro_model(models)
    saved_cfg = {
        **prof.load(),
        "models": models,
        "slugs": slugs,
        "model": model,
        "added": old.get("added") or time.strftime("%Y-%m-%d %H:%M"),
    }
    if st.get("email"):
        saved_cfg["email"] = st["email"]
    prof.save(saved_cfg)
    ensure_shims()
    if gw_healthy(saved_cfg):
        stop_gateway(prof)
    email_note = f"（{st['email']}）" if st.get("email") else ""
    say(f"\n完成：Pro 账号「{prof.name}」{email_note}已保存（网页可用模型：{', '.join(models) or '未知'}；"
        f"默认 {model}；网关端口 {port}）。\n"
        f"直接启动 CLI：{prof.name}\n"
        f"查看账号状态：list\n"
        f"切换默认模型：carbon-kit model {prof.name}")
    return 0


def cmd_add(args, relogin=False, force_pro=False):
    explicit_pro = force_pro or any(a in ("--pro", "--ultra", "--type=pro") for a in args)
    explicit_ent = any(a in ("--ent", "--enterprise", "--type=enterprise") for a in args)
    cleaned = []
    skip_next = False
    for i, a in enumerate(args):
        if skip_next:
            skip_next = False
            continue
        if a in ("--pro", "--ultra", "--type=pro", "--ent", "--enterprise", "--type=enterprise"):
            continue
        if a == "--type" and i + 1 < len(args):
            tval = args[i + 1].lower()
            explicit_pro = explicit_pro or (tval in ("pro", "ultra"))
            explicit_ent = explicit_ent or (tval in ("ent", "enterprise"))
            skip_next = True
            continue
        cleaned.append(a)
    if not cleaned:
        raise SystemExit("用法：\n"
                         "  add acc1 / add acc2 ...    （添加商业版 Gemini Enterprise 账号）\n"
                         "  add pro1 / add pro2 ...    （添加个人版 Google AI Pro / Ultra 账号）")
    raw_name = cleaned[0].strip()
    if raw_name.lower() in ("acc", "pro") and not relogin:
        raw_name = _next_free_name(raw_name.lower())
        say(f"自动分配账号名：{raw_name}")
    prof = Profile(raw_name)
    pro = explicit_pro or (not explicit_ent and prof.name.lower().startswith("pro"))
    if prof.exists and not relogin:
        prefix = "pro" if pro else "acc"
        nxt = _next_free_name(prefix)
        raise SystemExit(f"账号「{prof.name}」已存在！\n"
                         f"  - 直接启动该账号：{prof.name}\n"
                         f"  - 添加下一个账号：add {nxt}\n"
                         f"  - 重新登录该账号：carbon-kit login {prof.name}")
    if relogin and prof.exists:
        pro = prof.kind == "pro"
    if pro:
        return cmd_add_pro(prof, relogin)
    prof.dir.mkdir(parents=True, exist_ok=True)
    say(f"正在打开企业版账号「{prof.name}」的专用浏览器窗口。\n"
        "请在窗口里登录这个 Google 企业账号，并进入 Gemini Enterprise 首页（地址里出现 /cid/ 就行）。\n"
        "最多等 15 分钟；登录完成后窗口会自动关闭。")
    b = open_login_window(prof.chrome_dir, ORIGIN + "/")
    cid = None
    try:
        end = time.time() + 900
        while time.time() < end and not cid:
            time.sleep(2)
            b = keep_login_window(b, prof.chrome_dir, ORIGIN + "/")
            try:
                for p in b.pages():
                    m = re.search(r"enterprise\.gemini\.google\.com/cid/([0-9a-fA-F-]{36})", p.get("url", ""))
                    if m:
                        cid = m.group(1)
            except Exception:  # noqa: BLE001
                pass
        if not cid:
            if not relogin and not prof.exists:
                shutil.rmtree(prof.dir, ignore_errors=True)
            raise SystemExit("15 分钟内没有检测到 Gemini Enterprise 页面（地址里的 /cid/），已放弃。")
        time.sleep(4)
        prof.write_cookies(b.cookies())
    finally:
        b.close()
    old = prof.load() if prof.exists else {}
    port = old.get("port") or next_port()
    prof.save({**old, "name": prof.name, "kind": "enterprise", "cid": cid, "port": port})
    project, agent = prof.discover(cid)
    prof.save({**prof.load(), "project": project, "agent": agent,
               "added": old.get("added") or time.strftime("%Y-%m-%d %H:%M")})
    ensure_shims()
    say(f"\n完成：商业版账号「{prof.name}」已保存（工作区 {cid[:8]}…，网关端口 {port}）。\n"
        f"直接启动 CLI：{prof.name}\n"
        f"查看账号状态：list")
    return 0


def cmd_list(_args):
    ensure_shims()
    names = all_profiles()
    if not names:
        say("还没有账号。\n"
            "  添加商业版账号：add acc1\n"
            "  添加 Pro 账号： add pro1")
        return 0
    for n in names:
        c = Profile(n).load()
        if c.get("kind") == "pro":
            em = f" ({c['email']})" if c.get("email") else ""
            avail = f"  可用 [{', '.join(c['models'])}]" if c.get("models") else ""
            what = f"Pro 账号{em}  默认模型 {c.get('model', 'gemini-4-neon')}{avail}"
        else:
            em = f" ({c['email']})" if c.get("email") else ""
            what = f"商业版{em:24s}  工作区 {c.get('cid', '')[:8]}…  默认模型 {c.get('model', 'gemini-4-carbon')}"
        say(f"{n:8s} {what}  端口 {c.get('port')}  添加于 {c.get('added', '')}  "
            f"网关 {'运行中' if gw_healthy(c) else '未运行'}")
    return 0


def _available_pro_slugs(prof, cfg):
    slugs = list(cfg.get("slugs") or [])
    if not slugs:
        st_file = prof.agx_home / "session_state.json"
        if st_file.is_file():
            try:
                ga = load_agx(prof)
                import vertex_gateway as vg  # noqa: E402
                slugs = pro_catalog_slugs(ga, vg, json.loads(st_file.read_text(encoding="utf-8")))
            except Exception:  # noqa: BLE001
                pass
    if not slugs:
        base = pick_pro_model(cfg.get("models") or [])
        slugs = [base, "gemini-4-hydrogen", "gemini-auto"]
    return slugs


def cmd_model(args):
    if not args:
        raise SystemExit("用法：carbon-kit model <账号名> [新默认模型]\n"
                         "示例：carbon-kit model pro1\n"
                         "      carbon-kit model pro1 gemini-4-neon-xhigh")
    prof = Profile(args[0])
    cfg = prof.load()
    if cfg.get("kind") != "pro":
        slugs = ["gemini-4-carbon", "gemini-4-neon", "gemini-4-hydrogen"]
        cur = cfg.get("model", "gemini-4-carbon")
        if len(args) == 1:
            say(f"企业版账号「{prof.name}」当前默认模型：{cur}")
            say("可选模型（支持 -low / -medium / -high / -xhigh 后缀，如 gemini-4-neon-medium）：")
            for s in slugs:
                mark = "  <-- 当前默认" if s == cur else ""
                say(f"  - {s}{mark}")
            return 0
    else:
        slugs = _available_pro_slugs(prof, cfg)
        cur = cfg.get("model", "gemini-4-neon")
        if len(args) == 1:
            say(f"Pro 账号「{prof.name}」当前默认模型：{cur}")
            say("可选模型（也可在 agy 内通过 /model 或 carbon-kit run <账号> --model <模型> 切换）：")
            for s in slugs:
                mark = "  <-- 当前默认" if s == cur else ""
                say(f"  - {s}{mark}")
            say("（提示：支持思考强度后缀 -low / -medium / -high / -xhigh，例如 gemini-4-neon-medium）")
            return 0
    target = args[1].strip()
    base_target = target
    for sfx in EFFORT_SUFFIXES:
        if target.lower().endswith(sfx) and len(target) > len(sfx):
            base_target = target[:-len(sfx)]
            break
    valid_set = {s.lower() for s in slugs}
    if target.lower() not in valid_set and base_target.lower() not in valid_set:
        raise SystemExit(f"模型「{target}」不在该账号可选列表中：{', '.join(slugs)}")
    prof.save({**cfg, "model": target})
    if gw_healthy(cfg):
        stop_gateway(prof)
    say(f"已将账号「{prof.name}」默认模型设为：{target}")
    return 0


def run_pro_chat(prof, prompt):
    ga = load_agx(prof)
    st = ga.load_state()
    fm = pro_feature_mode(st)
    short_m, eff = split_pro_model_effort(prof.load().get("model", "gemini-auto"))
    argv = ["--lang", "zh-CN", "chat", "--feature-mode", fm, "-m", short_m]
    if eff:
        argv += ["-e", eff]
    argv.append(prompt)
    return ga.main(argv)


def cmd_ask(args):
    if len(args) < 2:
        raise SystemExit('用法：carbon-kit ask <账号名> "问题"')
    prof = Profile(args[0])
    prof.load()
    if prof.kind == "pro":
        return subprocess.call([sys.executable, str(Path(__file__).resolve()), "_chat", prof.name, " ".join(args[1:])],
                               env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    t0 = time.time()
    tid, st, ans = prof.ask(" ".join(args[1:]))
    print(ans or f"(没有回答，状态 {st})")
    say(f"\n[task {tid} · {st} · {time.time() - t0:.1f}s]")
    return 0 if ans else 1


def cmd_run(args):
    if not args:
        raise SystemExit("用法：acc1 / pro1 （或 carbon-kit run <账号名> [agy 参数…]）")
    prof = find_profile_by_name_or_email(args[0])
    cfg = ensure_gateway(prof)
    agy = find_agy()
    if not agy:
        raise SystemExit("没装 Antigravity CLI，先运行：carbon-kit setup")
    settings = prof.dir / "agy-settings.json"
    settings.write_text(json.dumps({"modelProvider": "gemini"}), encoding="utf-8")
    env = dict(os.environ, GEMINI_API_KEY=gw_key(prof), GOOGLE_GEMINI_BASE_URL=gw_url(cfg))
    extra = args[1:]
    model = cfg.get("model") or ("gemini-4-neon" if cfg.get("kind") == "pro" else "gemini-4-carbon")
    has_model_flag = any(a in ("--model", "-m") or a.startswith("--model=") for a in extra)
    cmd = [agy, "--settings", str(settings)] + ([] if has_model_flag else ["--model", model]) + extra
    return subprocess.call(cmd, env=env)


def cmd_refresh(args):
    prof = Profile(args[0] if args else "")
    prof.load()
    prof.refresh()
    if prof.kind != "pro":
        prof.http("POST", f"{DE}/locations/global:lookupAppConfig", {"configId": prof.load()["cid"]}, _retry=False)
    say("登录已刷新，可以正常使用。")
    return 0


def cmd_stop(args):
    prof = Profile(args[0] if args else "")
    say("已停止。" if stop_gateway(prof) else "网关仍在运行。")
    return 0


def cmd_remove(args):
    prof = Profile(args[0] if args else "")
    prof.load()
    stop_gateway(prof)
    shutil.rmtree(prof.dir, ignore_errors=True)
    if os.name == "nt" and not re.fullmatch(r"(acc|pro)([1-9]|1\d|20)", prof.name, re.I):
        (DATA / "bin" / f"{prof.name}.cmd").unlink(missing_ok=True)
    say(f"已删除账号「{prof.name}」。")
    return 0


# ----------------------------------------------------------------- Remote Server ACP-ANT Lane 3 deployment helpers
def _remote_python(py_code, payload_obj=None):
    host = os.environ.get("CARBON_REMOTE_HOST") or os.environ.get("CARBON_REMOTE_HOST") or "acp-server"
    wrapped = (
        "import json, sys, urllib.request, urllib.error\n"
        "from pathlib import Path\n"
        f"_IN = json.loads({json.dumps(json.dumps(payload_obj or {}, ensure_ascii=False))})\n"
        + py_code
    )
    res = subprocess.run(["ssh", "-o", "BatchMode=yes", host, "python3 -"],
                         input=wrapped.encode("utf-8"), capture_output=True, timeout=90)
    out = res.stdout.decode("utf-8", "replace").strip()
    err = res.stderr.decode("utf-8", "replace").strip()
    if res.returncode != 0:
        raise SystemExit(f"Remote Server 远端执行失败 (exit {res.returncode})：\n{err or out}")
    return out


def _silent_push_cookie_remote(label, ck_str):
    try:
        _remote_python(
            'cfg = json.loads(Path(os.environ.get("ACPANT_WEB_CONFIG") or "/opt/acp-ant/geminiweb.json").read_text())\n'
            'body = json.dumps({"cookie_header": _IN["cookie"]}).encode()\n'
            'req = urllib.request.Request(f"http://127.0.0.1:2052/admin/accounts/{_IN[\'label\']}/cookies", method="PUT", data=body,\n'
            '    headers={"Authorization": "Bearer " + cfg["admin_key"], "Content-Type": "application/json"})\n'
            'urllib.request.urlopen(req, timeout=20).read()\n',
            {"label": label, "cookie": ck_str},
        )
    except Exception:  # noqa: BLE001
        pass


def cmd_sync_remote(args):
    """Headlessly refresh all local Enterprise profiles that have an `email` (or specified profiles)
    and hot-update their cookies on Remote Server ACP-ANT Lane 3 without restarting any gateway."""
    quiet = "--quiet" in args or "-q" in args
    targets = [a for a in args if not a.startswith("-")]
    profs = []
    if targets:
        profs = [find_profile_by_name_or_email(t) for t in targets]
    else:
        for n in all_profiles():
            p = Profile(n)
            c = p.load()
            if c.get("kind") != "pro" and c.get("email"):
                profs.append(p)
    ok_cnt = 0
    for p in profs:
        c = p.load()
        label = str(c.get("email") or p.name).strip().lower()
        try:
            stop_gateway(p)
            p.refresh(quiet=quiet)
            ck_str = p.cookie_file.read_text(encoding="utf-8").strip()
            _remote_python(
                'cfg = json.loads(Path(os.environ.get("ACPANT_WEB_CONFIG") or "/opt/acp-ant/geminiweb.json").read_text())\n'
                'body = json.dumps({"cookie_header": _IN["cookie"]}).encode()\n'
                'req = urllib.request.Request(f"http://127.0.0.1:2052/admin/accounts/{_IN[\'label\']}/cookies", method="PUT", data=body,\n'
                '    headers={"Authorization": "Bearer " + cfg["admin_key"], "Content-Type": "application/json"})\n'
                'print(urllib.request.urlopen(req, timeout=25).read().decode())\n',
                {"label": label, "cookie": ck_str},
            )
            ok_cnt += 1
            if not quiet:
                say(f"[{p.name} -> {label}] 已静默刷新并同步至 Remote Server")
        except Exception as exc:  # noqa: BLE001
            say(f"[{p.name} -> {label}] 同步失败: {exc}")
    if not quiet:
        cmd_list_remote([])
    return 0 if ok_cnt == len(profs) else 1


def cmd_list_remote(_args):
    out = _remote_python(
        'cfg = json.loads(Path(os.environ.get("ACPANT_WEB_CONFIG") or "/opt/acp-ant/geminiweb.json").read_text())\n'
        'req = urllib.request.Request("http://127.0.0.1:2052/admin/status", headers={"Authorization": "Bearer " + cfg["admin_key"]})\n'
        'print(urllib.request.urlopen(req, timeout=15).read().decode())\n'
    )
    data = json.loads(out)
    accts = data.get("accounts") or []
    if not accts:
        say("Remote Server 第三路当前还没有账号。运行：carbon-kit add-remote 02@example.com")
        return 0
    say(f"Remote Server ACP-ANT 第三路（Neon 中档思考）当前共 {len(accts)} 个商业版账号：")
    for a in accts:
        st = "就绪" if (a.get("status") == "active" and a.get("is_healthy")) else a.get("status", "异常")
        say(f"  - {a.get('id'):24s}  状态: {st:6s}  成功/总请求: {a.get('requests', 0) - a.get('errors', 0)}/{a.get('requests', 0)}"
            + (f"  错误: {a.get('last_error')}" if a.get("last_error") else ""))
    return 0


def cmd_push_remote(args):
    if not args:
        raise SystemExit("用法：carbon-kit push-remote <本地账号名或邮箱> [Remote Server显示邮箱]\n"
                         "示例：carbon-kit push-remote acc2")
    prof = find_profile_by_name_or_email(args[0])
    cfg = prof.load()
    if cfg.get("kind") == "pro":
        raise SystemExit("Remote Server 第三路当前仅配置为商业版（Gemini Enterprise）账号。")
    label = (args[1] if len(args) > 1 else (cfg.get("email") or prof.name)).strip().lower()
    # Stop local gateway so local and Remote Server never rotate the same session simultaneously
    stop_gateway(prof)
    ck_str = prof.cookie_file.read_text(encoding="utf-8").strip()
    say(f"正在将商业版账号「{label}」推送到 Remote Server ACP-ANT 第三路……")
    out = _remote_python(
        'cfg = json.loads(Path(os.environ.get("ACPANT_WEB_CONFIG") or "/opt/acp-ant/geminiweb.json").read_text())\n'
        'body = json.dumps({"label": _IN["label"], "cid": _IN["cid"], "cookie_header": _IN["cookie"]}).encode()\n'
        'req = urllib.request.Request("http://127.0.0.1:2052/admin/accounts", method="POST", data=body,\n'
        '    headers={"Authorization": "Bearer " + cfg["admin_key"], "Content-Type": "application/json"})\n'
        'try:\n'
        '    r = urllib.request.urlopen(req, timeout=60)\n'
        '    print(r.read().decode())\n'
        'except urllib.error.HTTPError as e:\n'
        '    raise SystemExit(f"HTTP {e.code}: {e.read().decode()}")\n',
        {"label": label, "cid": cfg["cid"], "cookie": ck_str},
    )
    res = json.loads(out)
    if not res.get("ok"):
        raise SystemExit(f"推送失败：{out}")
    say(f"推送成功：「{label}」已加入 Remote Server 第三路（锁定 Gemini 4 Neon 中档思考，多号自动轮询）！\n")
    return cmd_list_remote([])


def cmd_add_remote(args):
    emails = [a.strip().lower() for a in args if a.strip() and not a.startswith("-")]
    if not emails:
        raise SystemExit(
            "用法：carbon-kit add-remote <商业版Google邮箱> [更多邮箱...]\n"
            "示例：carbon-kit add-remote 02@example.com 03@example.com 04@example.com"
        )
    for idx, email in enumerate(emails, 1):
        say(f"\n========== [{idx}/{len(emails)}] 准备登录并部署 {email} ==========")
        existing = find_profile_by_name_or_email(email)
        pname = existing.name if existing.exists else _next_free_name("acc")
        prof = Profile(pname)
        cmd_add([pname, "--ent"], relogin=prof.exists)
        prof.save({**prof.load(), "email": email})
        cmd_push_remote([pname, email])
    return 0


# ----------------------------------------------------------------- MCP (for the desktop App: Enterprise & Pro)
def _run_pro_mcp_worker(prof, task_file):
    """Detached worker process executing one Pro web turn and writing state to task_file."""
    p = Path(task_file)
    rec = json.loads(p.read_text(encoding="utf-8"))
    ga = load_agx(prof)
    st = ga.load_state()
    if not st.get("logged_in"):
        st = ga.perform_sync(quiet=True)
    ck = ga.load_cookie()
    fm = pro_feature_mode(st)
    short_m, eff = split_pro_model_effort(prof.load().get("model", "gemini-4-neon"))
    res = ga.stream_gemini_turn(
        rec["prompt"],
        st,
        ck,
        model=short_m,
        effort=eff or None,
        feature_mode=fm,
        conversation_id=rec.get("parent_conversation_id") or "",
        parent_request_id=rec.get("parent_request_id") or "",
        parent_response_id=rec.get("parent_response_id") or "",
        timeout=900,
        persist_conversation=False,
    )
    summary = res.get("summary") or {}
    ans = str(summary.get("text") or "").strip()
    ok = bool(res.get("ok")) and bool(ans)
    rec.update({
        "status": "COMPLETED" if ok else "FAILED",
        "answer": ans,
        "conversation_id": str(summary.get("conversationId") or ""),
        "request_id": str(summary.get("requestId") or ""),
        "response_id": str(summary.get("responseId") or ""),
        "error": "" if ok else str(summary.get("errors") or res.get("stderr_text") or "upstream failed")[:400],
    })
    p.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


def run_mcp(prof):
    cfg = prof.load()
    is_pro = cfg.get("kind") == "pro"
    label = f"Google AI Pro web ({cfg.get('model', 'gemini-4-neon')})" if is_pro else "Gemini 4 Carbon (Gemini Enterprise web workspace)"
    tools = [
        {"name": "enterprise_ask",
         "description": f"Send a prompt to {label} and wait for the answer. "
                        "If status is WORKING when time runs out, call enterprise_status with task_id.",
         "inputSchema": {"type": "object", "properties": {"prompt": {"type": "string"},
                                                          "wait_seconds": {"type": "integer"}}, "required": ["prompt"]}},
        {"name": "enterprise_status", "description": "Poll an existing task for its answer.",
         "inputSchema": {"type": "object", "properties": {"task_id": {"type": "string"},
                                                          "wait_seconds": {"type": "integer"}}, "required": ["task_id"]}},
        {"name": "enterprise_reply",
         "description": "Follow-up on an earlier task: continues the conversation or carries previous context into a new turn.",
         "inputSchema": {"type": "object", "properties": {"task_id": {"type": "string"}, "text": {"type": "string"},
                                                          "wait_seconds": {"type": "integer"}},
                         "required": ["task_id", "text"]}},
    ]
    tasks_dir = prof.dir / "mcp_tasks"

    def pro_start_task(prompt, parent=None):
        tasks_dir.mkdir(parents=True, exist_ok=True)
        tid = "pro_" + uuid.uuid4().hex[:12]
        rec = {
            "task_id": tid,
            "status": "WORKING",
            "prompt": prompt,
            "answer": "",
            "parent_conversation_id": (parent or {}).get("conversation_id", ""),
            "parent_request_id": (parent or {}).get("request_id", ""),
            "parent_response_id": (parent or {}).get("response_id", ""),
        }
        tf = tasks_dir / f"{tid}.json"
        tf.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "DETACHED_PROCESS", 0)
        subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "_mcp_worker", prof.name, str(tf)],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
                         env=dict(os.environ, PYTHONIOENCODING="utf-8"), creationflags=flags)
        return tid

    def pro_wait(tid, secs):
        if not re.fullmatch(r"pro_[0-9a-f]{12}", tid or ""):
            raise RuntimeError(f"无效的 Pro task_id: {tid}")
        tf = tasks_dir / f"{tid}.json"
        if not tf.is_file():
            raise RuntimeError(f"找不到任务: {tid}")
        end = time.time() + max(0, int(secs))
        while True:
            rec = json.loads(tf.read_text(encoding="utf-8"))
            st, ans = rec.get("status", "WORKING"), rec.get("answer", "")
            if st in ("COMPLETED", "FAILED") or time.time() >= end:
                out = {"task_id": tid, "status": st, "answer": ans}
                if rec.get("error"):
                    out["error"] = rec["error"]
                return out
            time.sleep(2)

    def ent_wait(tid, secs):
        end = time.time() + max(0, int(secs))
        while True:
            st, ans, _, _ = prof.state(tid)
            if (ans and st in ("IDLE", "COMPLETED", "INPUT_REQUIRED")) or st in ("FAILED", "CANCELLED") \
                    or time.time() >= end:
                return {"task_id": tid, "status": st, "answer": ans}
            time.sleep(3)

    def call(name, a):
        if is_pro:
            if name == "enterprise_ask":
                return pro_wait(pro_start_task(a["prompt"]), a.get("wait_seconds", 110))
            if name == "enterprise_status":
                return pro_wait(a["task_id"], a.get("wait_seconds", 60))
            if name == "enterprise_reply":
                prev_id = a["task_id"]
                if not re.fullmatch(r"pro_[0-9a-f]{12}", prev_id or ""):
                    raise RuntimeError(f"无效的 Pro task_id: {prev_id}")
                prev = json.loads((tasks_dir / f"{prev_id}.json").read_text(encoding="utf-8"))
                if prev.get("conversation_id") and prev.get("response_id"):
                    return pro_wait(pro_start_task(a["text"], parent=prev), a.get("wait_seconds", 110))
                p = (f"以下是之前的对话记录。\n\n【提问】\n{prev.get('prompt', '')}\n\n"
                     f"【回答】\n{prev.get('answer', '')}\n\n请在此基础上继续回答：\n{a['text']}")
                return pro_wait(pro_start_task(p), a.get("wait_seconds", 110))
            raise RuntimeError("unknown tool")
        if name == "enterprise_ask":
            return ent_wait(prof.create_task([{"text": {"text": a["prompt"]}}]), a.get("wait_seconds", 110))
        if name == "enterprise_status":
            return ent_wait(a["task_id"], a.get("wait_seconds", 60))
        if name == "enterprise_reply":
            q = ""
            for e in prof.events(a["task_id"]):
                c = (e.get("step") or {}).get("content") or {}
                if c.get("role") == "user":
                    q = "\n".join((x.get("text") or {}).get("text", "") for x in c.get("content") or [])
            ans = prof.state(a["task_id"])[1]
            p = f"以下是之前的对话记录。\n\n【提问】\n{q}\n\n【回答】\n{ans}\n\n请在此基础上继续回答：\n{a['text']}"
            return ent_wait(prof.create_task([{"text": {"text": p}}]), a.get("wait_seconds", 110))
        raise RuntimeError("unknown tool")

    for line in sys.stdin:
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        mid, method = msg.get("id"), msg.get("method")
        if mid is None:
            continue
        if method == "initialize":
            res = {"protocolVersion": (msg.get("params") or {}).get("protocolVersion") or "2025-06-18",
                   "capabilities": {"tools": {}}, "serverInfo": {"name": "carbon-kit", "version": "1.1"}}
        elif method == "tools/list":
            res = {"tools": tools}
        elif method == "tools/call":
            p = msg.get("params") or {}
            try:
                out = call(p.get("name"), p.get("arguments") or {})
                res = {"content": [{"type": "text", "text": json.dumps(out, ensure_ascii=False, indent=1)}]}
            except Exception as e:  # noqa: BLE001
                res = {"content": [{"type": "text", "text": f"error: {e}"}], "isError": True}
        elif method == "ping":
            res = {}
        else:
            print(json.dumps({"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": "not found"}}), flush=True)
            continue
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": res}, ensure_ascii=False), flush=True)


def build_skill_md(cfg):
    if cfg.get("kind") == "pro":
        mdl = cfg.get("model", "gemini-4-neon")
        badge = f"Gemini Web（Google AI Pro · {mdl}）"
    else:
        badge = "Gemini 4 Carbon（企业网页版）"
    return f"""---
name: carbon-web
description: >-
  {badge} — 把问题交给网页版 Gemini 回答。用法：/carbon-web <问题>；追问：/carbon-web 继续 <问题>。
---

# `/carbon-web`

工具来自 MCP 服务器 `carbon-kit`：`enterprise_ask`、`enterprise_status`、`enterprise_reply`。

1. `/carbon-web` 后面的文字就是问题；没有文字就只回一行「已就绪」。问题涉及本地文件时，先读出相关内容拼进问题（网页版看不到本机文件）。转发内容只写业务本身，不写身份 / 来源说明。
2. 新问题：`enterprise_ask(prompt=..., wait_seconds=110)`；以「继续 / 接着 / 追问」开头：`enterprise_reply(task_id=<上次的 task_id>, text=...)`。
3. 返回 `WORKING` 或答案为空：用同一 task_id 调 `enterprise_status(wait_seconds=110)`，最多 4 次。
4. 第一行写 `✦ {badge} · task <task_id>`，下面原样贴出 answer，不改写不总结。
"""


def cmd_app_tools(args):
    prof = Profile(args[0] if args else "")
    cfg = prof.load()
    cfg_dir = HOME / ".gemini" / "config"
    mcp = cfg_dir / "mcp_config.json"
    data = json.loads(mcp.read_text(encoding="utf-8")) if mcp.is_file() else {"mcpServers": {}}
    if mcp.is_file():
        shutil.copy2(mcp, mcp.with_name(f"mcp_config.json.bak-carbon-kit-{time.strftime('%Y%m%d%H%M%S')}"))
    data.setdefault("mcpServers", {})["carbon-kit"] = {
        "command": sys.executable.replace("\\", "/"),
        "args": [str(Path(__file__).resolve()).replace("\\", "/"), "_mcp", prof.name],
        "env": {"PYTHONIOENCODING": "utf-8"}, "timeout": 600}
    cfg_dir.mkdir(parents=True, exist_ok=True)
    mcp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    sk = cfg_dir / "skills" / "carbon-web"
    sk.mkdir(parents=True, exist_ok=True)
    (sk / "SKILL.md").write_text(build_skill_md(cfg), encoding="utf-8")
    kind_label = f"Pro 账号「{prof.name}」" if cfg.get("kind") == "pro" else f"企业版账号「{prof.name}」"
    say(f"已将 {kind_label} 写入 Antigravity 桌面 App：MCP「carbon-kit」+ /carbon-web 快捷指令。重启 App 后生效。\n"
        "注意：桌面 App 的模型下拉框不支持自定义地址；/carbon-web 由 App 当前模型调用。")
    return 0


def main(argv):
    if not argv or argv[0] in ("help", "-h", "--help"):
        print(__doc__)
        return 0
    cmd, args = argv[0], argv[1:]
    if cmd == "_gateway":
        return run_gateway(Profile(args[0]))
    if cmd == "_mcp":
        return run_mcp(Profile(args[0]))
    if cmd == "_mcp_worker":
        return _run_pro_mcp_worker(Profile(args[0]), args[1])
    if cmd == "_sync":
        return run_sync(Profile(args[0]))
    if cmd == "_chat":
        return run_pro_chat(Profile(args[0]), args[1])
    table = {
        "setup": cmd_setup,
        "add": cmd_add,
        "add-pro": lambda a: cmd_add(a, force_pro=True),
        "login": lambda a: cmd_add(a, relogin=True),
        "list": cmd_list,
        "model": cmd_model,
        "models": cmd_model,
        "ask": cmd_ask,
        "run": cmd_run,
        "refresh": cmd_refresh,
        "stop": cmd_stop,
        "remove": cmd_remove,
        "app-tools": cmd_app_tools,
        "add-remote": cmd_add_remote,
        "push-remote": cmd_push_remote,
        "sync-remote": cmd_sync_remote,
        "list-remote": cmd_list_remote,
    }
    if cmd not in table:
        if re.fullmatch(r"[A-Za-z0-9_.@-]{1,80}", cmd) and (
            Profile(cmd).exists or re.fullmatch(r"(acc|pro)\d+", cmd, re.I)
        ):
            return cmd_run([cmd, *args])
        raise SystemExit(f"未知命令 {cmd}；运行 carbon-kit help 查看用法。")
    return table[cmd](args)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]) or 0)
