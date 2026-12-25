# -*- coding: utf-8 -*-
"""Offline test of v1.6.0 panel security & hot-reload model policy:
1. Refresh-token login route (/panel/api/accounts/<name>/login/token) is disabled (HTTP 403, OAuth-only onboarding).
2. Self-service model switcher (/panel/api/model-policy) hot-switches output models & thinking levels across resolves.
"""
import asyncio
import atexit
import os
import shutil
import sys
import tempfile

os.environ["AGY_ROOT"] = tempfile.mkdtemp(prefix="acp-ant-policy-test-")
atexit.register(shutil.rmtree, os.environ["AGY_ROOT"], True)
os.environ["AGY_GATEWAY_KEY"] = "test-key"
os.environ["AGY_REQUIRE_PROXY"] = "0"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]

import acp_ant as gw  # noqa: E402
import acp_panel as panel  # noqa: E402
import model_policy as mp  # noqa: E402
from fastapi import HTTPException  # noqa: E402

results = []


def check(name, cond, detail=""):
    results.append(bool(cond))
    print("%s  %s%s" % ("PASS" if cond else "FAIL", name, "" if cond else "  -> " + str(detail)[:300]))


class FakeRequest:
    def __init__(self, data):
        self.data = data


async def fake_body(request):
    return request.data


panel.require = lambda request, write=False: None
panel.body_of = fake_body
panel.setup(gw.app, gw)

# 1. Refresh Token login route must be disabled with HTTP 403
try:
    asyncio.run(panel.api_login_token("g1", FakeRequest({"refresh_token": "1//0g" + "AbC-d_9" * 14})))
    check("refresh_token endpoint disabled (403)", False, "expected HTTPException 403")
except HTTPException as exc:
    check("refresh_token endpoint disabled (403)", exc.status_code == 403, exc.status_code)

# 2. Panel HTML has no Refresh Token tabs
html = open(os.path.join(os.path.dirname(HERE), "panel.html"), encoding="utf-8").read()
check("panel.html has no Refresh Token tab", "Refresh Token" not in html and "login/token" not in html)

# 3. Hot-reload model policy API
r1 = asyncio.run(panel.api_model_policy(FakeRequest({"base": "gemini-helium", "effort": "high"})))
check("switch to gemini-helium high", r1.get("ok") and r1["model_policy"]["full_model"] == "gemini-helium-high", r1)
check("resolve_model forces gemini-helium high", gw.resolve_model("gemini-4-neon-medium") == ("gemini-helium", "high"))

r2 = asyncio.run(panel.api_model_policy(FakeRequest({"base": "gemini-4-neon", "effort": "medium"})))
check("hot-switch to gemini-4-neon medium", r2.get("ok") and r2["model_policy"]["full_model"] == "gemini-4-neon-medium", r2)
check("resolve_model immediately reflects gemini-4-neon medium", gw.resolve_model("gemini-helium-high") == ("gemini-4-neon", "medium"))

r3 = asyncio.run(panel.api_model_policy(FakeRequest({"base": "passthrough", "effort": "high"})))
check("hot-switch to passthrough", r3.get("ok") and not r3["model_policy"]["enabled"], r3)
check("passthrough preserves requested model", gw.resolve_model("gemini-4-carbon-low") == ("gemini-4-carbon", "low"))

print("\n%d/%d passed" % (sum(results), len(results)))
sys.exit(0 if all(results) else 1)
