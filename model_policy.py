# -*- coding: utf-8 -*-
"""Shared hot-reloadable output model policy for ACP-Ant (8095) and Carbon Lane 3 (2052).

Persisted in `$AGY_ROOT/model_policy.json` and cached in-memory by file `st_mtime`, so switching
models in the ACP-Ant Control Panel takes effect across all processes on the very next request
without restarting any service or dropping in-flight streams.
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

ROOT_DIR = Path(os.environ.get("AGY_MAIN_ROOT") or os.environ.get("AGY_ROOT") or Path(__file__).resolve().parent)
POLICY_FILE = ROOT_DIR / "model_policy.json"
GATEWAY_ENV_FILE = ROOT_DIR / "gateway.env"

EFFORT_ORDER = ("low", "medium", "high", "xhigh")
EFFORT_LABELS = {
    "low": "低档 (Low)",
    "medium": "中档 (Medium)",
    "high": "高档 (High)",
    "xhigh": "超高档 (XHigh)",
}
EFFORT_SHORT = {
    "low": "Low",
    "medium": "Medium",
    "high": "High",
    "xhigh": "XHigh",
}

CATALOG: list[dict[str, Any]] = [
    {
        "id": "gemini-helium",
        "label": "Gemini Helium（氦 · 主力推荐，免费/Pro网页号任务额度 + AG + Studio 三路通）",
        "short": "Helium",
        "max_effort": "xhigh",
        "web_max_effort": "high",
        "lanes": ["geminiweb", "antigravity", "aistudio"],
    },
    {
        "id": "gemini-4-neon",
        "label": "Gemini 4 Neon（氖 · 深度推理，Pro/商业网页号 + AG + Studio 三路通）",
        "short": "4 Neon",
        "max_effort": "xhigh",
        "web_max_effort": "xhigh",
        "lanes": ["geminiweb", "antigravity", "aistudio"],
    },
    {
        "id": "gemini-4-carbon",
        "label": "Gemini 4 Carbon（碳 · 旗舰满血，Ultra/商业网页号 + AG + Studio）",
        "short": "4 Carbon",
        "max_effort": "xhigh",
        "web_max_effort": "xhigh",
        "lanes": ["geminiweb", "antigravity", "aistudio"],
    },
    {
        "id": "gemini-4-hydrogen",
        "label": "Gemini 4 Hydrogen（氢 · 高速 4 系，三路通）",
        "short": "4 Hydrogen",
        "max_effort": "xhigh",
        "web_max_effort": "high",
        "lanes": ["geminiweb", "antigravity", "aistudio"],
    },
    {
        "id": "gemini-3.8-flash",
        "label": "Gemini 3.8 Flash（AG + AI Studio 双路）",
        "short": "3.8 Flash",
        "max_effort": "high",
        "web_max_effort": "high",
        "lanes": ["antigravity", "aistudio"],
    },
    {
        "id": "gemini-pro-orchestrator-neon",
        "label": "Gemini Orchestrator Neon（仅 Antigravity 第一路）",
        "short": "Orchestrator Neon",
        "max_effort": "high",
        "web_max_effort": "high",
        "lanes": ["antigravity"],
    },
    {
        "id": "claude-sonnet-5-5",
        "label": "Claude Sonnet 5.5（仅 Antigravity 第一路）",
        "short": "Sonnet 5.5",
        "max_effort": "high",
        "web_max_effort": "high",
        "lanes": ["antigravity"],
    },
    {
        "id": "claude-opus-5-5",
        "label": "Claude Opus 5.5（仅 Antigravity 第一路）",
        "short": "Opus 5.5",
        "max_effort": "high",
        "web_max_effort": "high",
        "lanes": ["antigravity"],
    },
    {
        "id": "passthrough",
        "label": "不强制统一（按客户端请求原本的模型名调用）",
        "short": "按原请求",
        "max_effort": "xhigh",
        "web_max_effort": "xhigh",
        "lanes": ["geminiweb", "antigravity", "aistudio"],
    },
]
CATALOG_MAP = {item["id"]: item for item in CATALOG}

_CACHE_MTIME: float = -1.0
_CACHE_POLICY: dict[str, Any] | None = None


def _clamp_effort(eff: str, max_eff: str) -> str:
    e = eff if eff in EFFORT_ORDER else "high"
    m = max_eff if max_eff in EFFORT_ORDER else "xhigh"
    return EFFORT_ORDER[min(EFFORT_ORDER.index(e), EFFORT_ORDER.index(m))]


def _compile_policy(raw: dict[str, Any]) -> dict[str, Any]:
    base = str(raw.get("base") or "gemini-helium").strip().lower()
    if base not in CATALOG_MAP:
        base = "gemini-helium"
    effort = str(raw.get("effort") or "high").strip().lower()
    if effort not in EFFORT_ORDER:
        effort = "high"
    meta = CATALOG_MAP[base]
    enabled = (base != "passthrough")
    eff_clamped = _clamp_effort(effort, meta["max_effort"])
    web_eff = _clamp_effort(effort, meta["web_max_effort"])
    full_model = f"{base}-{eff_clamped}" if enabled else "gemini-helium-high"
    web_full_model = f"{base}-{web_eff}" if enabled else ""
    short_label = f"{meta['short']} {EFFORT_LABELS[eff_clamped]}" if enabled else "按客户端原请求模型"
    pill_label = f"{meta['short']} ({EFFORT_SHORT[eff_clamped]})" if enabled else "按原请求"
    return {
        "enabled": enabled,
        "base": base,
        "effort": effort,
        "effective_effort": eff_clamped,
        "web_effort": web_eff,
        "full_model": full_model,
        "web_full_model": web_full_model,
        "short_label": short_label,
        "pill_label": pill_label,
        "lanes": list(meta["lanes"]),
        "updated_at": raw.get("updated_at") or int(time.time()),
    }


def get_policy() -> dict[str, Any]:
    global _CACHE_MTIME, _CACHE_POLICY
    try:
        st = os.stat(POLICY_FILE)
        if _CACHE_POLICY is not None and st.st_mtime == _CACHE_MTIME:
            return _CACHE_POLICY
        raw = json.loads(POLICY_FILE.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raw = {}
        _CACHE_POLICY = _compile_policy(raw)
        _CACHE_MTIME = st.st_mtime
        return _CACHE_POLICY
    except (OSError, ValueError):
        if _CACHE_POLICY is None:
            def_base = os.environ.get("AGY_FORCED_MODEL") or "passthrough"
            def_eff = os.environ.get("AGY_FORCED_EFFORT") or "high"
            _CACHE_POLICY = _compile_policy({"base": def_base, "effort": def_eff})
        return _CACHE_POLICY


def _sync_gateway_env(full_model: str) -> None:
    if not GATEWAY_ENV_FILE.is_file():
        return
    try:
        st_mode = os.stat(GATEWAY_ENV_FILE).st_mode & 0o777
        lines = GATEWAY_ENV_FILE.read_text(encoding="utf-8").splitlines()
        out = []
        for line in lines:
            if line.startswith("AGY_DEFAULT_MODEL="):
                out.append(f"AGY_DEFAULT_MODEL={full_model}")
            elif line.startswith("AGY_TEST_MODEL="):
                out.append(f"AGY_TEST_MODEL={full_model}")
            else:
                out.append(line)
        tmp = str(GATEWAY_ENV_FILE) + ".tmp"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, st_mode or 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write("\n".join(out) + "\n")
        os.replace(tmp, GATEWAY_ENV_FILE)
    except OSError:
        pass


def set_policy(base: str, effort: str) -> dict[str, Any]:
    global _CACHE_MTIME, _CACHE_POLICY
    b = str(base or "").strip().lower()
    if b not in CATALOG_MAP:
        raise ValueError(f"不支持的模型：{base}")
    e = str(effort or "high").strip().lower()
    if e not in EFFORT_ORDER:
        raise ValueError(f"不支持的思考档位：{effort}")
    payload = {"base": b, "effort": e, "updated_at": int(time.time())}
    tmp = str(POLICY_FILE) + ".tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    os.replace(tmp, POLICY_FILE)
    pol = _compile_policy(payload)
    try:
        _CACHE_MTIME = os.stat(POLICY_FILE).st_mtime
    except OSError:
        _CACHE_MTIME = time.time()
    _CACHE_POLICY = pol
    _sync_gateway_env(pol["full_model"])
    return pol


def panel_view() -> dict[str, Any]:
    pol = get_policy()
    return {
        **pol,
        "catalog": [
            {
                "id": c["id"],
                "label": c["label"],
                "short": c["short"],
                "max_effort": c["max_effort"],
                "lanes": c["lanes"],
            }
            for c in CATALOG
        ],
        "efforts": [{"id": k, "label": EFFORT_LABELS[k]} for k in EFFORT_ORDER],
    }
