# -*- coding: utf-8 -*-
"""VibeVoice 运行组件安装：transformers / accelerate / bitsandbytes / librosa。

只装纯 Python 包，CUDA 版 torch 统一交给 gpu_pack（那边有断点续传和线路切换）。
"""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import time
from typing import Callable, Optional

PKGS = ("transformers>=5.0,<6", "accelerate>=0.30", "bitsandbytes>=0.45",
        "librosa>=0.10", "soundfile>=0.12")
MODULES = ("transformers", "accelerate", "bitsandbytes", "librosa")

# 依次尝试：清华 → 阿里云 → 官方
MIRRORS = (
    ("清华", "https://pypi.tuna.tsinghua.edu.cn/simple",
     "pypi.tuna.tsinghua.edu.cn"),
    ("阿里云", "https://mirrors.aliyun.com/pypi/simple",
     "mirrors.aliyun.com"),
    ("官方", "https://pypi.org/simple", "pypi.org"),
)

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def missing() -> list:
    """返回还没装上的组件名。"""
    miss = []
    for mod in MODULES:
        try:
            ok = importlib.util.find_spec(mod) is not None
        except Exception:
            ok = False
        if not ok:
            miss.append(mod)
    return miss


def installed() -> bool:
    return not missing()


def _env(no_proxy: bool) -> dict:
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    if no_proxy:
        for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY",
                  "http_proxy", "https_proxy", "all_proxy"):
            env.pop(k, None)
    return env


def _run(url: str, host: str, line_cb: Optional[Callable[[str], None]],
         should_stop: Optional[Callable[[], bool]], no_proxy: bool):
    cmd = [sys.executable, "-m", "pip", "install", "--upgrade", "--no-input",
           "--progress-bar", "off", "--disable-pip-version-check",
           "-i", url, "--trusted-host", host, *PKGS]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         env=_env(no_proxy), creationflags=_NO_WINDOW,
                         text=True, encoding="utf-8", errors="ignore", bufsize=1)
    tail = []
    try:
        for raw in p.stdout:
            line = (raw or "").rstrip()
            if not line:
                continue
            tail.append(line)
            tail = tail[-40:]
            if line_cb:
                line_cb(line)
            if should_stop and should_stop():
                p.terminate()
                raise RuntimeError("已取消")
        p.wait(timeout=1800)
    finally:
        if p.poll() is None:
            try:
                p.kill()
            except Exception:
                pass
    return p.returncode or 0, "\n".join(tail)


def install(line_cb: Optional[Callable[[str], None]] = None,
            should_stop: Optional[Callable[[], bool]] = None) -> tuple:
    """装齐 VibeVoice 运行组件。返回 (成功, 失败原因)。"""
    if installed():
        return True, ""
    if importlib.util.find_spec("torch") is None:
        return False, ("还没装 GPU 组件（torch）。请先到「设置 → GPU 加速」安装，"
                       "再回来装 VibeVoice 运行组件。")
    last = ""
    for name, url, host in MIRRORS:
        if should_stop and should_stop():
            return False, "已取消"
        if line_cb:
            line_cb(f"正在从「{name}」下载 VibeVoice 运行组件（约 300 MB）…")
        for no_proxy in (False, True):
            try:
                code, tail = _run(url, host, line_cb, should_stop, no_proxy)
            except RuntimeError:
                return False, "已取消"
            except Exception as e:
                last = f"{name}：{e}"
                continue
            if code == 0 and installed():
                return True, ""
            last = f"{name}：pip 返回 {code}\n{tail[-1200:]}"
            if code != 0 and "ProxyError" not in tail and "proxy" not in tail.lower():
                break          # 不是代理问题，换下一个源
    return False, last or "安装失败，请检查网络后重试"