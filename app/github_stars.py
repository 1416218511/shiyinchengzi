# -*- coding: utf-8 -*-
"""GitHub 星标：启动时后台同步一次，失败沿用本地缓存。"""
from __future__ import annotations

import json
import threading
import time
import urllib.request

from PySide6.QtCore import QObject, Signal

from .common import log

REPOS = {
    "openai": "openai/whisper",
    "faster": "SYSTRAN/faster-whisper",
    "sense": "FunAudioLLM/SenseVoice",
    "vibe": "microsoft/VibeVoice",
}
_URL = "https://api.github.com/repos/{}"
_UA = "ShiYinChengZi/2.0 (+https://space.bilibili.com/32739052)"


def fmt_stars(num) -> str:
    try:
        n = int(num)
    except Exception:
        return "—"
    if n <= 0:
        return "—"
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)


def _fetch_once(repo: str, direct: bool = False) -> int:
    """direct=True 时忽略系统代理（系统代理可能是死的，直连反而通）。"""
    req = urllib.request.Request(
        _URL.format(repo),
        headers={
            "User-Agent": _UA,
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "Cache-Control": "no-cache",
        },
    )
    if direct:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    else:
        opener = urllib.request.build_opener()
    with opener.open(req, timeout=8) as r:
        data = json.loads(r.read().decode("utf-8"))
    return int(data.get("stargazers_count") or 0)


def fetch_stars(repo: str) -> int:
    """先按系统代理走，失败（代理不通/被墙）再直连重试一次。"""
    try:
        return _fetch_once(repo)
    except Exception as e:
        log(f"GitHub 星标走代理失败，改直连重试 {repo}：{e}")
    return _fetch_once(repo, direct=True)


class StarSync(QObject):
    """在守护线程里联网，结果通过信号回到 UI 线程。

    可以反复触发（模型库的「刷新状态与星标」按钮），同一时刻只跑一轮。
    """

    updated = Signal(dict)   # 至少拿到一个仓库的星标
    finished = Signal(dict)  # 无论成功失败都会发，data["_got"] 是成功条数

    def __init__(self, parent=None):
        super().__init__(parent)
        self._running = False
        self._lock = threading.Lock()

    def start(self) -> bool:
        """返回 False 表示上一轮还没跑完，本次没有发起。"""
        with self._lock:
            if self._running:
                return False
            self._running = True
        threading.Thread(target=self._work, name="github-stars", daemon=True).start()
        return True

    def _work(self):
        result = {}
        try:
            for key, repo in REPOS.items():
                try:
                    count = fetch_stars(repo)
                    if count > 0:
                        result[key] = count
                except Exception as e:
                    log(f"GitHub 星标同步失败 {repo}：{e}")
            result["_at"] = int(time.time())
            got = [k for k in result if not k.startswith("_")]
            if got:
                self.updated.emit(result)
            result["_got"] = len(got)
            self.finished.emit(result)
        finally:
            with self._lock:
                self._running = False
