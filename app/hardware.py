# -*- coding: utf-8 -*-
"""硬件信息与实时占用：CPU / NVIDIA 显卡 / 内存。"""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
import threading
import time
from typing import Optional

from PySide6.QtCore import QObject, Signal

try:
    import psutil
except Exception:  # pragma: no cover
    psutil = None


def _cpu_name() -> str:
    if os.name == "nt":
        try:
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                 r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            try:
                name, _kind = winreg.QueryValueEx(key, "ProcessorNameString")
            finally:
                key.Close()
            if name:
                return (str(name).replace("(R)", "").replace("(TM)", "")
                        .replace("CPU ", "").strip())
        except Exception:
            pass
    return (platform.processor() or "未知 CPU").strip()


def static_info() -> dict:
    total = 0
    if psutil is not None:
        try:
            total = int(psutil.virtual_memory().total / 1024 ** 3 + 0.5)
        except Exception:
            total = 0
    cores = logical = 0
    if psutil is not None:
        try:
            cores = psutil.cpu_count(logical=False) or 0
            logical = psutil.cpu_count(logical=True) or 0
        except Exception:
            pass
    return {"cpu_name": _cpu_name(), "cores": cores, "threads": logical,
            "ram_total_gb": total}


def _smi_path() -> Optional[str]:
    if os.name == "nt":
        p = r"C:\Windows\System32\nvidia-smi.exe"
        if os.path.isfile(p):
            return p
    return shutil.which("nvidia-smi")


def gpu_sample() -> Optional[dict]:
    smi = _smi_path()
    if not smi:
        return None
    cmd = [smi, "--query-gpu=name,utilization.gpu,memory.used,memory.total,"
                 "temperature.gpu", "--format=csv,noheader,nounits"]
    try:
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=2,
                             creationflags=flags).stdout.strip().splitlines()
        if not out:
            return None
        parts = [p.strip() for p in out[0].split(",")]
        if len(parts) < 4:
            return None
        def num(s):
            try:
                return float(s)
            except Exception:
                return 0.0
        return {
            "name": parts[0],
            "util": num(parts[1]),
            "mem_used": num(parts[2]),
            "mem_total": num(parts[3]),
            "temp": num(parts[4]) if len(parts) > 4 else None,
        }
    except Exception:
        return None


def sample(static: Optional[dict] = None, cpu_wait: float = 0.15) -> dict:
    info = dict(static or static_info())
    result = {"static": info, "cpu": 0.0, "mem": 0.0, "mem_used_gb": 0.0,
              "gpu": None}
    if psutil is not None:
        try:
            result["cpu"] = float(psutil.cpu_percent(interval=cpu_wait))
            vm = psutil.virtual_memory()
            result["mem"] = float(vm.percent)
            result["mem_used_gb"] = float(vm.used / 1024 ** 3)
            if not info.get("ram_total_gb"):
                info["ram_total_gb"] = int(vm.total / 1024 ** 3 + 0.5)
        except Exception:
            pass
    result["gpu"] = gpu_sample()
    return result


class HardwareMonitor(QObject):
    """只在硬件卡片打开时轮询，守护线程，关闭界面不阻塞。"""

    updated = Signal(dict)

    def __init__(self, interval: float = 2.0, parent=None):
        super().__init__(parent)
        self.interval = interval
        self._static = static_info()
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        if self._thread is not None and self._thread.is_alive():
            self._stop.clear()
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="hardware-monitor",
                                        daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()

    def _loop(self):
        while not self._stop.is_set():
            t0 = time.monotonic()
            try:
                self.updated.emit(sample(self._static))
            except Exception:
                pass
            left = self.interval - (time.monotonic() - t0)
            if left > 0:
                self._stop.wait(left)
