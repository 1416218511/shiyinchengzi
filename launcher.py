# -*- coding: utf-8 -*-
"""拾音成字 启动器：只负责用内置 runtime 拉起 app\\run.py，自身不装依赖。"""
import ctypes
import os
import subprocess
import sys
from pathlib import Path


def _root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def _err(msg: str):
    ctypes.windll.user32.MessageBoxW(0, msg, "拾音成字", 0x10)


def main():
    root = _root()
    py = root / "runtime" / "python" / "pythonw.exe"
    entry = root / "app" / "run.py"
    if not py.exists() or not entry.exists():
        _err(f"找不到运行环境，请确认软件目录完整：\n{root}")
        return
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONPATH"] = str(root)
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    subprocess.Popen([str(py), str(entry)], cwd=str(root), env=env, creationflags=flags)


if __name__ == "__main__":
    main()
