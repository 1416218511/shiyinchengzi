# -*- coding: utf-8 -*-
"""拾音成字 · 本地 API 服务启动入口（独立进程，不开界面）。

双击「启动API服务.bat」或在命令行运行：
    runtime\\python\\python.exe api_server.py
    runtime\\python\\python.exe api_server.py --port 9000
"""
import argparse
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

# 和界面保持一致：HuggingFace 缓存放到系统临时目录，不污染 models
_HF_HOME = os.path.join(tempfile.gettempdir(), "shiyin_hf_cache")
os.environ.setdefault("HF_HOME", _HF_HOME)
os.environ.setdefault("HF_HUB_CACHE", os.path.join(_HF_HOME, "hub"))
os.environ.setdefault("HF_XET_CACHE", os.path.join(_HF_HOME, "xet"))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "15")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "45")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    p = argparse.ArgumentParser(description="拾音成字 本地 API 服务")
    p.add_argument("--host", default="", help="监听地址，默认取 config.json 的 api_host（127.0.0.1）")
    p.add_argument("--port", type=int, default=0, help="端口，默认取 config.json 的 api_port（8765）")
    a = p.parse_args()
    from app.api import serve

    return serve(host=a.host, port=a.port)


if __name__ == "__main__":
    sys.exit(main())