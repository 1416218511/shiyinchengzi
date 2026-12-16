# -*- coding: utf-8 -*-
"""拾音成字 · 启动入口。"""
import os
import sys
import tempfile
import traceback

os.environ.setdefault("QT_ENABLE_HIGHDPI_SCALING", "1")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

# ---- HuggingFace 下载隔离：缓存和锁文件一律放到系统临时目录，不落在 models 里 ----
# 之前 huggingface_hub 会把 .cache/huggingface/download/*.lock 直接建在模型目录中，
# 网络卡住时线程不退、句柄不释放，导致整个 models\whisper 无法删除或改名。
_HF_HOME = os.path.join(tempfile.gettempdir(), "shiyin_hf_cache")
os.environ.setdefault("HF_HOME", _HF_HOME)
os.environ.setdefault("HF_HUB_CACHE", os.path.join(_HF_HOME, "hub"))
os.environ.setdefault("HF_XET_CACHE", os.path.join(_HF_HOME, "xet"))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")          # 关掉 xet 传输层，避免卡死
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "15")        # 元数据超时
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "45")    # 文件下载超时
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

# ---- GPU 组件运行时挂载：必须在任何 import torch 之前完成 ----
# 组件装在 runtime\gpu（独立目录，删掉即卸载），这里把它前置进 sys.path
# 并注册 nvidia\*\bin 的 DLL 目录；没装则什么也不做，全程走 CPU。
try:
    from app import gpu_pack as _gpu_pack

    _gpu_pack.clean_pending()      # 上次卸载没删干净的，趁现在补删
    _gpu_pack.adopt_legacy()       # 老版本在 site-packages 里的，收编到 runtime\gpu
    _gpu_pack.bootstrap()
except Exception:
    try:
        from app.common import log as _log

        _log("GPU 组件挂载失败：\n" + traceback.format_exc())
    except Exception:
        pass

from PySide6.QtCore import Qt
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication, QMessageBox

from app.common import Config, clean_model_leftovers, log
from app.theme import apply_theme
from app.ui import MainWindow


def _excepthook(t, v, tb):
    text = "".join(traceback.format_exception(t, v, tb))
    log("未捕获异常：\n" + text)
    try:
        QMessageBox.critical(None, "拾音成字", f"程序遇到问题：\n{v}")
    except Exception:
        pass


def main():
    sys.setswitchinterval(0.002)   # 后台加载模型时让出 GIL，主界面不容易假死
    sys.excepthook = _excepthook
    try:
        clean_model_leftovers()    # 启动时兜底清扫上次下载残留（.cache / .lock / .part）
    except Exception:
        log("启动清理异常：\n" + traceback.format_exc())
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(sys.argv)
    app.setApplicationName("拾音成字")
    icon = Path(__file__).resolve().parent / "assets" / "logo.png"
    if icon.exists():
        app.setWindowIcon(QIcon(str(icon)))
    cfg = Config()
    apply_theme(app)
    if cfg.get("theme") == "light":
        from app import theme
        theme.set_mode("light")
        apply_theme(app)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
