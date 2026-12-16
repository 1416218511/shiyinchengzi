# -*- coding: utf-8 -*-
"""拾音成字 · 单窗口多页（侧栏导航 + QStackedWidget 页内切换，不用弹窗）。"""
from __future__ import annotations

import os
import re
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Optional

from PySide6.QtCore import (QPointF, QRect, QRectF, QSize, Qt, QThread,
                            QTimer, QUrl, Signal)
from PySide6.QtGui import QColor, QDesktopServices, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (QApplication, QCheckBox, QDialog, QDialogButtonBox,
                               QFileDialog, QFrame, QGraphicsDropShadowEffect,
                               QGridLayout, QHBoxLayout, QLabel, QLineEdit, QMenu,
                               QMainWindow, QMessageBox, QPlainTextEdit, QProgressBar,
                               QPushButton, QScrollArea, QSizePolicy, QSplitter,
                               QStackedWidget, QVBoxLayout, QWidget)

from . import (align, asr, github_stars, gpu_pack, gpu_profile, hardware,
               history as hist, model_scan, theme, vibe_pack)
from .common import (OUTPUTS_DIR, SENSE_DIR, VIBE_DIR, WHISPER_DIR, Config, fmt_hms,
                     fmt_time, log)
from .preview import AsrSourceCard
from .theme import C, THEME_SIGNAL
from .widgets import Card, Combo, Toast, glyph_icon, icon_button, label

MIRROR = "https://hf-mirror.com"
# VibeVoice 的 tokenizer 只在 ModelScope 那份快照里齐全，走它的按文件接口更稳
VIBE_BASE = ("https://modelscope.cn/api/v1/models/microsoft/VibeVoice-ASR-HF/repo"
             "?Revision=master&FilePath=")
# VibeVoice 的三条下载线路：魔搭最全，另两条缺 3 个配置文件，按文件从魔搭补
VIBE_SOURCES = (
    ("魔搭官方", VIBE_BASE, "魔搭"),
    ("HF 镜像", MIRROR + "/microsoft/VibeVoice-ASR/resolve/main/", "镜像"),
    ("Hugging Face", "https://huggingface.co/microsoft/VibeVoice-ASR/resolve/main/", "官方"),
)
# 这几份只有魔搭的快照里有，其它线路要单独从魔搭补
VIBE_ONLY_MS = ("tokenizer.json", "processor_config.json", "chat_template.jinja")
APP_VERSION = "2.2"

SPECS = [
    ("tiny", "极速", "约 75 MB · 先看效果、赶时间", 75),
    ("base", "快速", "约 145 MB · 短句、会议速记", 145),
    ("small", "均衡", "约 484 MB · 日常口播够用", 484),
    ("medium", "高精度", "约 1.5 GB · 中文更准", 1536),
    ("large-v3", "最高精度", "约 3.1 GB · 最慢、最准", 3175),
]
SIZE_DESC = {k: (n, d, mb) for k, n, d, mb in SPECS}

MODEL_FILES = {
    "tiny": ["config.json", "model.bin", "tokenizer.json", "vocabulary.txt",
             "preprocessor_config.json"],
    "base": ["config.json", "model.bin", "tokenizer.json", "vocabulary.txt",
             "preprocessor_config.json"],
    "small": ["config.json", "model.bin", "tokenizer.json", "vocabulary.txt",
              "preprocessor_config.json"],
    "medium": ["config.json", "model.bin", "tokenizer.json", "vocabulary.txt",
               "preprocessor_config.json"],
    "large-v3": ["config.json", "model.bin", "tokenizer.json", "vocabulary.txt",
                 "vocabulary.json", "preprocessor_config.json"],
    "sense": ["model.onnx", "tokens.txt"],
    "vibe": ["config.json", "configuration.json", "generation_config.json",
             "processor_config.json", "tokenizer.json", "tokenizer_config.json",
             "chat_template.jinja", "model.safetensors.index.json",
             "model-00001-of-00008.safetensors", "model-00002-of-00008.safetensors",
             "model-00003-of-00008.safetensors", "model-00004-of-00008.safetensors",
             "model-00005-of-00008.safetensors", "model-00006-of-00008.safetensors",
             "model-00007-of-00008.safetensors", "model-00008-of-00008.safetensors"],
}

def _fmt_speed(bps: float) -> str:
    bps = max(0.0, float(bps or 0))
    if bps >= 1024 ** 2:
        return f"{bps / 1024 ** 2:.1f} MB/s"
    if bps >= 1024:
        return f"{bps / 1024:.0f} KB/s"
    return f"{bps:.0f} B/s"


EXPORT_FORMATS = [    ("srt", "SRT", "字幕文件 (*.srt)", "通用字幕，PR / 剪映 / 达芬奇 / B 站"),
    ("txt", "TXT", "纯文本 (*.txt)", "纯文字稿，会议记录、二次创作"),
    ("ass", "ASS", "ASS 字幕 (*.ass)", "带样式，可排版、改字体和位置"),
    ("vtt", "VTT", "WebVTT 字幕 (*.vtt)", "网页、H5 播放器标准字幕"),
    ("json", "JSON", "JSON 数据 (*.json)", "带逐句时间戳，方便二次开发"),
]
EXPORT_NAMES = {k: n for k, n, _f, _d in EXPORT_FORMATS}

# 每种导出格式一个低饱和色，浅色/深色各一套，仍沿用青绿主题
_FORMAT_COLORS = {
    "light": {"srt": "#0FA98F", "txt": "#5D6A7A", "ass": "#B8720A",
              "vtt": "#7C5CC4", "json": "#1C8FD6"},
    "dark": {"srt": "#2ED3B7", "txt": "#9AA7B8", "ass": "#F5A524",
             "vtt": "#B79BFF", "json": "#34B7F1"},
}


def _format_color(kind: str, alpha: float = 1.0) -> str:
    base = _FORMAT_COLORS["light" if theme.is_light() else "dark"]
    c = QColor(base.get(kind, C["sub"]))
    c.setAlphaF(alpha)
    return c.name(QColor.HexArgb)


# 说话人标签 6 色：第 1–6 人各占一色，第 7 人起循环回第 1 色
SPEAKER_COLORS = ["#2ED3B7", "#34B7F1", "#B79BFF", "#F5A524", "#FF8FA3", "#9BD66B"]


def _speaker_order(segments: list) -> dict:
    """按说话人首次出现顺序编号，标签不是「说话人N」时兜底用。"""
    order, n = {}, 0
    for s in segments:
        spk = s.get("speaker") or ""
        if spk and spk not in order:
            order[spk] = n
            n += 1
    return order


def _speaker_color(spk: str, order: dict) -> str:
    m = re.search(r"(\d+)$", spk or "")
    idx = int(m.group(1)) - 1 if m else order.get(spk, 0)
    return SPEAKER_COLORS[idx % len(SPEAKER_COLORS)]


def _format_badge_qss(kind: str) -> str:
    return (f"QLabel {{ background: {_format_color(kind, 0.10)};"
            f" color: {_format_color(kind)};"
            f" border: 1px solid {_format_color(kind, 0.48)};"
            f" border-radius: 10px; padding: 0 9px; font-size: 12px; font-weight: 600; }}")


def _format_badge(text: str, kind: str = "") -> QLabel:
    lb = QLabel(text)
    lb.setAlignment(Qt.AlignCenter)
    lb.setFixedHeight(22)
    lb.setStyleSheet(_format_badge_qss(kind) if kind else
                     f"QLabel {{ color: {C['sub']}; border: 1px solid {C['line2']};"
                     f" border-radius: 10px; padding: 0 9px; font-size: 11px; }}")
    return lb

# 模型库展示用的详细说明
MODEL_INFO = {
    "tiny": {
        "tag": "最快 · 打草稿", "langs": "99 种语言（中英日韩俄法…）",
        "speed": "约 10x 实时", "vram": "显存 2 GB 起", "best": "快速看效果 / 短视频草稿",
        "desc": "Whisper 最小档，几秒就能出全文，适合先判断音频能不能用、给短视频打草稿。"
                "标点和专有名词一般，中文同音字需要再过一遍。",
    },
    "base": {
        "tag": "轻量 · 速记", "langs": "99 种语言（中英日韩俄法…）",
        "speed": "约 6x 实时", "vram": "显存 2 GB 起", "best": "会议速记 / 短口播",
        "desc": "比 tiny 稳一点、仍然很轻，老显卡也能跑。适合会议速记、几分钟的短口播，"
                "长句断句一般，适合对速度要求高的场景。",
    },
    "small": {
        "tag": "推荐 · 日常", "langs": "99 种语言（中英日韩俄法…）",
        "speed": "约 3x 实时", "vram": "显存 4–6 GB", "best": "口播 / 教程 / Vlog",
        "desc": "准确度和速度最平衡的一档，日常口播、教程、Vlog 的默认选择。"
                "中文常见词基本不用改，适合大多数 8 分钟以内的视频。",
    },
    "medium": {
        "tag": "更准 · 长视频", "langs": "99 种语言（中英日韩俄法…）",
        "speed": "约 1.5x 实时", "vram": "显存 8–10 GB", "best": "采访 / 课程 / 长视频",
        "desc": "中文识别明显更准，长句、口音、专业词更稳，断句也更自然。"
                "速度约为 small 的一半，适合采访、课程、半小时以上的长视频。",
    },
    "large-v3": {
        "tag": "最高精度", "langs": "99 种语言（中英日韩俄法…）",
        "speed": "最慢", "vram": "显存 10 GB 起", "best": "专业字幕终稿",
        "desc": "Whisper 最高精度，术语、方言口音和小声说话的表现最好，适合交付级字幕。"
                "加载和转写都最慢，建议先用小档试听范围，再换它出终稿。",
    },
    "sense": {
        "tag": "中文首选 · 不占显存", "langs": "中文 / 英文 / 日文 / 韩文 / 粤语",
        "speed": "约 30x 实时（CPU）", "vram": "纯 CPU，不占显存", "best": "中文口播 / 短视频 / 会议",
        "desc": "阿里 FunAudioLLM 的中文增强模型，中文标点、数字、断句比 Whisper 规整，"
                "同音字更少；纯 CPU 推理，核显笔记本也能跑。随包是 894 MB 全精度版，"
                "不支持热词，专业名词仍需智能纠错。",
    },
    "vibe": {
        "tag": "多人分人 · 需显卡", "langs": "50+ 种语言（中英日韩…）",
        "speed": "约 0.5x 实时（260 秒音频约 2–4 分钟）", "vram": "显存 8 GB 起（4bit 量化）",
        "best": "采访 / 播客 / 多人对话",
        "desc": "微软开源的 8B 级语音大模型，中文同音字最少，一次给出全文、说话人和每段起止时间，"
                "双人对话自动分「人物1 / 人物2」。1000 字中文实测错字 0.1%（SenseVoice 0.8%、"
                "Whisper medium 2.1%）。代价是慢：首次加载 3–4 分钟，必须 NVIDIA 显卡，"
                "还要先装 GPU 组件和运行组件。",
    },
}


MODEL_LINKS = {
    "tiny": [("OpenAI Whisper", "https://github.com/openai/whisper"),
             ("faster-whisper", "https://github.com/SYSTRAN/faster-whisper"),
             ("模型主页", "https://huggingface.co/Systran/faster-whisper-tiny")],
    "base": [("OpenAI Whisper", "https://github.com/openai/whisper"),
             ("faster-whisper", "https://github.com/SYSTRAN/faster-whisper"),
             ("模型主页", "https://huggingface.co/Systran/faster-whisper-base")],
    "small": [("OpenAI Whisper", "https://github.com/openai/whisper"),
              ("faster-whisper", "https://github.com/SYSTRAN/faster-whisper"),
              ("模型主页", "https://huggingface.co/Systran/faster-whisper-small")],
    "medium": [("OpenAI Whisper", "https://github.com/openai/whisper"),
               ("faster-whisper", "https://github.com/SYSTRAN/faster-whisper"),
               ("模型主页", "https://huggingface.co/Systran/faster-whisper-medium")],
    "large-v3": [("OpenAI Whisper", "https://github.com/openai/whisper"),
                 ("faster-whisper", "https://github.com/SYSTRAN/faster-whisper"),
                 ("模型主页", "https://huggingface.co/Systran/faster-whisper-large-v3")],
    "sense": [("SenseVoice 开源", "https://github.com/FunAudioLLM/SenseVoice"),
              ("Hugging Face", "https://huggingface.co/FunAudioLLM/SenseVoiceSmall"),
              ("ONNX 模型", "https://huggingface.co/csukuangfj/"
                            "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17")],
    "vibe": [("VibeVoice 开源", "https://github.com/microsoft/VibeVoice"),
             ("Hugging Face", "https://huggingface.co/microsoft/VibeVoice-ASR"),
             ("ModelScope 镜像", "https://modelscope.cn/models/microsoft/VibeVoice-ASR-HF")],
}

# 卡片里的 GitHub 星标：Whisper 五档显示原始模型与推理引擎两个仓库
STAR_GROUPS = {
    "whisper": [("openai", "OpenAI", "https://github.com/openai/whisper"),
                ("faster", "faster", "https://github.com/SYSTRAN/faster-whisper")],
    "sense": [("sense", "SenseVoice", "https://github.com/FunAudioLLM/SenseVoice")],
    "vibe": [("vibe", "VibeVoice", "https://github.com/microsoft/VibeVoice")],
}


def _side_bg() -> str:
    return "#FFFFFF" if theme.is_light() else "#0C1015"


def _accent_soft(alpha: float = 0.10) -> str:
    col = QColor(C["accent"])
    col.setAlphaF(alpha)
    return col.name(QColor.HexArgb)


def _record_len(rec: dict) -> float:
    """记录实际字幕时长：有转写范围时按范围算，而不是源文件全长。"""
    try:
        start = float(rec.get("clip_start", 0) or 0)
        end = float(rec.get("clip_end") or rec.get("duration") or 0)
        return max(0.0, end - start)
    except Exception:
        return 0.0


def _open_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)
    QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))


# ----------------------------------------------------------------- 后台任务
class AsrWorker(QThread):
    status = Signal(str)
    done = Signal(dict)
    fail = Signal(str)

    def __init__(self, path: str, engine: str, size: str, lang: str,
                 start: float, end: Optional[float], hotwords: str, parent=None):
        super().__init__(parent)
        self.path = path
        self.engine = engine
        self.size = size
        self.lang = lang
        self.clip_start = start
        self.clip_end = end
        self.hotwords = hotwords

    def run(self):
        try:
            if self.engine == "sense":
                res = asr.SenseEngine.transcribe(
                    self.path, progress=self.status.emit, start=self.clip_start,
                    end=self.clip_end, hotwords=self.hotwords)
            elif self.engine == "vibe":
                res = asr.VibeEngine.transcribe(
                    self.path, progress=self.status.emit, start=self.clip_start,
                    end=self.clip_end, hotwords=self.hotwords)
            else:
                res = asr.AsrEngine.transcribe(
                    self.path, language=self.lang, size=self.size,
                    progress=self.status.emit, start=self.clip_start, end=self.clip_end,
                    hotwords=self.hotwords)
            res = asr.punctuate_result(res)
            res = asr.refine_segments(res)
            self.done.emit(res)
        except Exception as e:
            log("转写失败：\n" + traceback.format_exc())
            self.fail.emit(str(e) or "未知错误")


class DownloadCancelled(Exception):
    """用户在下载过程中点了取消。"""


class ModelDownload(QThread):
    """模型下载线程：断点续传 + 自动重试 + 完整性校验 + 收尾清扫。

    针对「下载失败 / 超时 / 目录被占用 / 残留」的几条硬约束：
    * 每个文件最多 3 次尝试，指数退避；中途断网可从 ``.part`` 续传
    * 连接 15s、读取 45s 超时，避免连接挂死占据线程与句柄
    * 下载完按 Content-Length 校验字节数，对不上自动重下
    * 成功后 os.replace 原子落盘，并清掉模型目录里的 .cache / .lock / .incomplete
    * 取消时立刻中断并删除 .part；失败时保留 .part 供下次续传（启动时会清过期残留）
    """
    progress = Signal(str)
    stat = Signal(int, float)  # 百分比、实时字节/秒
    done = Signal(bool, str)

    CHUNK = 256 * 1024
    TRIES = 3
    CONNECT_TIMEOUT = 15
    READ_TIMEOUT = 45

    def __init__(self, key: str, parent=None):
        super().__init__(parent)
        self.key = key
        self._stop = False
        self._got = 0
        self._total = 0
        self._speed = 0.0
        self._last_t = 0.0
        self._last_got = 0
        self._last_emit = 0.0
        self._parts: list[Path] = []

    def cancel(self):
        self._stop = True

    # ------------------------------------------------------------ 内部工具
    def _check_stop(self):
        if self._stop:
            raise DownloadCancelled()

    def _sleep(self, seconds: float):
        """可被取消打断的等待。"""
        t0 = time.monotonic()
        while time.monotonic() - t0 < seconds:
            self._check_stop()
            time.sleep(0.15)

    def _report(self, absolute: int):
        now = time.monotonic()
        if now - self._last_emit < 0.15:
            return
        dt = max(0.01, now - self._last_t)
        self._speed = max(0.0, (absolute - self._last_got) / dt)
        pct = int(min(99, absolute * 100 / self._total)) if self._total else 0
        self.stat.emit(pct, self._speed)
        self._last_emit, self._last_t, self._last_got = now, now, absolute

    @staticmethod
    def _sweep(root: Path):
        """清掉模型目录里的 huggingface 缓存目录与锁文件。"""
        import shutil

        try:
            for p in list(root.glob("*.lock")) + list(root.glob("*.incomplete")):
                try:
                    p.unlink()
                except OSError:
                    pass
            for cache in [root / ".cache"] + list(root.glob("*/.cache")):
                if cache.is_dir():
                    shutil.rmtree(cache, ignore_errors=True)
        except Exception:
            log("模型目录清扫失败：\n" + traceback.format_exc())

    def _head(self, session, url: str, name: str):
        h = session.head(url, allow_redirects=True,
                         timeout=(self.CONNECT_TIMEOUT, self.READ_TIMEOUT))
        if h.status_code == 404:
            return None
        if h.status_code >= 400:
            raise RuntimeError(f"HTTP {h.status_code}：{name}")
        return int(h.headers.get("Content-Length") or 0)

    def _fetch_once(self, session, url: str, dest: Path, part: Path, size: int) -> int:
        """下单个文件，返回最终字节数；.part 已存在则从断点续传。"""
        self._check_stop()
        have = part.stat().st_size if part.exists() else 0
        if have and size and have > size:
            have = 0
        if have == size and size:
            return have
        headers = {"Range": f"bytes={have}-"} if have else {}
        with session.get(url, stream=True, headers=headers,
                         timeout=(self.CONNECT_TIMEOUT, self.READ_TIMEOUT)) as r:
            if have and r.status_code == 206:
                mode = "ab"
                expect = size or (int(r.headers.get("Content-Length") or 0) + have)
            else:
                r.raise_for_status()
                mode = "wb"
                have = 0
                expect = int(r.headers.get("Content-Length") or size or 0)
            r.raise_for_status()
            written = have
            with open(part, mode) as f:
                for chunk in r.iter_content(self.CHUNK):
                    self._check_stop()
                    if not chunk:
                        continue
                    f.write(chunk)
                    written += len(chunk)
                    self._report(self._got + written)
        if expect and written != expect:
            raise IOError(f"{dest.name} 只下到 {written / 1024 ** 2:.1f} MB，"
                          f"应为 {expect / 1024 ** 2:.1f} MB")
        return written

    def _download_one(self, session, url: str, dest: Path, part: Path, size: int):
        if size and dest.exists() and dest.stat().st_size == size:
            return size            # 已经有完整文件，跳过重下
        last = None
        for i in range(self.TRIES):
            self._check_stop()
            try:
                written = self._fetch_once(session, url, dest, part, size)
                try:
                    os.replace(part, dest)
                except PermissionError:
                    raise RuntimeError(
                        f"{dest.name} 正被其它程序占用，请关闭正在使用该模型的窗口或"
                        f"本软件的另一实例后重试")
                return written or size
            except DownloadCancelled:
                raise
            except Exception as e:
                last = e
                log(f"模型下载出错（{dest.name}，第 {i + 1}/{self.TRIES} 次）：{e}")
                if i + 1 < self.TRIES:
                    self.progress.emit(f"{dest.name} 下载中断，正在重试…")
                    self._sleep(1.5 * (2 ** i))
        raise RuntimeError(f"{dest.name} 下载失败：{last}")

    # ------------------------------------------------------------ VibeVoice 多线路
    def _vibe_order(self):
        """按用户选定的线路排在最前，其余按魔搭→镜像→官方兜底。"""
        start = 0
        try:
            start = int(Config().get("vibe_source", 0) or 0)
        except Exception:
            start = 0
        start = max(0, min(start, len(VIBE_SOURCES) - 1))
        return [VIBE_SOURCES[start]] + [s for i, s in enumerate(VIBE_SOURCES) if i != start]

    def _vibe_plan(self, session, names, base, tag):
        """列出这条线路能拿到的文件；缺配置文件就从魔搭按文件补。"""
        from urllib.parse import quote

        out, missing = [], []
        for name in names:
            self._check_stop()
            size = self._head(session, base + quote(name), name)
            if size is None:
                missing.append(name)
            else:
                out.append((name, base + quote(name), size))
        for name in missing:
            if name not in VIBE_ONLY_MS:
                raise RuntimeError(f"「{tag}」缺文件 {name}")
            size = self._head(session, VIBE_BASE + quote(name), name)
            if size is None:
                raise RuntimeError(f"{name} 在所有线路都取不到")
            out.append((name, VIBE_BASE + quote(name), size))
        return out, missing

    def _download_vibe(self, session, names, root):
        """依次尝试三条线路，整条不通就自动换下一条。"""
        last = None
        direct = False
        for tag, base, _short in self._vibe_order():
            while True:
                self._check_stop()
                try:
                    entries, filled = self._vibe_plan(session, names, base, tag)
                    self._total = sum(s for _n, _u, s in entries)
                    self._check_space(root, self._total)
                    extra = (f"，{len(filled)} 个配置文件从魔搭补" if filled else "")
                    self.progress.emit(
                        f"正在从「{tag}」下载 {len(entries)} 个文件，"
                        f"共 {self._total / 1024 ** 2:.0f} MB{extra}…")
                    self._got = 0
                    self._last_t = time.monotonic()
                    self._last_got = 0
                    self._last_emit = 0.0
                    for name, url, size in entries:
                        self._check_stop()
                        dest = root / name
                        part = Path(str(dest) + ".part")
                        self._parts.append(part)
                        got = self._download_one(session, url, dest, part, size) or 0
                        self._got += got or size
                        self._report(self._got)
                    return
                except DownloadCancelled:
                    raise
                except Exception as e:
                    if "proxy" in str(e).lower() and not direct:
                        # 系统里配了走不通的代理，改直连再试同一条线路
                        log(f"走系统代理失败，改为直连：{e}")
                        session.trust_env = False
                        direct = True
                        continue
                    last = e
                    log(f"线路「{tag}」不可用，换下一条：{e}")
                    self.progress.emit(f"「{tag}」不通，自动换下一条线路…")
                    break
        raise RuntimeError(f"三条线路都没下成功：{last}")

    def _check_space(self, root: Path, total: int):
        need = total + 64 * 1024 * 1024
        try:
            import shutil

            free = shutil.disk_usage(str(root)).free
            if free < need:
                raise RuntimeError(
                    f"磁盘空间不足：需要 {need / 1024 ** 3:.1f} GB，"
                    f"当前剩余 {free / 1024 ** 3:.1f} GB")
        except RuntimeError:
            raise
        except Exception:
            pass

    # ------------------------------------------------------------ 主流程
    def run(self):
        import requests
        from urllib.parse import quote

        session = None
        part_files = []
        try:
            repo = ("csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
                    if self.key == "sense" else
                    ("microsoft/VibeVoice-ASR" if self.key == "vibe"
                     else f"Systran/faster-whisper-{self.key}"))
            if self.key == "sense":
                root = SENSE_DIR
            elif self.key == "vibe":
                root = VIBE_DIR
            else:
                root = WHISPER_DIR / self.key
            names = MODEL_FILES.get(self.key, [])
            root.mkdir(parents=True, exist_ok=True)
            session = requests.Session()
            session.headers.update({"User-Agent": "ShiYinChengZi/2.0"})

            if self.key == "vibe":
                self._download_vibe(session, names, root)
                self._sweep(root)
                self.stat.emit(100, self._speed)
                self.done.emit(True, "下载完成")
                return

            base = MIRROR + "/" + repo + "/resolve/main/"

            def plan(sess):
                out = []
                for name in names:
                    self._check_stop()
                    size = self._head(sess, base + quote(name), name)
                    if size is not None:
                        out.append((name, base + quote(name), size))
                return out

            try:
                entries = plan(session)
            except Exception as e:
                # 系统里配了走不通的代理时，临时直连再试一次
                if "proxy" not in str(e).lower():
                    raise
                log(f"走系统代理失败，改为直连下载：{e}")
                session = requests.Session()
                session.trust_env = False
                session.headers.update({"User-Agent": "ShiYinChengZi/2.0"})
                entries = plan(session)
            if not entries:
                raise RuntimeError("下载源没有返回模型文件，请稍后重试")

            self._total = sum(s for _n, _u, s in entries)
            need = self._total + 64 * 1024 * 1024
            try:
                import shutil

                free = shutil.disk_usage(str(root)).free
                if free < need:
                    raise RuntimeError(
                        f"磁盘空间不足：需要 {need / 1024 ** 3:.1f} GB，"
                        f"当前剩余 {free / 1024 ** 3:.1f} GB")
            except RuntimeError:
                raise
            except Exception:
                pass

            self.progress.emit(
                f"正在下载 {len(entries)} 个文件，共 {self._total / 1024 ** 2:.0f} MB…")
            self._got = 0
            self._last_t = time.monotonic()
            self._last_got = 0
            self._last_emit = 0.0

            for name, url, size in entries:
                self._check_stop()
                dest = root / name
                part = Path(str(dest) + ".part")
                part_files.append(part)
                got = self._download_one(session, url, dest, part, size) or 0
                self._got += got or size
                self._report(self._got)

            self._sweep(root)
            self.stat.emit(100, self._speed)
            self.done.emit(True, "下载完成")
        except DownloadCancelled:
            for p in part_files + self._parts:
                try:
                    if p.exists():
                        p.unlink()
                except OSError:
                    pass
            self.done.emit(False, "下载已取消")
        except Exception as e:
            if self._stop:
                self.done.emit(False, "下载已取消")
            else:
                log("模型下载失败：\n" + traceback.format_exc())
                self.done.emit(False, f"下载失败：{e}")
        finally:
            if session is not None:
                session.close()


class GpuWarm(QThread):
    """启动时探一次 GPU 状态。

    注意：这里**不能在主进程 import torch**。一旦 import，torch\\lib\\*.dll 就被锁住，
    之后「重新安装 GPU 组件」会一直报文件被占用。统一交给 gpu_pack.torch_state()，
    由它起子进程去测。
    """
    ready = Signal(str)

    def run(self):
        try:
            st = gpu_pack.torch_state(deep=True)
            if st.get("cuda"):
                self.ready.emit(f"GPU 就绪 · {st.get('name') or 'CUDA'}")
            elif st.get("installed"):
                self.ready.emit("GPU 不可用 · 自动用 CPU")
            else:
                self.ready.emit("GPU 未安装 · 使用 CPU")
        except Exception:
            self.ready.emit("GPU 不可用 · 自动用 CPU")


# ----------------------------------------------------------------- 智能纠错
class FixDialog(QDialog):
    def __init__(self, config: Config, parent=None):
        super().__init__(parent)
        self.setWindowTitle("智能纠错")
        self.setMinimumWidth(460)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 16, 18, 14)
        lay.setSpacing(10)

        tip = QLabel("每行一条替换规则，写成「识别错的=改成对的」，例如：\n"
                     "虎口=湖口\n份本=副本\n只替换你写的词，不会乱改其它内容。")
        tip.setWordWrap(True)
        lay.addWidget(tip)

        self.ed_rules = QPlainTextEdit()
        self.ed_rules.setPlaceholderText("错词=正确词\n一行一条")
        self.ed_rules.setFixedHeight(170)
        self.ed_rules.setStyleSheet(
            f"QPlainTextEdit {{ background: {C['panel2']}; border: 1px solid {C['line2']};"
            f" border-radius: 8px; padding: 8px; color: {C['text']}; font-size: 12.5px; }}")
        saved = config.get("fix_rules", [])
        lines = []
        for item in saved if isinstance(saved, list) else []:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                lines.append(f"{item[0]}={item[1]}")
        self.ed_rules.setPlainText("\n".join(lines))
        lay.addWidget(self.ed_rules)

        self.ck_clean = QCheckBox("清理口语词（句首/标点前的 嗯、呃、啊、哎）")
        self.ck_clean.setChecked(bool(config.get("fix_clean", True)))
        self.ck_punct = QCheckBox("规范标点（合并重复标点、句末补句号）")
        self.ck_punct.setChecked(bool(config.get("fix_punct", True)))
        lay.addWidget(self.ck_clean)
        lay.addWidget(self.ck_punct)

        btns = QDialogButtonBox()
        ok = btns.addButton("应用纠错", QDialogButtonBox.AcceptRole)
        ok.setObjectName("primary")
        cancel = btns.addButton("取消", QDialogButtonBox.RejectRole)
        cancel.setObjectName("ghost")
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        lay.addWidget(btns)

    def rules(self):
        out = []
        for line in self.ed_rules.toPlainText().splitlines():
            line = line.strip()
            if not line:
                continue
            for sep in ("=>", "→", "＝", "="):
                if sep in line:
                    a, b = line.split(sep, 1)
                    a, b = a.strip(), b.strip()
                    if a:
                        out.append((a, b))
                    break
        return out

    def flags(self):
        return self.ck_clean.isChecked(), self.ck_punct.isChecked()


# ----------------------------------------------------------------- 模型库（页内）
class ModelsPage(QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        self.worker: Optional[ModelDownload] = None
        self.dep_link: Optional[QPushButton] = None
        self.btn_vibe_src: Optional[QPushButton] = None
        self.active_key: Optional[str] = None
        self.prog = {}
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 4, 0, 0)
        v.setSpacing(12)

        head = QHBoxLayout()
        tip = label("模型都放在软件目录 models 下，跟着软件走、不占系统盘。删掉某个模型再回到本页，"
                    "会自动识别成「未安装」，点「下载」即可补齐；也可自己下载后按路径手动放入。", "hint")
        tip.setWordWrap(True)
        head.addWidget(tip, 1)
        r = QPushButton("刷新模型")
        r.setObjectName("ghost")
        r.setCursor(Qt.PointingHandCursor)
        r.setToolTip("重新检查本地模型状态，同时联网同步一次 GitHub 星标")
        r.clicked.connect(self.sync_stars)
        self.btn_refresh = r
        head.addWidget(r)
        b = QPushButton("打开 models 目录")
        b.setObjectName("ghost")
        b.setCursor(Qt.PointingHandCursor)
        b.clicked.connect(lambda: _open_dir(WHISPER_DIR.parent))
        head.addWidget(b)
        v.addLayout(head)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.NoFrame)
        holder = QWidget()
        holder.setStyleSheet("background: transparent;")
        self.vbox = QVBoxLayout(holder)
        self.vbox.setContentsMargins(0, 0, 8, 0)
        self.vbox.setSpacing(8)
        self.scroll.setWidget(holder)
        v.addWidget(self.scroll, 1)

        self.rows: dict[str, tuple] = {}
        self.link_lbs: dict[str, QLabel] = {}
        self.star_meta: dict[str, list] = {}
        raw = self.win.config.get("github_stars", {})
        self.stars = raw if isinstance(raw, dict) else {}
        try:
            self.star_at = int(self.win.config.get("github_stars_at", 0) or 0)
        except Exception:
            self.star_at = 0
        for key, name, desc, mb in SPECS:
            info = MODEL_INFO[key]
            self._add_row(key, name, f"{name} · {key}", mb, info,
                          f"models\\whisper\\{key}")
        self._add_row("sense", "SenseVoice", "SenseVoice 中文增强", 894,
                      MODEL_INFO["sense"], "models\\sensevoice")
        self._add_row("vibe", "VibeVoice", "VibeVoice-ASR 8B", 15890,
                      MODEL_INFO["vibe"], "models\\vibevoice")
        self.vbox.addStretch(1)
        self.refresh()

    def _add_row(self, key, name, title, mb, info, path_hint):
        row = Card(margins=(18, 13, 18, 12), spacing=7)
        top = QHBoxLayout()
        top.setSpacing(8)
        title_lb = QLabel(title)
        title_lb.setObjectName("modelTitle")
        top.addWidget(title_lb)
        pill = QLabel(info["tag"])
        pill.setObjectName("pillAccent")
        top.addWidget(pill)
        size_lb = QLabel(f"{mb} MB" if mb < 1024 else f"{mb / 1024:.1f} GB")
        size_lb.setObjectName("modelMeta")
        top.addWidget(size_lb)
        self._add_star_badges(top, key)
        if key == "vibe":
            link = QPushButton("缺组件 · 点此安装 →")
            link.setObjectName("depLink")
            link.setCursor(Qt.PointingHandCursor)
            link.setFixedHeight(24)
            link.setToolTip("运行组件还没装，点这里去设置页安装（约 300 MB）")
            link.clicked.connect(self._goto_runtime)
            top.addWidget(link, 0, Qt.AlignVCenter)
            self.dep_link = link
            self._paint_dep_link()
        top.addStretch(1)
        if key == "vibe":
            src = QPushButton()
            src.setObjectName("vibeSrc")
            src.setCursor(Qt.PointingHandCursor)
            src.setFixedHeight(28)
            src.setToolTip("换下载线路：魔搭文件最全（默认）；镜像、官方更快，但缺 3 个配置文件，"
                           "会自动从魔搭按文件补，不影响结果")
            src.clicked.connect(self._pick_vibe_source)
            top.addWidget(src)
            self.btn_vibe_src = src
            self._paint_vibe_source()
        state = label("", "tiny")
        state.setMinimumWidth(66)
        state.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        top.addWidget(state)
        btn = QPushButton("下载")
        btn.setObjectName("ghost")
        btn.setCursor(Qt.PointingHandCursor)
        btn.setMinimumWidth(84)
        btn.setMinimumHeight(30)
        btn.clicked.connect(lambda _=False, k=key: self.download(k))
        top.addWidget(btn)
        row.box.addLayout(top)

        prog_box = QFrame()
        prog_box.setStyleSheet("background: transparent; border: none;")
        ph = QHBoxLayout(prog_box)
        ph.setContentsMargins(0, 0, 0, 1)
        ph.setSpacing(10)
        bar = QProgressBar()
        bar.setRange(0, 100)
        bar.setValue(0)
        bar.setTextVisible(False)
        bar.setFixedHeight(7)
        speed = QLabel("0% · 0 B/s")
        speed.setObjectName("tiny")
        speed.setMinimumWidth(118)
        speed.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        ph.addWidget(bar, 1)
        ph.addWidget(speed)
        prog_box.hide()
        row.box.addWidget(prog_box)

        desc = label(info["desc"], "tiny")
        desc.setObjectName("modelDesc")
        desc.setWordWrap(True)
        desc.setContentsMargins(0, 2, 0, 1)
        row.box.addWidget(desc)

        chips = label(
            f"语言 {info['langs']}　·　速度 {info['speed']}　·　{info['vram']}"
            f"　·　适合 {info['best']}　·　{path_hint}", "tiny")
        chips.setObjectName("modelMeta")
        chips.setWordWrap(True)
        chips.setContentsMargins(0, 1, 0, 1)
        row.box.addWidget(chips)

        links = QLabel()
        links.setObjectName("modelMeta")
        links.setTextFormat(Qt.RichText)
        links.setOpenExternalLinks(True)
        links.setWordWrap(True)
        links.setContentsMargins(0, 2, 0, 0)
        row.box.addWidget(links)
        self.link_lbs[key] = links

        self.vbox.addWidget(row)
        self.rows[key] = (state, btn, bar, title, row)
        self.prog[key] = (prog_box, bar, speed)

    def _add_star_badges(self, top: QHBoxLayout, key: str):
        group = STAR_GROUPS.get("vibe" if key == "vibe" else
                                ("sense" if key == "sense" else "whisper"), [])
        holder = QWidget()
        holder.setStyleSheet("background: transparent; border: none;")
        h = QHBoxLayout(holder)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(6)
        meta = []
        for repo_key, tag, url in group:
            lb = QLabel()
            lb.setObjectName("starBadge")
            lb.setTextFormat(Qt.RichText)
            lb.setOpenExternalLinks(True)
            lb.setCursor(Qt.PointingHandCursor)
            lb.setAlignment(Qt.AlignCenter)
            lb.setFixedHeight(25)
            h.addWidget(lb, 0, Qt.AlignVCenter)
            meta.append((repo_key, tag, url, lb, True))
        self.star_meta[key] = meta
        top.addWidget(holder)
        self._refresh_stars()

    def _refresh_stars(self):
        labels = {
            "openai": "OpenAI Whisper", "faster": "faster-whisper",
            "sense": "FunAudioLLM/SenseVoice", "vibe": "microsoft/VibeVoice",
        }
        synced = ""
        if self.star_at:
            synced = time.strftime("%Y-%m-%d %H:%M", time.localtime(self.star_at))
        for entries in self.star_meta.values():
            for repo_key, tag, url, lb, show_tag in entries:
                n = self.stars.get(repo_key)
                count = github_stars.fmt_stars(n) if n else "—"
                name = labels.get(repo_key, repo_key)
                tip = (f"{name} · {int(n):,} 个 GitHub 星标"
                       if n else f"{name} · GitHub 星标尚未同步")
                if synced:
                    tip += f"\n上次同步：{synced}"
                tip += "\n点击打开 GitHub 仓库"
                lb.setToolTip(tip)
                extra = (f' <span style="color:{C["sub2"]}; font-size:9px;">{tag}</span>'
                         if show_tag else "")
                lb.setText(
                    f'<a href="{url}" style="color:{C["text"]}; text-decoration:none;">'
                    f'<span style="color:#F5A623;">★</span> '
                    f'<span style="font-weight:600;">{count}</span>{extra}</a>')
                lb.setStyleSheet(
                    f"QLabel#starBadge {{ background: {C['panel2']};"
                    f" border: 1px solid {C['line']}; border-radius: 8px;"
                    f" padding: 0 8px; font-size: 12px; }}")

    def set_stars(self, data: dict, at: int = 0):
        if isinstance(data, dict):
            for k in ("openai", "faster", "sense", "vibe"):
                if data.get(k):
                    self.stars[k] = int(data[k])
        if at:
            self.star_at = int(at)
        self._refresh_stars()

    def _installed(self, key: str) -> bool:
        if key == "sense":
            return asr.sense_installed()
        if key == "vibe":
            return asr.vibe_installed()
        return asr.whisper_installed(key)

    def sync_stars(self):
        """点一次：重查本地模型状态 + 发一轮 GitHub 星标请求。"""
        self.refresh()
        btn = getattr(self, "btn_refresh", None)
        if btn is not None:
            btn.setText("同步中…")
            btn.setEnabled(False)
        try:
            self.win._sync_stars(force=True)
        except Exception as e:
            log(f"星标同步发起失败：{e}")
            self.star_sync_done(-1)

    def star_sync_done(self, got: int = 0):
        btn = getattr(self, "btn_refresh", None)
        if btn is not None:
            btn.setText("刷新模型")
            btn.setEnabled(True)
        self.refresh()
        if getattr(self.win, "_lb_footer", None) is None:
            return
        head = f"模型库 · {self._done_count()}/{len(self.rows)} 已安装"
        if got > 0 and self.star_at:
            stamp = time.strftime("%H:%M", time.localtime(self.star_at))
            self.win._status(f"{head} · 星标已同步 {stamp}")
        else:
            self.win._status(f"{head} · 星标同步失败（网络不通）")

    def _done_count(self) -> int:
        return sum(1 for k in self.rows if self._installed(k))

    # ---- 模型卡按钮配色：未下载=淡黄底黄边，已就绪=淡青底青边
    @staticmethod
    def _btn_qss(kind: str) -> str:
        light = theme.is_light()
        if kind == "idle":
            bg, bd, fg = (("#FFF8E9", "#E9B45C", "#9A610B") if light else
                          ("rgba(240,169,60,0.10)", "rgba(240,169,60,0.55)", "#E9A23B"))
        elif kind == "ready":
            bg, bd, fg = (("#EDFAF6", "#63C7B3", "#0B7A66") if light else
                          ("rgba(15,169,143,0.12)", "rgba(15,169,143,0.60)", "#3FC9AF"))
        else:                      # busy：下载中 / 取消
            bg, bd, fg = (("#FFFFFF", "#D8DEE6", "#7A8794") if light else
                          ("rgba(255,255,255,0.04)", "rgba(255,255,255,0.18)", "#9AA7B4"))
        return (f"QPushButton {{ background: {bg}; color: {fg};"
                f" border: 1px solid {bd}; border-radius: 9px;"
                f" padding: 0 16px; font-weight: 600; }}"
                f"QPushButton:disabled {{ background: {bg}; color: {fg};"
                f" border: 1px solid {bd}; }}")

    def _paint_model_btn(self, state: QLabel, btn: QPushButton, ok: bool, miss=None,
                         busy: bool = False):
        """按「未下载 / 已就绪 / 缺组件 / 下载中」给状态字和按钮上色。"""
        light = theme.is_light()
        if busy:
            btn.setStyleSheet(self._btn_qss("busy"))
            return
        if ok:
            btn.setStyleSheet(self._btn_qss("ready"))
            if miss:
                state.setStyleSheet("color: #D08A15;" if light else "color: #E9A23B;")
            else:
                state.setStyleSheet(f"color: {'#0B7A66' if light else '#3FC9AF'};")
        else:
            btn.setStyleSheet(self._btn_qss("idle"))
            state.setStyleSheet(f"color: {'#9A610B' if light else '#E9A23B'};")

    def refresh(self):
        model_scan.invalidate()
        self._refresh_links()
        self._refresh_stars()
        self._paint_dep_link()
        done = self._done_count()
        busy = bool(self.worker and self.worker.isRunning())
        miss = vibe_pack.missing() if "vibe" in self.rows else []
        if self.dep_link is not None:
            self.dep_link.setVisible(bool(miss))
        if self.btn_vibe_src is not None:
            self.btn_vibe_src.setEnabled(not busy)
        for key, (state, btn, bar, _title, _row) in self.rows.items():
            ok = self._installed(key)
            actual = self._actual_path(key)
            box, _bar, _spd = self.prog[key]
            if key == "vibe" and ok and miss:
                state.setText("已安装")
                state.setToolTip("模型已就绪，还缺运行组件：" + "、".join(miss)
                                 + "\n点左边「缺组件 · 点此安装」到设置页装（约 300 MB）")
                btn.setText("已就绪")
                btn.setEnabled(False)
                self._paint_model_btn(state, btn, True, miss)
                box.hide()
            elif ok:
                state.setText("已安装")
                btn.setText("已就绪")
                btn.setEnabled(False)
                state.setToolTip(f"实际识别路径：\n{actual}" if actual else "已安装")
                self._paint_model_btn(state, btn, True)
                box.hide()
            else:
                state.setText("未安装")
                btn.setText("下载")
                btn.setEnabled(not busy)
                tip = "没有找到模型文件，点「下载」自动补齐"
                if key == "vibe":
                    tip = ("VibeVoice 权重约 15.5 GB，支持断点续传。"
                           "\n装好权重后，运行组件在「设置 → 运行组件」里装。")
                state.setToolTip(tip)
                self._paint_model_btn(state, btn, False)
                if not (self.worker and self.worker.isRunning() and self.active_key == key):
                    box.hide()
        if getattr(self.win, "_lb_footer", None) is not None:
            self.win._status(f"模型库 · {done}/{len(self.rows)} 已安装")

    def _actual_path(self, key: str) -> str:
        try:
            if key == "sense":
                p = asr.sense_paths()
                return str(p[0]) if p else ""
            if key == "vibe":
                p = model_scan.vibe_paths()
                return str(p) if p else ""
            p = asr.whisper_model_path(key)
            return str(p) if p else ""
        except Exception:
            return ""

    def _refresh_links(self):
        for key, lb in self.link_lbs.items():
            parts = [f'<a href="{url}" style="color:{C["accent"]};'
                     f' text-decoration:none;">{text}</a>'
                     for text, url in MODEL_LINKS.get(key, [])]
            lb.setText(f'<span style="color:{C["sub2"]};">来源：</span>'
                       + "&nbsp;&nbsp;·&nbsp;&nbsp;".join(parts))
            lb.setToolTip("\n".join(url for _t, url in MODEL_LINKS.get(key, [])))

    def showEvent(self, e):
        super().showEvent(e)
        self.refresh()
        if getattr(self.win, "_lb_footer", None) is not None:
            self.win._refresh_combos()

    def focus_key(self, key: str):
        if key not in self.rows:
            return
        self.scroll.ensureWidgetVisible(self.rows[key][4], 0, 20)

    def _paint_dep_link(self):
        """缺组件提示：浅色用琥珀底、深色用半透明琥珀，跟着主题走。"""
        link = getattr(self, "dep_link", None)
        if link is None:
            return
        if theme.is_light():
            sheet = ("QPushButton#depLink { background: #FFF8EC; border: 1px solid #F0D3A0;"
                     " border-radius: 9px; color: #C8811A; font-size: 12px; padding: 0 9px; }"
                     "QPushButton#depLink:hover { background: #FDF1DC; border-color: #D08A15; }")
        else:
            sheet = ("QPushButton#depLink { background: rgba(208,138,21,0.14);"
                     " border: 1px solid rgba(240,169,60,0.45); border-radius: 9px;"
                     " color: #E9A23B; font-size: 12px; padding: 0 9px; }"
                     "QPushButton#depLink:hover { background: rgba(208,138,21,0.24);"
                     " border-color: #E9A23B; }")
        link.setStyleSheet(sheet)

    def _goto_runtime(self):
        """去设置页的「运行组件」标签页。"""
        self.win._goto_runtime()

    def _vibe_source_idx(self) -> int:
        try:
            i = int(self.win.config.get("vibe_source", 0) or 0)
        except Exception:
            i = 0
        return max(0, min(i, len(VIBE_SOURCES) - 1))

    def _paint_vibe_source(self):
        btn = getattr(self, "btn_vibe_src", None)
        if btn is None:
            return
        name, _base, short = VIBE_SOURCES[self._vibe_source_idx()]
        btn.setText(f"线路 · {short}")
        btn.setToolTip(f"当前下载线路：{name}\n点击可换线路；已下载的部分不会重下")
        if theme.is_light():
            sheet = (f"QPushButton#vibeSrc {{ background: transparent; border: 1px solid {C['line']};"
                     " border-radius: 8px; color: #6B7887; font-size: 12px; padding: 0 10px; }"
                     f"QPushButton#vibeSrc:hover {{ border-color: {C['accent']}; color: {C['accent']}; }}"
                     "QPushButton#vibeSrc:disabled { color: #A9B4C0; }")
        else:
            sheet = ("QPushButton#vibeSrc { background: transparent; border: 1px solid rgba(255,255,255,0.16);"
                     " border-radius: 8px; color: #9AA7B4; font-size: 12px; padding: 0 10px; }"
                     "QPushButton#vibeSrc:hover { border-color: #3FC9AF; color: #3FC9AF; }"
                     "QPushButton#vibeSrc:disabled { color: #5F6B78; }")
        btn.setStyleSheet(sheet)
        btn.setMinimumWidth(88)

    def _pick_vibe_source(self):
        menu = QMenu(self)
        menu.setStyleSheet("QMenu { padding: 6px; }")
        menu.addAction("　下载线路（点一条即记住，下次下载生效）").setEnabled(False)
        menu.addSeparator()
        cur = self._vibe_source_idx()
        for i, (name, _base, _short) in enumerate(VIBE_SOURCES):
            extra = "" if i == 0 else "　（缺 3 个配置文件，自动从魔搭补）"
            act = menu.addAction(("✓ " if i == cur else "　 ") + name + extra)
            act.triggered.connect(lambda _=False, k=i: self._set_vibe_source(k))
        btn = self.btn_vibe_src
        menu.exec(btn.mapToGlobal(btn.rect().bottomLeft()))

    def _set_vibe_source(self, idx: int):
        self.win.config.set("vibe_source", int(idx))
        self.win.config.save()
        self._paint_vibe_source()
        self.refresh()
        self.win._status(f"VibeVoice 下载线路已切到「{VIBE_SOURCES[idx][0]}」，下次下载生效")

    def download(self, key: str):
        if self.worker and self.worker.isRunning():
            if self.active_key == key:
                self.worker.cancel()
                state, btn, _bar, _title, _row = self.rows[key]
                state.setText("正在取消")
                btn.setText("正在取消…")
                btn.setEnabled(False)
                btn.setStyleSheet(self._btn_qss("busy"))
                self.win._status("正在取消下载…")
            return
        state, btn, bar, title, _row = self.rows[key]
        prog_box, bar, speed = self.prog[key]
        prog_box.show()
        bar.setValue(0)
        speed.setText("0% · 0 B/s")
        state.setText("下载中")
        state.setStyleSheet(f"color: {C['sub']};")
        btn.setText("取消")
        btn.setEnabled(True)
        btn.setStyleSheet(self._btn_qss("busy"))
        self.active_key = key
        self.win._status(f"正在下载 {title}…")
        self.worker = ModelDownload(key, self)
        self.worker.progress.connect(self.win._status)
        self.worker.stat.connect(lambda pct, bps, k=key: self._stat(k, pct, bps))
        self.worker.done.connect(lambda ok, msg: self._done(key, ok, msg))
        self.worker.start()

    def _stat(self, key: str, pct: int, bps: float):
        if key not in self.prog:
            return
        prog_box, bar, speed = self.prog[key]
        pct = int(max(0, min(100, pct)))
        bar.setValue(pct)
        speed.setText(f"{pct}% · {_fmt_speed(bps)}")

    def _done(self, key, ok, msg):
        state, btn, bar, title, _row = self.rows[key]
        prog_box, _bar, _speed = self.prog[key]
        prog_box.hide()
        self.active_key = None
        self.refresh()
        self.win._refresh_combos()
        self.win.toast.show_text(f"{msg}，可以开始转写了" if ok else msg)

    def shutdown(self):
        """退出前收尾：取消下载并等线程真正结束，避免文件句柄悬空占住 models 目录。"""
        w = self.worker
        if w is None:
            return
        if w.isRunning():
            w.cancel()
            if not w.wait(8000):
                w.terminate()
                w.wait(1500)
        self.worker = None
        self.active_key = None


class DepInstallWorker(QThread):
    """装 VibeVoice 运行组件（transformers / bitsandbytes 等），窗口不卡。"""

    line = Signal(str)
    done = Signal(bool, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._stop = False

    def cancel(self):
        self._stop = True

    def stopping(self) -> bool:
        return self._stop

    def run(self):
        try:
            ok, msg = vibe_pack.install(line_cb=self.line.emit,
                                        should_stop=lambda: self._stop)
        except Exception as e:
            log("安装 VibeVoice 运行组件失败：\n" + traceback.format_exc())
            ok, msg = False, str(e) or "安装失败"
        if ok:
            msg = "运行组件已装好"
        elif self._stop:
            msg = "已取消安装"
        self.done.emit(ok, msg)


# ----------------------------------------------------------------- 输出记录（页内）
class RecordRow(QFrame):
    clicked = Signal(str)

    def __init__(self, rec: dict, parent=None):
        super().__init__(parent)
        self.rec = rec
        self.setCursor(Qt.PointingHandCursor)
        self.setObjectName("recordRow")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(14, 9, 12, 9)
        lay.setSpacing(8)
        col = QVBoxLayout()
        col.setSpacing(2)
        self.lb_title = QLabel(rec.get("title") or "未命名")
        self.lb_title.setObjectName("recTitle")
        col.addWidget(self.lb_title)
        self.lb_meta = QLabel(self._meta_text(rec))
        self.lb_meta.setObjectName("recMeta")
        meta_row = QHBoxLayout()
        meta_row.setSpacing(5)
        meta_row.addWidget(self.lb_meta)
        marks = self._marks(rec)
        if marks:
            pre = QLabel("已导出")
            pre.setStyleSheet(f"color: {C['sub']}; font-size: 11px;")
            meta_row.addWidget(pre)
            for kind, name in marks:
                meta_row.addWidget(_format_badge(name, kind))
        else:
            meta_row.addWidget(_format_badge("未导出"))
        meta_row.addStretch(1)
        col.addLayout(meta_row)
        lay.addLayout(col, 1)
        eng = rec.get("engine") or ""
        tag = {"sense": "SenseVoice", "vibevoice": "VibeVoice",
               "whisper": "Whisper"}.get(eng) or ("Whisper" if eng else "文件")
        self.lb_tag = QLabel(tag)
        self.lb_tag.setObjectName("recTag")
        lay.addWidget(self.lb_tag)
        self.set_selected(False)

    @staticmethod
    def _marks(rec: dict) -> list[tuple[str, str]]:
        marks = []
        for key, name in (("srt", "SRT"), ("txt", "TXT"), ("ass", "ASS"),
                          ("vtt", "VTT"), ("json", "JSON")):
            if rec.get(key):
                marks.append((key, name))
        last_kind = str(rec.get("last_export_kind") or "").lower()
        if rec.get("last_export") and last_kind and last_kind not in dict(marks):
            marks.append((last_kind, EXPORT_NAMES.get(last_kind, last_kind.upper())))
        return marks

    @staticmethod
    def _meta_text(rec: dict) -> str:
        ts = time.strftime("%m-%d %H:%M", time.localtime(float(rec.get("created", 0))))
        bits = [ts]
        dur = _record_len(rec)
        if dur > 0:
            bits.append(fmt_hms(dur, dur >= 3600))
        n = rec.get("segments", 0)
        if n:
            bits.append(f"{n} 句")
        return " · ".join(bits)

    def set_selected(self, on: bool):
        bg = _accent_soft(0.10) if on else C["panel2"]
        border = C["accent"] if on else C["line"]
        self.setStyleSheet(
            f"QFrame#recordRow {{ background: {bg}; border: 1px solid {border};"
            f" border-radius: 9px; }}")

    def mousePressEvent(self, e):
        self.clicked.emit(self.rec.get("id", ""))
        super().mousePressEvent(e)


class OutputsPage(QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        self.records: list = []
        self.selected_id = ""
        self.rows: dict[str, RecordRow] = {}

        v = QVBoxLayout(self)
        v.setContentsMargins(0, 4, 0, 0)
        v.setSpacing(10)

        # 顶部统计
        stats = QHBoxLayout()
        stats.setSpacing(10)
        self.lb_stat_n = self._stat_card(stats, "记录总数")
        self.lb_stat_dur = self._stat_card(stats, "累计字幕时长")
        self.lb_stat_seg = self._stat_card(stats, "累计句数")
        v.addLayout(stats)

        # 搜索与操作
        bar = QHBoxLayout()
        bar.setSpacing(8)
        self.ed_search = QLineEdit()
        self.ed_search.setPlaceholderText("搜索标题、源文件或内容…")
        self.ed_search.setFixedHeight(32)
        self.ed_search.setMinimumWidth(220)
        self.ed_search.textChanged.connect(self._apply)
        bar.addWidget(self.ed_search, 1)
        self.cmb_filter = Combo()
        self.cmb_filter.addItem("全部记录", "all")
        self.cmb_filter.addItem("已导出文件", "exported")
        self.cmb_filter.addItem("仅转写记录", "transcribe")
        self.cmb_filter.setFixedWidth(132)
        self.cmb_filter.setFixedHeight(32)
        self.cmb_filter.currentIndexChanged.connect(self._apply)
        bar.addWidget(self.cmb_filter)
        b = QPushButton("打开输出目录")
        b.setObjectName("ghost")
        b.setCursor(Qt.PointingHandCursor)
        b.clicked.connect(lambda: _open_dir(OUTPUTS_DIR / "字幕"))
        bar.addWidget(b)
        r = QPushButton("刷新")
        r.setObjectName("ghost")
        r.setCursor(Qt.PointingHandCursor)
        r.clicked.connect(self.refresh)
        bar.addWidget(r)
        v.addLayout(bar)

        split = QSplitter(Qt.Horizontal)
        split.setChildrenCollapsible(False)
        split.setHandleWidth(10)
        v.addWidget(split, 1)

        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        lv.setSpacing(6)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.NoFrame)
        holder = QWidget()
        holder.setStyleSheet("background: transparent;")
        self.list_box = QVBoxLayout(holder)
        self.list_box.setContentsMargins(0, 0, 8, 0)
        self.list_box.setSpacing(6)
        self.list_box.addStretch(1)
        self.scroll.setWidget(holder)
        lv.addWidget(self.scroll, 1)
        self.empty = label("还没有记录。转写完成会自动留一条，导出任意格式后会标上对应格式徽标。", "hint")
        self.empty.setAlignment(Qt.AlignCenter)
        self.empty.setWordWrap(True)
        lv.addWidget(self.empty, 1)
        split.addWidget(left)

        # 详情
        detail = Card(margins=(18, 16, 18, 14), spacing=10)
        detail.setMinimumWidth(360)
        self.detail_title = QLabel("记录详情")
        self.detail_title.setObjectName("strong")
        self.detail_title.setWordWrap(True)
        detail.box.addWidget(self.detail_title)
        self.detail_meta = label("", "tiny")
        self.detail_meta.setWordWrap(True)
        detail.box.addWidget(self.detail_meta)
        self.detail_src = label("", "tiny")
        self.detail_src.setWordWrap(True)
        detail.box.addWidget(self.detail_src)

        export_row = QHBoxLayout()
        export_row.setSpacing(5)
        self.detail_export_prefix = label("导出：", "tiny")
        export_row.addWidget(self.detail_export_prefix)
        self.detail_badge_host = QWidget()
        self.detail_badge_row = QHBoxLayout(self.detail_badge_host)
        self.detail_badge_row.setContentsMargins(0, 0, 0, 0)
        self.detail_badge_row.setSpacing(5)
        export_row.addWidget(self.detail_badge_host)
        export_row.addStretch(1)
        detail.box.addLayout(export_row)

        self.detail_files = label("", "tiny")
        self.detail_files.setWordWrap(True)
        detail.box.addWidget(self.detail_files)

        self.preview = QPlainTextEdit()
        self.preview.setObjectName("recordText")
        self.preview.setReadOnly(True)
        self.preview.setPlaceholderText("选择左侧记录，这里显示逐句文字")
        detail.box.addWidget(self.preview, 1)

        acts1 = QHBoxLayout()
        acts1.setSpacing(8)
        self.btn_continue = QPushButton("载入继续编辑")
        self.btn_continue.setObjectName("ghost")
        self.btn_continue.setCursor(Qt.PointingHandCursor)
        self.btn_continue.clicked.connect(self._continue)
        acts1.addWidget(self.btn_continue)
        acts1.addStretch(1)
        self.btn_del = QPushButton("删除记录")
        self.btn_del.setObjectName("link")
        self.btn_del.setCursor(Qt.PointingHandCursor)
        self.btn_del.clicked.connect(self._delete)
        acts1.addWidget(self.btn_del)
        detail.box.addLayout(acts1)

        split.addWidget(detail)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        split.setSizes([560, 400])

        self._set_detail(None)

    @staticmethod
    def _stat_card(row: QHBoxLayout, caption: str) -> QLabel:
        c = Card(margins=(16, 10, 16, 10), spacing=2)
        c.setMaximumHeight(66)
        val = QLabel("0")
        val.setObjectName("statValue")
        c.box.addWidget(val)
        c.box.addWidget(label(caption, "tiny"))
        row.addWidget(c, 1)
        return val

    def _dir(self) -> Path:
        return OUTPUTS_DIR / "字幕"

    def refresh(self):
        self._dir().mkdir(parents=True, exist_ok=True)
        try:
            hist.scan_exported_files()
        except Exception:
            log("扫描历史文件失败：\n" + traceback.format_exc())
        self.records = hist.all_records()
        total_dur = sum(_record_len(r) for r in self.records)
        total_seg = sum(int(r.get("segments", 0) or 0) for r in self.records)
        self.lb_stat_n.setText(str(len(self.records)))
        self.lb_stat_dur.setText(fmt_hms(total_dur, total_dur >= 3600))
        self.lb_stat_seg.setText(str(total_seg))
        self._apply()
        if getattr(self.win, "_lb_footer", None) is not None:
            self.win._status(f"输出记录 · {len(self.records)} 条")

    def _apply(self):
        key = (self.ed_search.text() or "").strip().lower()
        mode = self.cmb_filter.currentData() or "all"
        shown = []
        for r in self.records:
            if mode == "exported" and not RecordRow._marks(r):
                continue
            if mode == "transcribe" and not r.get("segments"):
                continue
            if key:
                blob = " ".join([str(r.get("title", "")), str(r.get("source", "")),
                                 str(r.get("text", ""))]).lower()
                if key not in blob:
                    continue
            shown.append(r)
        self._rebuild(shown)

    def _rebuild(self, shown: list):
        holder = self.list_box.parentWidget()
        holder.setUpdatesEnabled(False)
        try:
            while self.list_box.count() > 1:
                item = self.list_box.takeAt(0)
                w = item.widget()
                if w is not None:
                    w.hide()
                    w.setParent(None)
                    w.deleteLater()
            self.rows.clear()
            for rec in shown:
                row = RecordRow(rec)
                row.clicked.connect(self._select)
                self.list_box.insertWidget(self.list_box.count() - 1, row)
                self.rows[rec["id"]] = row
            has = bool(shown)
            self.empty.setVisible(not has)
            self.scroll.setVisible(has)
            if self.selected_id and self.selected_id in self.rows:
                self._select(self.selected_id)
            elif shown:
                self._select(shown[0]["id"])
            else:
                self.selected_id = ""
                self._set_detail(None)
        finally:
            holder.setUpdatesEnabled(True)

    def _current(self) -> Optional[dict]:
        for r in self.records:
            if r.get("id") == self.selected_id:
                return r
        return None

    def _select(self, rid: str):
        if rid not in self.rows:
            return
        self.selected_id = rid
        for k, row in self.rows.items():
            row.set_selected(k == rid)
        rec = next((r for r in self.records if r.get("id") == rid), None)
        self._set_detail(rec)

    def _clear_detail_badges(self):
        while self.detail_badge_row.count():
            item = self.detail_badge_row.takeAt(0)
            w = item.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()

    def _set_detail(self, rec: Optional[dict]):
        if not rec:
            self.detail_title.setText("记录详情")
            self.detail_meta.setText("还没有选择记录")
            self.detail_src.setText("")
            self.detail_export_prefix.hide()
            self.detail_badge_host.hide()
            self._clear_detail_badges()
            self.detail_files.setText("")
            self.preview.setPlainText("")
            for b in (self.btn_continue, self.btn_del):
                b.setEnabled(False)
            return
        self.detail_title.setText(rec.get("title") or "未命名")
        eng = "SenseVoice 中文增强" if rec.get("engine") == "sense" else (
            "Whisper" if rec.get("engine") == "whisper" else "历史文件")
        model = rec.get("model") or ""
        created = time.strftime("%Y-%m-%d %H:%M", time.localtime(float(rec.get("created", 0))))
        bits = [created]
        if model and model.strip().lower() not in (
                "sensevoice", "sensevoice 中文增强", eng.strip().lower()):
            bits.append(model)
        dur = _record_len(rec)
        if dur:
            bits.append(f"字幕时长 {fmt_hms(dur, dur >= 3600)}")
        if rec.get("segments"):
            bits.append(f"{rec['segments']} 句")
        used = float(rec.get("seconds", 0) or 0)
        if used:
            bits.append(f"转写 {used:.1f} 秒")
        self.detail_meta.setText(f"{eng} · " + " · ".join(bits))
        self.detail_src.setText(f"源文件：{rec.get('source') or '（无，历史导出文件）'}")

        self.detail_export_prefix.show()
        self.detail_badge_host.show()
        self._clear_detail_badges()
        marks = RecordRow._marks(rec)
        files = []
        if marks:
            for kind, name in marks:
                self.detail_badge_row.addWidget(_format_badge(name, kind))
                p = self._export_path(rec, kind)
                if p:
                    fn = Path(p).name
                    if fn not in files:
                        files.append(fn)
        else:
            self.detail_badge_row.addWidget(_format_badge("未导出"))
        self.detail_files.setText("、".join(files) if files else "可在转写页重新保存")

        lines = []
        for s in rec.get("segs") or []:
            lines.append(f"[{fmt_time(float(s.get('start', 0)))}] {s.get('text', '')}")
        if not lines:
            lines.append(rec.get("text") or "这条记录没有逐句文字，可直接打开导出文件查看。")
        self.preview.setPlainText("\n".join(lines))
        segs = bool(rec.get("segs"))
        self.btn_continue.setEnabled(segs)
        self.btn_del.setEnabled(True)

    @staticmethod
    def _export_path(rec: dict, kind: str) -> str:
        p = rec.get(kind) or ""
        if not p and str(rec.get("last_export_kind") or "").lower() == kind:
            p = rec.get("last_export") or ""
        return p

    def _continue(self):
        rec = self._current()
        if rec:
            self.win.load_record(rec)

    def _delete(self):
        rec = self._current()
        if not rec:
            return
        box = QMessageBox(self)
        box.setWindowTitle("删除记录")
        box.setIcon(QMessageBox.Question)
        box.setText(f"删除记录「{rec.get('title') or '未命名'}」？")
        only = box.addButton("仅删记录", QMessageBox.AcceptRole)
        both = box.addButton("连导出文件一起删", QMessageBox.DestructiveRole)
        cancel = box.addButton("取消", QMessageBox.RejectRole)
        for b in (only, both, cancel):
            b.setMinimumWidth(b.sizeHint().width() + 8)
        box.adjustSize()
        box.exec()
        clicked = box.clickedButton()
        if clicked == only:
            hist.remove(rec["id"])
        elif clicked == both:
            for key in ("txt", "srt"):
                p = rec.get(key) or ""
                try:
                    if p and Path(p).exists():
                        Path(p).unlink()
                except Exception:
                    pass
            hist.remove(rec["id"])
        else:
            return
        self.selected_id = ""
        self.refresh()
        self.win.toast.show_text("记录已删除")



# ----------------------------------------------------------------- 设置（页内）
class ThemeTile(QFrame):
    clicked = Signal(str)

    def __init__(self, mode: str, title: str, sub: str, parent=None):
        super().__init__(parent)
        self.mode = mode
        self.setFixedSize(184, 96)
        self.setCursor(Qt.PointingHandCursor)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(2)
        dark = mode == "dark"
        self.t_title = QLabel(title)
        self.t_title.setStyleSheet(
            f"font-size:13px; font-weight:600; color:{'#E8EDF4' if dark else '#16201D'};")
        self.t_sub = QLabel(sub)
        self.t_sub.setStyleSheet(
            f"font-size:10px; color:{'#8D97A6' if dark else '#5F6D69'};")
        self.t_title.setObjectName("tileTitle")
        self.t_sub.setObjectName("tileSub")
        lay.addWidget(self.t_title)
        lay.addWidget(self.t_sub)
        lay.addStretch(1)
        self.set_active(False)

    def set_active(self, on: bool):
        dark = self.mode == "dark"
        fg = "#E8EDF4" if dark else "#16201D"
        fg2 = "#8D97A6" if dark else "#5F6D69"
        self.setStyleSheet(
            f"ThemeTile {{ background: {'#0C1015' if dark else '#F4F7F6'};"
            f" border: 2px solid {C['accent'] if on else 'transparent'}; border-radius: 10px; }}"
            f"ThemeTile QLabel#tileTitle {{ color: {fg}; font-size: 13px; font-weight: 600;"
            f" background: transparent; }}"
            f"ThemeTile QLabel#tileSub {{ color: {fg2}; font-size: 10px; background: transparent; }}")

    def mousePressEvent(self, e):
        self.clicked.emit(self.mode)


def _gpu_mem_gb() -> float:
    """显卡总显存（GB），取不到返回 0。优先复用已缓存的探测结果，少起子进程。"""
    try:
        from .gpu_profile import detect

        gb = float(detect().get("mem_gb") or 0.0)
        if gb:
            return round(gb, 1)
    except Exception:
        pass
    try:
        import subprocess

        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), timeout=6)
        first = out.decode("utf-8", "ignore").strip().splitlines()[0]
        return round(float(first.strip()) / 1024.0, 1)
    except Exception:
        return 0.0


class PrecisionTile(QFrame):
    """VibeVoice 精度卡片：显存占用条 + 选中描边，点一下即切换。"""

    clicked = Signal(str)

    FILL = {"4bit": "#0FA98F", "8bit": "#F0A93C", "bf16": "#D9534F"}

    def __init__(self, key, name, gb, need, rec, parent=None):
        super().__init__(parent)
        self.key = key
        self.setObjectName("precTile")
        self.setCursor(Qt.PointingHandCursor)
        v = QVBoxLayout(self)
        v.setContentsMargins(14, 10, 14, 11)
        v.setSpacing(5)

        top = QHBoxLayout()
        top.setSpacing(6)
        self.lb_name = QLabel(name)
        top.addWidget(self.lb_name)
        if rec:
            p = QLabel(" 推荐 ")
            p.setObjectName("pillAccent")
            top.addWidget(p)
        top.addStretch(1)
        self.lb_gb = QLabel(f"{gb} GB")
        top.addWidget(self.lb_gb)
        v.addLayout(top)

        self.track = QFrame()
        self.track.setObjectName("precTrack")
        self.track.setFixedHeight(6)
        h = QHBoxLayout(self.track)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(0)
        self.fill = QFrame()
        self.fill.setObjectName("precFill")
        self.fill.setFixedHeight(6)
        h.addWidget(self.fill, max(4, int(float(gb) / 16 * 100)))
        h.addStretch(max(4, int((16 - float(gb)) / 16 * 100)))
        v.addWidget(self.track)

        self.lb_need = QLabel(need)
        v.addWidget(self.lb_need)
        self.set_selected(False)

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self.clicked.emit(self.key)
        super().mousePressEvent(e)

    def set_selected(self, on: bool):
        bg = "rgba(15,169,143,0.06)" if on else C["sub_bg"]
        bd = C["accent"] if on else C["sub_line"]
        wide = "1.5px" if on else "1px"
        self.setStyleSheet(
            f"QFrame#precTile {{ background: {bg}; border: {wide} solid {bd};"
            f" border-radius: 10px; }}")
        self.lb_name.setStyleSheet(
            f"color: {C['accent'] if on else C['text']}; font-size: 14px; font-weight: 600;")
        self.lb_gb.setStyleSheet(
            f"color: {C['accent'] if on else C['sub']}; font-size: 12px; font-weight: 600;")
        self.track.setStyleSheet(
            f"QFrame#precTrack {{ background: {C['panel2']}; border: none; border-radius: 3px; }}")
        self.fill.setStyleSheet(
            f"QFrame#precFill {{ background: {self.FILL.get(self.key, C['accent'])};"
            f" border: none; border-radius: 3px; }}")
        self.lb_need.setStyleSheet(f"color: {C['sub2']}; font-size: 11px;")


class SettingsPage(QWidget):
    TABS = ("基础外观", "运行组件", "关于软件", "关于作者")

    def __init__(self, win):
        super().__init__()
        self.win = win
        self._gpu_worker = None
        self._dep_worker = None
        self._gpu_state = "init"     # init / idle / running / ready / fail
        self._gpu_tag = "cu128"      # 本次操作针对哪一套组件
        self._gpu_best = "cu128"
        self._gpu_info = {}
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 4, 0, 0)
        v.setSpacing(12)

        bar = QFrame()
        bar.setObjectName("segbar")
        bar.setFixedWidth(430)
        hb = QHBoxLayout(bar)
        hb.setContentsMargins(4, 4, 4, 4)
        hb.setSpacing(2)
        self.tab_btns = []
        for i, title in enumerate(self.TABS):
            b = QPushButton(title)
            b.setObjectName("seg")
            b.setCheckable(True)
            b.setAutoExclusive(True)
            b.setCursor(Qt.PointingHandCursor)
            b.setFixedHeight(32)
            b.setMinimumWidth(96)
            b.clicked.connect(lambda _=False, idx=i: self._tab(idx))
            hb.addWidget(b)
            self.tab_btns.append(b)
        hb.addStretch(1)
        v.addWidget(bar)

        self.tabs = QStackedWidget()
        v.addWidget(self.tabs, 1)
        self.tabs.addWidget(self._scroll_page(self._build_base))
        self.tabs.addWidget(self._scroll_page(self._build_runtime))
        self.tabs.addWidget(self._scroll_page(self._build_about_software))
        self.tabs.addWidget(self._scroll_page(self._build_about_author))
        self.tab_btns[0].setChecked(True)
        self.mark()
        # 本页有大量内联色值，切主题后要自己重画一次
        THEME_SIGNAL.changed.connect(self._restyle_theme)

    def _scroll_page(self, builder) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        holder = QWidget()
        holder.setObjectName("alignHolder")
        # 只给 holder 自己透明，别用无选择器的 background 覆盖掉子控件的渐变按钮
        holder.setStyleSheet("QWidget#alignHolder { background: transparent; }")
        lay = QVBoxLayout(holder)
        lay.setContentsMargins(0, 2, 8, 0)
        lay.setSpacing(12)
        builder(lay)
        lay.addStretch(1)
        scroll.setWidget(holder)
        return scroll

    def _tab(self, idx: int):
        self.tabs.setCurrentIndex(idx)
        if 0 <= idx < len(self.tab_btns):
            self.tab_btns[idx].setChecked(True)
        self.tab_btns[idx].setChecked(True)

    # ---- 基础外观
    def _build_base(self, v: QVBoxLayout):
        c1 = Card(margins=(18, 14, 18, 14), spacing=10)
        c1.box.addWidget(label("外观", "label"))
        row = QHBoxLayout()
        row.setSpacing(10)
        self.tile_dark = ThemeTile("dark", "深色", "剪片、夜间更稳")
        self.tile_light = ThemeTile("light", "浅色", "白天清爽、接近参考稿")
        for t in (self.tile_dark, self.tile_light):
            row.addWidget(t)
        row.addSpacing(8)
        tip = label("切换立即生效并记住；右上角图标也能一键切换。", "tiny")
        row.addWidget(tip)
        row.addStretch(1)
        c1.box.addLayout(row)
        self.tile_dark.clicked.connect(self._theme)
        self.tile_light.clicked.connect(self._theme)
        v.addWidget(c1)

        c2 = Card(margins=(18, 14, 18, 14), spacing=10)
        c2.box.addWidget(label("存储", "label"))
        for title, path in (("语音模型", WHISPER_DIR.parent),
                            ("输出字幕", OUTPUTS_DIR / "字幕"),
                            ("输出记录", OUTPUTS_DIR / "history.json"),
                            ("运行日志", Path(__file__).resolve().parents[1] / "logs")):
            r = QHBoxLayout()
            r.setSpacing(10)
            col = QVBoxLayout()
            col.setSpacing(2)
            col.addWidget(label(title, "label"))
            sub = label(str(path), "tiny")
            sub.setWordWrap(True)
            col.addWidget(sub)
            r.addLayout(col, 1)
            b = QPushButton("打开")
            b.setObjectName("ghostFlat")
            b.setCursor(Qt.PointingHandCursor)
            b.setFixedWidth(64)
            target = path.parent if path.name == "history.json" else path
            b.clicked.connect(lambda _=False, p=target: _open_dir(p))
            r.addWidget(b)
            c2.box.addLayout(r)
        v.addWidget(c2)

    # ---- 运行组件（独立标签页，左右两栏）
    def _make_head_rule(self):
        """卡头条下面那根细线：把标题区和内容区切开，卡片才有结构。"""
        ln = QFrame()
        ln.setObjectName("headRule")
        ln.setFixedHeight(1)
        ln.setStyleSheet(f"background: {C['head_rule']}; border: none;")
        self.head_rules.append(ln)
        return ln

    def _apply_card_shadow(self):
        """浅色下给一级卡挂极轻投影，深色必须摘掉（否则发灰发脏）。"""
        conf = C.get("card_shadow")
        for card in (getattr(self, "card_runtime", None),
                     getattr(self, "card_vibe", None)):
            if card is None:
                continue
            if not conf:
                card.setGraphicsEffect(None)
                continue
            blur, dy, color, alpha = conf
            eff = QGraphicsDropShadowEffect(card)
            eff.setBlurRadius(blur)
            eff.setOffset(0, dy)
            c = QColor(color)
            c.setAlpha(alpha)
            eff.setColor(c)
            card.setGraphicsEffect(eff)

    def _build_runtime(self, v: QVBoxLayout):
        self.head_rules = []
        # ================= 左栏：CUDA 加速
        left = Card(margins=(18, 15, 18, 15), spacing=0)
        self.card_runtime = left
        left.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)

        hl = QHBoxLayout()
        hl.setSpacing(8)
        hl.addWidget(label("CUDA 加速", "label"))
        hl.addStretch(1)
        hl.addWidget(label("两块选一块装即可", "tiny"))
        left.box.addLayout(hl)
        left.box.addSpacing(7)
        left.box.addWidget(self._make_head_rule())
        left.box.addSpacing(13)

        # 显卡：名字一行、规格一行（内容在 _gpu_reset_buttons 里填）
        self.lb_gpu_head = label("正在检测显卡…", "label")
        self.lb_gpu_head.setStyleSheet("font-size: 13px; font-weight: 600;")
        left.box.addWidget(self.lb_gpu_head)
        self.lb_gpu_spec = label("", "tiny")
        self.lb_gpu_spec.setStyleSheet(f"color: {C['sub']};")
        left.box.addSpacing(3)
        left.box.addWidget(self.lb_gpu_spec)
        left.box.addSpacing(13)

        self.ln_gpu_top = QFrame()
        self.ln_gpu_top.setFixedHeight(1)
        self.ln_gpu_top.setStyleSheet(f"background: {C['line']}; border: none;")
        left.box.addWidget(self.ln_gpu_top)
        left.box.addSpacing(12)

        # 推荐条：一句话 + 左侧一根青线，不再整块铺底色
        self.gpu_tip = QLabel("正在检测显卡…")
        self.gpu_tip.setWordWrap(True)
        self.gpu_tip.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.gpu_tip.setStyleSheet(
            f"color: {C['accent']}; background: transparent; border: none;"
            f"border-left: 2px solid {C['accent']}; padding: 1px 0 1px 11px;"
            f"font-size: 12px;")
        left.box.addWidget(self.gpu_tip)
        left.box.addSpacing(13)

        # 两套组件各一张小卡：检测到什么卡就推荐哪一行，但两行都能点
        self.gpu_rows = {}
        self._gpu_pick = None      # 手动点选的那一套（None = 跟着安装状态走）
        self.btn_gpu = None
        for tag in ("cu128", "cu118"):
            prof = gpu_pack.PROFILES[tag]
            box = QFrame()
            box.setObjectName("gpuRowBox")
            box.setCursor(Qt.PointingHandCursor)
            box.setToolTip("点一下选中这套组件")
            box.setStyleSheet(
                f"QFrame#gpuRowBox {{ background: {C['sub_bg']};"
                f" border: 1px solid {C['sub_line']}; border-radius: 10px; }}")
            bv = QVBoxLayout(box)
            bv.setContentsMargins(14, 11, 14, 11)
            bv.setSpacing(0)

            top = QHBoxLayout()
            top.setSpacing(8)
            lb_title = label(prof["title"], "label")
            lb_title.setStyleSheet("font-size: 13px; font-weight: 600;")
            lb_tag = label(tag, "tiny")
            top.addWidget(lb_title)
            top.addWidget(lb_tag)
            top.addStretch(1)
            badge = label("", "tiny")
            badge.setMinimumWidth(88)
            badge.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            top.addWidget(badge)
            top.addSpacing(2)
            b = QPushButton("下载")
            b.setObjectName("ghost")
            b.setCursor(Qt.PointingHandCursor)
            b.setFixedHeight(30)
            b.setFixedWidth(78)
            b.clicked.connect(lambda _=False, t=tag: self._gpu_action(t))
            top.addWidget(b)
            bv.addLayout(top)
            bv.addSpacing(7)

            # 规格三列：固定宽度，两行上下严格对齐
            spec = QHBoxLayout()
            spec.setSpacing(0)
            lb_torch = label(f"{prof['torch'].replace('==', ' ')} + {tag}", "tiny")
            lb_torch.setFixedWidth(178)
            lb_dl = label(f"下载 {prof['download_gb']:g} GB", "tiny")
            lb_dl.setFixedWidth(102)
            lb_inst = label(f"装完占 {prof['install_gb']:g} GB", "tiny")
            for x in (lb_torch, lb_dl, lb_inst):
                spec.addWidget(x)
            spec.addStretch(1)
            bv.addLayout(spec)
            bv.addSpacing(5)

            sub = label(prof["desc"], "tiny")
            sub.setWordWrap(True)
            bv.addWidget(sub)

            left.box.addWidget(box)
            left.box.addSpacing(9)
            self.gpu_rows[tag] = {"badge": badge, "btn": b, "sub": sub, "box": box,
                                  "auto_hot": False}
            # 点框内空白/文字都算选中这一套；按钮自己处理点击，不会串
            box.mousePressEvent = lambda ev, t=tag: self._gpu_pick_row(t)
            for w in (lb_title, lb_tag, lb_torch, lb_dl, lb_inst, sub, badge):
                w.setAttribute(Qt.WA_TransparentForMouseEvents, True)
            if self.btn_gpu is None:
                self.btn_gpu = b        # 兼容旧代码里的“当前活动行”引用

        # 进度行：进度条 + 百分比/体积/速度/剩余时间（两条共用）
        self.gpu_prog_row = QWidget()
        self.gpu_prog_row.setStyleSheet("background: transparent;")
        prow = QHBoxLayout(self.gpu_prog_row)
        prow.setContentsMargins(0, 9, 0, 0)
        prow.setSpacing(10)
        self.gpu_bar = QProgressBar()
        self.gpu_bar.setRange(0, 100)
        self.gpu_bar.setValue(0)
        self.gpu_bar.setTextVisible(False)
        self.gpu_bar.setFixedHeight(7)
        prow.addWidget(self.gpu_bar, 1)
        self.lb_gpu_pct = label("", "tiny")
        self.lb_gpu_pct.setMinimumWidth(232)
        self.lb_gpu_pct.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        prow.addWidget(self.lb_gpu_pct)
        self.gpu_prog_row.hide()
        left.box.addWidget(self.gpu_prog_row)

        # 阶段行：正在下载 3/17 · torch-2.8.0+cu128.whl
        self.lb_gpu_stage = label("", "tiny")
        self.lb_gpu_stage.setWordWrap(True)
        self.lb_gpu_stage.setContentsMargins(0, 6, 0, 0)
        self.lb_gpu_stage.hide()
        left.box.addWidget(self.lb_gpu_stage)

        # 工具行：下载中的「切换线路」与失败时的「查看日志」
        tools = QWidget()
        tools.setStyleSheet("background: transparent;")
        ht = QHBoxLayout(tools)
        ht.setContentsMargins(0, 6, 0, 0)
        ht.setSpacing(10)
        ht.addStretch(1)
        self.btn_gpu_dedupe = QPushButton("清理旧版残留")
        self.btn_gpu_dedupe.setObjectName("ghost")
        self.btn_gpu_dedupe.setCursor(Qt.PointingHandCursor)
        self.btn_gpu_dedupe.setFixedHeight(28)
        self.btn_gpu_dedupe.setToolTip("老版本把组件装在 site-packages 里，升级后会在磁盘上留一份重复的")
        self.btn_gpu_dedupe.clicked.connect(self._clean_legacy)
        self.btn_gpu_dedupe.hide()
        ht.addWidget(self.btn_gpu_dedupe)
        self.btn_gpu_src = QPushButton("切换线路")
        self.btn_gpu_src.setObjectName("ghost")
        self.btn_gpu_src.setCursor(Qt.PointingHandCursor)
        self.btn_gpu_src.setFixedHeight(28)
        self.btn_gpu_src.setToolTip("下载慢就换一条线路，已下载的部分会接着用，不重新下")
        self.btn_gpu_src.clicked.connect(self._gpu_pick_source)
        self.btn_gpu_src.hide()
        ht.addWidget(self.btn_gpu_src)
        self.btn_gpu_log = QPushButton("查看日志")
        self.btn_gpu_log.setObjectName("ghost")
        self.btn_gpu_log.setCursor(Qt.PointingHandCursor)
        self.btn_gpu_log.setFixedHeight(28)
        self.btn_gpu_log.clicked.connect(lambda: _open_dir(gpu_pack.LOG_FILE.parent))
        self.btn_gpu_log.hide()
        ht.addWidget(self.btn_gpu_log)
        left.box.addWidget(tools)

        left.box.addSpacing(12)
        self.ln_gpu_mid = QFrame()
        self.ln_gpu_mid.setFixedHeight(1)
        self.ln_gpu_mid.setStyleSheet(f"background: {C['line']}; border: none;")
        left.box.addWidget(self.ln_gpu_mid)
        left.box.addSpacing(11)

        # 组件落地情况：占用 / 位置 / 状态，全用真实值
        kvw = QWidget()
        kvw.setStyleSheet("background: transparent;")
        kv = QGridLayout(kvw)
        kv.setContentsMargins(0, 0, 0, 0)
        kv.setHorizontalSpacing(14)
        kv.setVerticalSpacing(6)
        self.kv_gpu_occupy = label("—", "tiny")
        self.kv_gpu_state = label("—", "tiny")
        self.kv_gpu_path = label(str(gpu_pack.TARGET_DIR), "tiny")
        self.kv_gpu_keys = []
        for i, (k, v_lb) in enumerate((("组件占用", self.kv_gpu_occupy),
                                       ("安装位置", self.kv_gpu_path),
                                       ("组件状态", self.kv_gpu_state))):
            kk = label(k, "tiny")
            kk.setFixedWidth(60)
            kk.setStyleSheet(f"color: {C['sub2']};")
            v_lb.setStyleSheet(f"color: {C['sub']};")
            self.kv_gpu_keys.append(kk)
            kv.addWidget(kk, i, 0)
            kv.addWidget(v_lb, i, 1)
        kv.setColumnStretch(1, 1)
        left.box.addWidget(kvw)

        left.box.addSpacing(10)
        foot = label("同一时间只装一套：换另一套会先清掉现有组件，换回来要重装。不装就是纯 CPU，转写照常。", "tiny")
        foot.setWordWrap(True)
        left.box.addWidget(foot)

        # ================= 右栏：VibeVoice
        right = Card(margins=(18, 15, 18, 15), spacing=10)
        self.card_vibe = right
        right.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        hr = QHBoxLayout()
        hr.setSpacing(8)
        hr.addWidget(label("VibeVoice", "label"))
        hr.addStretch(1)
        hr.addWidget(label("只有 VibeVoice 需要", "tiny"))
        right.box.addLayout(hr)
        right.box.addSpacing(9)
        right.box.addWidget(self._make_head_rule())
        right.box.addSpacing(6)

        self.dep_box = QFrame()
        self.dep_box.setObjectName("gpuRowBox")
        self.dep_box.setStyleSheet(
            f"QFrame#gpuRowBox {{ background: {C['sub_bg']};"
            f" border: 1px solid {C['sub_line']}; border-radius: 10px; }}")
        h2 = QHBoxLayout(self.dep_box)
        h2.setContentsMargins(14, 11, 14, 11)
        h2.setSpacing(10)
        col2 = QVBoxLayout()
        col2.setSpacing(3)
        col2.addWidget(label("运行组件", "label"))
        s2 = label("transformers · accelerate\nbitsandbytes · 约 300 MB", "tiny")
        s2.setWordWrap(True)
        col2.addWidget(s2)
        h2.addLayout(col2, 1)
        side2 = QHBoxLayout()
        side2.setSpacing(6)
        self.lb_dep = label("检测中…", "tiny")
        self.lb_dep.setMinimumWidth(56)
        self.lb_dep.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        side2.addWidget(self.lb_dep)
        self.btn_dep = QPushButton("安装组件")
        self.btn_dep.setObjectName("ghost")
        self.btn_dep.setCursor(Qt.PointingHandCursor)
        self.btn_dep.setFixedHeight(32)
        self.btn_dep.setFixedWidth(78)
        self.btn_dep.clicked.connect(self._install_dep)
        side2.addWidget(self.btn_dep)
        h2.addLayout(side2)
        right.box.addWidget(self.dep_box)

        # 分隔 + 精度
        self.ln_prec = QFrame()
        self.ln_prec.setFixedHeight(1)
        self.ln_prec.setStyleSheet(f"background: {C['line']}; border: none;")
        right.box.addWidget(self.ln_prec)

        ph = QHBoxLayout()
        ph.setSpacing(8)
        ph.addWidget(label("选用精度", "label"))
        ph.addStretch(1)
        self.lb_prec_hint = label("", "tiny")
        ph.addWidget(self.lb_prec_hint)
        right.box.addLayout(ph)

        self.prec_tiles = {}
        for key, name, gb, need, rec in (
                ("4bit", "4bit · nf4", "4.9", "8 GB 显卡可用", True),
                ("8bit", "8bit", "8.6", "12 GB 显卡以上", False),
                ("bf16", "bf16 全精度", "16", "16 GB 显卡以上", False)):
            t = PrecisionTile(key, name, gb, need, rec)
            t.clicked.connect(self._pick_precision)
            right.box.addWidget(t)
            self.prec_tiles[key] = t

        tail = label("勾选即刻保存，下次加载模型时生效；权重不用重下。"
                     "先装 PyTorch 才能装 VibeVoice 组件。", "tiny")
        tail.setWordWrap(True)
        right.box.addWidget(tail)
        right.box.addStretch(1)

        # 宽屏下别把两栏拉成两条长条：给内容一个上限，靠左排
        wrap = QWidget()
        wrap.setStyleSheet("background: transparent;")
        wrap.setMaximumWidth(1560)
        wrap.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        rl = QHBoxLayout(wrap)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(14)
        rl.addWidget(left, 6, Qt.AlignTop)
        rl.addWidget(right, 4, Qt.AlignTop)
        v.addWidget(wrap)
        self._apply_card_shadow()

        QTimer.singleShot(0, self._refresh_gpu)
        QTimer.singleShot(0, self._refresh_dep)
        QTimer.singleShot(0, self._paint_precision)

    # ---- GPU 状态机
    def _gpu_pick_source(self):
        """弹出线路菜单：显示各线路实测速度，点一条立刻切线续传。"""
        w = self._gpu_worker
        if w is None:
            return
        items = w.source_list()
        cur = w.cur_source()
        menu = QMenu(self)
        menu.setStyleSheet("QMenu { padding: 6px; }")
        menu.addAction("　下载线路（点击切换，已下的部分不重下）").setEnabled(False)
        menu.addSeparator()
        for i, (name, _u, mbps) in enumerate(items):
            mark = "✓ " if name == cur else "　 "
            act = menu.addAction(mark + name)
            act.triggered.connect(lambda _=False, k=i: self._gpu_switch_to(k))
        menu.exec(self.btn_gpu_src.mapToGlobal(self.btn_gpu_src.rect().bottomLeft()))

    def _gpu_switch_to(self, idx: int):
        w = self._gpu_worker
        if w is None or not w.isRunning():
            return
        w.switch_source(idx)
        name = w.source_list()[idx][0] if idx < len(w.source_list()) else ""
        self.btn_gpu_src.setText(f"切换线路 · {name}")
        self.lb_gpu_stage.setText(f"正在切到「{name}」，从已下载的 {self.lb_gpu_pct.text().split(' · ')[0]} 处续传…")

    @staticmethod
    def _btn_tint(btn, color, hover=None):
        """只改字色，不动按钮本身的底色/圆角（QSS 是层叠的）。"""
        hover = hover or color
        btn.setStyleSheet(f"QPushButton {{ color: {color}; }}"
                          f"QPushButton:hover {{ color: {hover}; }}")

    def _gpu_reset_buttons(self):
        """刷新推荐条与两行组件的状态/按钮（不碰正在跑的下载）。"""
        st = gpu_pack.torch_state(deep=False)
        gpu = st.get("name") or gpu_pack.nvidia_name()
        installed = bool(st.get("installed"))
        cuda_ok = bool(st.get("cuda"))
        active = st.get("profile") or ""
        if installed and not active:
            active = "cu128"          # 老版本只装过 cu128
        cached = gpu_pack.cache_size()

        info = gpu_profile.detect()
        best, why, flag = gpu_profile.recommend(info)
        classes = gpu_profile.classify(info)
        self._gpu_best = best
        self._gpu_info = info

        # ---- 显卡名与规格分两行显示
        facts = gpu_profile.summary_line(info) if gpu else ""
        self.lb_gpu_head.setText(gpu or "未检测到 NVIDIA 显卡")
        self.lb_gpu_spec.setText(facts)
        self.lb_gpu_spec.setVisible(bool(facts))

        # ---- 推荐条：只讲推荐哪套 + 为什么，卡在哪上面已经写清了
        if best in gpu_pack.PROFILES:
            tip = (f"推荐安装 {gpu_pack.PROFILES[best]['title']}：{why}。"
                   "\n另一套也能装，但同一时间只保留一套。")
            if flag == "driver":
                fg, bd = C["warn"], C["warn"]
            else:
                fg, bd = C["accent"], C["accent"]
        elif flag == "amd":
            tip = f"{why}。\n两套都能装，但这台机器上不会有 GPU 加速。"
            fg, bd = C["warn"], C["warn"]
        else:
            tip = f"{why}。转写走 CPU 即可，不影响正常使用。"
            fg, bd = C["sub"], C["line2"]
        if cached and not installed:
            tip += f"\n本地已有 {gpu_pack.fmt_bytes(cached)} 组件缓存，继续下载会接着用。"
        # 装着的不是推荐的那套：把"要不要换"讲清楚，别让人对着推荐语发懵
        if installed and active and best in gpu_pack.PROFILES and active != best:
            cur_title = gpu_pack.PROFILES.get(active, {}).get("title", active)
            if cuda_ok:
                tip += f"\n现在用的是 {cur_title}，加速正常；不换也可以用。"
            else:
                tip += (f"\n现在装的 {cur_title} 在这台机器上没能启用，"
                        f"建议卸载后改装 {gpu_pack.PROFILES[best]['title']}。")
                fg, bd = C["warn"], C["warn"]
        self.gpu_tip.setText(tip)
        self.gpu_tip.setStyleSheet(
            f"color: {fg}; background: transparent; border: none;"
            f"border-left: 2px solid {bd}; padding: 1px 0 1px 11px;"
            f"font-size: 12px;")

        # ---- 落地情况：占用 / 位置 / 状态
        if installed and active:
            gb = gpu_pack.PROFILES.get(active, {}).get("install_gb")
            occ = f"约 {gb:g} GB" if gb else "—"
            ver = st.get("version") or ""
            ver = ver.replace("torch==", "").replace("torch ", "").strip()
            if ver:
                ver = " · torch " + ver
            state_txt = ("已启用" + ver) if cuda_ok else ("已安装 · 未启用" + ver)
        else:
            occ = "未安装"
            state_txt = "未安装 · 转写走 CPU"
        try:
            free = shutil.disk_usage(str(gpu_pack.ROOT)).free
            occ += f"    ·    磁盘剩余 {gpu_pack.fmt_bytes(free)}"
        except Exception:
            pass
        self.kv_gpu_occupy.setText(occ)
        self.kv_gpu_state.setText(state_txt)

        # ---- 两行组件
        for tag, row in getattr(self, "gpu_rows", {}).items():
            btn, badge = row["btn"], row["badge"]
            cls = classes.get(tag, "optional")
            is_mine = bool(installed and tag == active)
            # 自动高亮：当前在用的那套；一套都没装时把推荐的那套点亮
            row["auto_hot"] = bool(is_mine or ((not installed) and cls == "recommended"))
            if is_mine:
                if cuda_ok:
                    badge.setText("已启用")
                    badge.setStyleSheet(f"color: {C['accent']};")
                else:
                    badge.setText("已安装 · 未启用")
                    badge.setStyleSheet(f"color: {C['warn']};")
                btn.setText("卸载")
                btn.setToolTip("删除整个组件目录，回到 CPU 模式（Whisper 照常可用）")
                self._btn_tint(btn, C["danger"])
            else:
                if cls == "recommended":
                    badge.setText("推荐")
                    badge.setStyleSheet(f"color: {C['accent']};")
                    btn.setToolTip("")
                    self._btn_tint(btn, C["text"])
                elif cls == "unsupported":
                    badge.setText("不推荐")
                    badge.setStyleSheet(f"color: {C['sub2']};")
                    btn.setToolTip("这台机器上大概率用不了；想试也可以装，随时能卸载")
                    self._btn_tint(btn, C["sub2"], C["sub"])
                else:
                    badge.setText("可选")
                    badge.setStyleSheet(f"color: {C['sub']};")
                    btn.setToolTip("")
                    self._btn_tint(btn, C["text"])
                btn.setText("下载")
            btn.setEnabled(True)
        self._paint_gpu_rows()
        self.gpu_prog_row.hide()
        self.lb_gpu_stage.hide()
        self.btn_gpu_log.hide()
        self.btn_gpu_src.hide()
        # 旧版残留在 site-packages 里时会多占几 GB，给个明确的清理入口
        if hasattr(self, "btn_gpu_dedupe"):
            dup = gpu_pack.legacy_size() if gpu_pack.TARGET_DIR.joinpath("torch").is_dir() else 0
            if dup:
                self.btn_gpu_dedupe.setText(f"清理旧版残留 · {gpu_pack.fmt_bytes(dup)}")
                self.btn_gpu_dedupe.show()
            else:
                self.btn_gpu_dedupe.hide()
        self._gpu_state = "ready" if (installed and cuda_ok) else "idle"

    def _gpu_pick_row(self, tag):
        """点某套组件：高亮转到它身上，另一套回到普通描边。"""
        if tag not in getattr(self, "gpu_rows", {}):
            return
        self._gpu_pick = tag
        self._paint_gpu_rows()

    def _paint_gpu_rows(self):
        pick = getattr(self, "_gpu_pick", None)
        for tag, row in getattr(self, "gpu_rows", {}).items():
            box = row.get("box")
            if box is None:
                continue
            hot = (tag == pick) if pick else bool(row.get("auto_hot"))
            bd = C["accent"] if hot else C["sub_line"]
            wd = "1.5px" if hot else "1px"
            bg = "rgba(15,169,143,0.05)" if hot else C["sub_bg"]
            box.setStyleSheet(
                f"QFrame#gpuRowBox {{ background: {bg}; border: {wd} solid {bd};"
                f" border-radius: 10px; }}")

    def _restyle_theme(self, _mode=None):
        """切主题后，把构建时按旧调色板写死的颜色重算一遍。

        只动「运行组件」页：这里的分隔线、规格行、KV、组件框、依赖框都是内联色值，
        不像全局 QSS 那样会自动跟着换，所以必须按当前 C 重画。
        """
        if getattr(self, "_restyle_mode", None) == theme.MODE:
            return
        self._restyle_mode = theme.MODE
        for ln in (getattr(self, "ln_gpu_top", None),
                   getattr(self, "ln_gpu_mid", None),
                   getattr(self, "ln_prec", None)):
            if ln is not None:
                ln.setStyleSheet(f"background: {C['line']}; border: none;")
        spec = getattr(self, "lb_gpu_spec", None)
        if spec is not None:
            spec.setStyleSheet(f"color: {C['sub']};")
        for kk in getattr(self, "kv_gpu_keys", ()):
            kk.setStyleSheet(f"color: {C['sub2']};")
        for vl in (getattr(self, "kv_gpu_occupy", None),
                   getattr(self, "kv_gpu_path", None),
                   getattr(self, "kv_gpu_state", None)):
            if vl is not None:
                vl.setStyleSheet(f"color: {C['sub']};")
        for ln in getattr(self, "head_rules", ()):
            ln.setStyleSheet(f"background: {C['head_rule']}; border: none;")
        dep = getattr(self, "dep_box", None)
        if dep is not None:
            dep.setStyleSheet(
                f"QFrame#gpuRowBox {{ background: {C['sub_bg']};"
                f" border: 1px solid {C['sub_line']}; border-radius: 10px; }}")
        self._paint_gpu_rows()
        self._apply_card_shadow()
        worker = getattr(self, "_gpu_worker", None)
        if worker is not None and worker.isRunning():
            # 下载中别碰按钮和进度条，只把提示条的竖线换成当前主题色
            self.gpu_tip.setStyleSheet(
                f"color: {C['accent']}; background: transparent; border: none;"
                f"border-left: 2px solid {C['accent']}; padding: 1px 0 1px 11px;"
                f"font-size: 12px;")
        else:
            self._gpu_reset_buttons()   # 徽标/按钮/提示条/KV 一起按新主题重算
        self._refresh_dep()
        self._paint_precision()

    def _clean_legacy(self):
        ok, msg = gpu_pack.dedupe_legacy()
        if ok:
            self.win._status(msg)
            self.win.toast.show_text(msg, 4000)
        else:
            QMessageBox.warning(self, "清理旧版残留", msg)
        self._refresh_gpu()

    def _refresh_gpu(self):
        if self._gpu_worker is not None and self._gpu_worker.isRunning():
            return
        self._gpu_reset_buttons()

    # ---- VibeVoice 运行组件 / 精度
    def _refresh_dep(self):
        w = getattr(self, "_dep_worker", None)
        if w is not None and w.isRunning():
            return
        miss = vibe_pack.missing()
        torch_ok = bool(gpu_pack.torch_state(deep=False).get("installed"))
        if not miss:
            # 按钮上已经写着「已装好」，这里不再重复一遍「已安装」，把宽度留给包名
            self.lb_dep.hide()
            self.lb_dep.setToolTip("transformers / accelerate / bitsandbytes / librosa 都已就绪")
            self.btn_dep.setText("已装好")
            self.btn_dep.setEnabled(False)
            self.btn_dep.setToolTip("组件已装好")
        else:
            self.lb_dep.show()
            self.lb_dep.setText("未安装")
            self.lb_dep.setStyleSheet(f"color: {C['sub2']};")
            self.lb_dep.setToolTip("缺少：" + "、".join(miss)
                                   + ("" if torch_ok else "\n（还要先装上面的 CUDA 版 PyTorch）"))
            self.btn_dep.setText("安装组件")
            self.btn_dep.setEnabled(True)
            self.btn_dep.setToolTip(
                "下载并安装 VibeVoice 运行组件（约 300 MB）" if torch_ok
                else "VibeVoice 运行组件要先有 PyTorch：点这里会先引导你装上一行的 CUDA 版 PyTorch")

    def _install_dep(self):
        if not vibe_pack.missing():
            return
        torch_ok = bool(gpu_pack.torch_state(deep=False).get("installed"))
        if not torch_ok:
            ans = QMessageBox.question(
                self, "先装 CUDA 版 PyTorch",
                "这一行只装 transformers / accelerate / bitsandbytes / librosa（约 300 MB），"
                "它们要靠 PyTorch 才能跑起来，所以要先把上面的「CUDA 版 PyTorch」（约 3.4 GB）装上。\n\n"
                "现在先去装 PyTorch 吗？装完重启软件，再回来点「安装组件」。",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes)
            if ans == QMessageBox.Yes:
                self._install_gpu()
            return
        w = getattr(self, "_dep_worker", None)
        if w is not None and w.isRunning():
            w.cancel()
            self.btn_dep.setEnabled(False)
            self.btn_dep.setText("正在取消…")
            self.win._status("正在取消安装…")
            return
        ans = QMessageBox.question(
            self, "安装 VibeVoice 运行组件",
            "将安装 transformers / accelerate / bitsandbytes / librosa，约 300 MB（不含 PyTorch）。\n\n"
            "装好后建议重启软件，之后在「引擎」里就能选 VibeVoice。是否继续？",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes)
        if ans != QMessageBox.Yes:
            return
        self._dep_worker = DepInstallWorker(self)
        self._dep_worker.line.connect(self._dep_line)
        self._dep_worker.done.connect(self._dep_done)
        self.lb_dep.setText("安装中…")
        self.lb_dep.setStyleSheet(f"color: {C['sub']};")
        self.btn_dep.setText("取消安装")
        self.btn_dep.setEnabled(True)
        self.win._status("正在安装 VibeVoice 运行组件…")
        self._dep_worker.start()

    def _dep_line(self, text: str):
        text = (text or "").strip()
        if not text:
            return
        if text.startswith(("Collecting", "Downloading", "Installing",
                            "Requirement already satisfied", "Looking in")):
            return
        self.win._status(text[:120])

    def _dep_done(self, ok: bool, msg: str):
        self.btn_dep.setEnabled(True)
        self._refresh_dep()
        page = getattr(self.win, "page_models", None)
        if page is not None and hasattr(page, "refresh"):
            page.refresh()
        self.win._refresh_combos()
        self.win.toast.show_text(
            "VibeVoice 运行组件已就绪，重启软件后即可选用" if ok else msg, 5200)
        self.win._status("VibeVoice 运行组件已就绪" if ok else f"安装失败：{msg}")

    def _paint_precision(self):
        cur = asr.VibeEngine.precision()
        for key, t in getattr(self, "prec_tiles", {}).items():
            t.set_selected(key == cur)
        gpu = gpu_pack.nvidia_name()
        mem = _gpu_mem_gb()
        if not gpu:
            self.lb_prec_hint.setText("未检测到 NVIDIA 显卡，VibeVoice 不可用")
        elif mem:
            rec = "4bit" if mem < 10 else ("8bit" if mem < 16 else "bf16")
            self.lb_prec_hint.setText(f"当前显卡 {gpu} · {mem:.0f} GB → 建议 {rec}")
        else:
            self.lb_prec_hint.setText(f"当前显卡 {gpu}")

    def _pick_precision(self, key: str):
        if key not in getattr(asr, "VIBE_PRECISIONS", ("4bit", "8bit", "bf16")):
            return
        busy = getattr(self.win, "worker", None)
        if busy is not None and busy.isRunning():
            self.win.toast.show_text("正在转写，等这一次结束再切精度", 3600)
            return
        if asr.VibeEngine.precision() != key:
            heavy = asr.VibeEngine.loaded()   # 权重已经在显存里？
            self.win.config.set("vibe_precision", key)
            self.win.config.save()
            if heavy:
                # 8B 权重从显存里放掉要几秒：先把提示画出来，别让人对着不动的界面以为卡死
                self.win._status("正在释放已加载的 VibeVoice 权重…")
                QApplication.processEvents()
            asr.VibeEngine.reset()
            name = {"4bit": "4bit · nf4", "8bit": "8bit", "bf16": "bf16 全精度"}.get(key, key)
            self.win.toast.show_text(f"VibeVoice 已切到 {name}，下次开始转写时生效", 4200)
        self._paint_precision()

    def focus_runtime(self):
        """从模型库跳过来：切到「运行组件」并闪一下卡片。"""
        self._tab(1)
        QTimer.singleShot(80, self._flash_runtime)

    def _flash_runtime(self):
        card = getattr(self, "card_runtime", None)
        if card is None:
            return
        holder = self.tabs.widget(1)
        if isinstance(holder, QScrollArea):
            holder.ensureWidgetVisible(card, 0, 40)
        card.setStyleSheet(f"QFrame#card {{ border: 1.5px solid {C['accent']}; }}")
        QTimer.singleShot(1800, lambda: card.setStyleSheet(""))

    def _gpu_action(self, tag: str):
        """点某一行：已经装的就是它 → 卸载；否则 → 下载安装这一套。"""
        if self._gpu_worker is not None and self._gpu_worker.isRunning():
            self._gpu_cancel()
            return
        st = gpu_pack.torch_state(deep=False)
        active = st.get("profile") or ""
        if st.get("installed") and not active:
            active = "cu128"
        if st.get("installed") and active == tag:
            self._uninstall_gpu(tag)
        else:
            self._install_gpu(tag)

    def _uninstall_gpu(self, tag: str):
        size = gpu_pack.gpu_dir_size()
        where = str(gpu_pack.TARGET_DIR)
        msg = (f"将删除 GPU 组件的整个目录（连同已下载的缓存）：\n{where}\n\n"
               f"当前占用约 {gpu_pack.fmt_bytes(size) if size else '—'}。\n\n"
               "删除后：\n"
               "· Whisper 转写照常可用（走 CPU，速度慢一些）\n"
               "· VibeVoice 暂时不可用，重新下载组件即可恢复\n\n"
               "确定卸载吗？")
        ans = QMessageBox.question(self, "卸载 GPU 组件", msg,
                                   QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if ans != QMessageBox.Yes:
            return
        ok, text = gpu_pack.uninstall_gpu()
        if ok:
            QMessageBox.information(self, "卸载完成", text + "\n\n重启软件后彻底生效。")
            self.win._status("GPU 组件已卸载，已恢复 CPU 模式")
        else:
            QMessageBox.warning(self, "卸载 GPU 组件", text)
        self._refresh_gpu()

    def _install_gpu(self, tag: str = "cu128"):
        if self._gpu_worker is not None and self._gpu_worker.isRunning():
            # 运行中等价于“取消”
            self._gpu_cancel()
            return
        prof = gpu_pack.PROFILES.get(tag) or gpu_pack.PROFILES["cu128"]
        gpu = gpu_pack.nvidia_name()
        # 占用检查：本进程已加载 torch / 另一个实例在跑，都会让 pip 覆盖文件失败
        if gpu_pack.torch_loaded_here():
            QMessageBox.warning(
                self, "需要先重启",
                "当前进程已经加载过 torch，安装会覆盖 torch\\lib 下的 DLL 而被系统拒绝。\n\n"
                "请关闭软件重新打开后再点安装。")
            return
        others = gpu_pack.other_instances()
        if others:
            QMessageBox.warning(
                self, "有其它实例在运行",
                f"检测到还有 {len(others)} 个「拾音成字」在运行（PID {', '.join(map(str, others))}）。\n\n"
                "同时安装会锁住 torch 文件，请先关闭其它窗口再试。")
            return

        # 已经装了另一套：说明会整目录替换
        st = gpu_pack.torch_state(deep=False)
        old = st.get("profile") or ("cu128" if st.get("installed") else "")
        replace = ""
        if old and old != tag:
            old_title = gpu_pack.PROFILES.get(old, {}).get("title", old)
            replace = (f"\n\n注意：当前装的是 {old_title}，换新的会先把它整个目录清掉，"
                       "以后想换回来要重新装一遍。")

        head = (f"检测到 {gpu}。" if gpu
                else "没有检测到 NVIDIA 显卡，装上也用不了 GPU 加速。")
        cached = gpu_pack.cache_size()
        extra = (f"\n\n本地已有 {gpu_pack.fmt_bytes(cached)} 组件缓存，将接着下载剩余部分。"
                 if cached else "")
        ans = QMessageBox.question(
            self, f"下载 {prof['title']} 组件",
            f"{head}\n\n将下载 {prof['torch']} + {tag}（约 {prof['download_gb']:g} GB），"
            f"装完约占 {prof['install_gb']:g} GB。组件装在软件目录内的独立文件夹里，"
            f"以后可以一键卸载。\n\n{prof['desc']}。"
            f"{replace}{extra}\n\n下载和安装可以随时取消，已下载的部分下次接着用。是否继续？",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes)
        if ans != QMessageBox.Yes:
            return

        self._gpu_worker = gpu_pack.GpuInstallWorker(self, tag)
        self._gpu_worker.stage.connect(self._gpu_stage)
        self._gpu_worker.progress.connect(self._gpu_progress)
        self._gpu_worker.logline.connect(self._gpu_line)
        self._gpu_worker.done.connect(self._gpu_done)
        self._gpu_tag = tag
        self._gpu_state = "running"
        self.gpu_prog_row.show()
        self.gpu_bar.setValue(0)
        self.lb_gpu_pct.setText("0%")
        self.lb_gpu_stage.setText("正在准备…")
        self.lb_gpu_stage.show()
        row = getattr(self, "gpu_rows", {}).get(tag)
        if row:
            self.btn_gpu = row["btn"]
        self.btn_gpu.setText("取消")
        self.btn_gpu.setEnabled(True)
        self._btn_tint(self.btn_gpu, C["warn"])
        self.btn_gpu_log.hide()
        self.btn_gpu_src.setText("切换线路")
        self.btn_gpu_src.hide()          # 测速出结果后由 _gpu_progress 显示
        self._gpu_worker.start()

    def _gpu_cancel(self):
        if self._gpu_worker is None or not self._gpu_worker.isRunning():
            return
        self.btn_gpu.setEnabled(False)
        self.btn_gpu.setText("正在取消…")
        self.lb_gpu_stage.setText("正在终止下载，已下好的部分会保留…")
        self._gpu_worker.cancel()

    def _gpu_stage(self, key: str, text: str):
        self.lb_gpu_stage.show()
        self.lb_gpu_stage.setText(text)

    def _gpu_progress(self, d: dict):
        pct = int(d.get("pct") or 0)
        self.gpu_bar.setValue(max(0, min(100, pct)))
        got, total = d.get("got") or 0, d.get("total") or 0
        stage = d.get("stage")
        if stage == "download":
            parts = [f"{pct}%"]
            if total:
                parts.append(f"{gpu_pack.fmt_bytes(got)} / {gpu_pack.fmt_bytes(total)}")
            spd = d.get("speed") or 0
            if spd:
                parts.append(gpu_pack.fmt_speed(spd))
                if d.get("eta"):
                    parts.append("剩余 " + gpu_pack.fmt_eta(d["eta"]))
            self.lb_gpu_pct.setText(" · ".join(parts))
            src = d.get("src") or ""
            if src:
                self.btn_gpu_src.setText(f"切换线路 · {src}")
                self.btn_gpu_src.show()
        elif stage == "install":
            self.lb_gpu_pct.setText(f"{pct}% · 正在解压安装")
            self.btn_gpu_src.hide()
        elif stage == "verify":
            self.lb_gpu_pct.setText("99% · 校验中")
            self.btn_gpu_src.hide()
        else:
            self.lb_gpu_pct.setText(f"{pct}%")
        files, tf = d.get("done_files") or 0, d.get("total_files") or 0
        if stage == "download" and tf:
            self.lb_gpu_stage.setText(f"已下载 {files}/{tf} 个组件")
        elif stage == "install" and tf:
            self.lb_gpu_stage.setText(f"正在安装 {files}/{tf} 个组件")

    def _gpu_line(self, text: str):
        # 原始输出只写日志，界面只保留阶段与进度，避免刷屏
        pass

    def _gpu_done(self, ok: bool, msg: str):
        self._gpu_state = "done" if ok else "fail"
        self.btn_gpu_src.hide()
        if ok:
            self.gpu_bar.setValue(100)
            self.lb_gpu_pct.setText("100% · 已完成")
            self.lb_gpu_stage.show()
            self.lb_gpu_stage.setText(msg)
            QMessageBox.information(self, "GPU 组件", msg)
        else:
            self.lb_gpu_stage.show()
            self.lb_gpu_stage.setText(
                "已取消 · 已下载的部分会保留，下次接着下" if "已取消" in msg else msg)
            self.btn_gpu_log.show()
            QMessageBox.warning(self, "GPU 组件", msg)
        self._gpu_worker = None
        QTimer.singleShot(600, self._after_gpu)

    def _after_gpu(self):
        """结束后刷新一次真实状态，失败时保留错误提示与“查看日志”。"""
        if self._gpu_worker is not None and self._gpu_worker.isRunning():
            return
        state = getattr(self, "_gpu_state", "")
        self._gpu_pick = None      # 装/卸完成后回到"跟着安装状态亮"
        self._gpu_reset_buttons()
        self._refresh_dep()
        if state == "fail":
            self.gpu_prog_row.hide()
            self.btn_gpu_log.show()

    def shutdown(self):
        """关窗时终止 GPU / 组件安装线程与 pip 子进程，避免后台进程占着文件。"""
        for name in ("_gpu_worker", "_dep_worker"):
            w = getattr(self, name, None)
            if w is None:
                continue
            if w.isRunning():
                w.cancel()
                if not w.wait(6000):
                    w.terminate()
                    w.wait(1500)
            setattr(self, name, None)

    # ---- 关于软件
    @staticmethod
    def _para(text: str) -> QLabel:
        lb = label(text, "bodyText")
        lb.setWordWrap(True)
        lb.setTextFormat(Qt.PlainText)
        return lb

    def _build_about_software(self, v: QVBoxLayout):
        c = Card(margins=(22, 18, 22, 16), spacing=8)
        c.box.addWidget(label("拾音成字 · 本地语音转字幕", "aboutName"))
        c.box.addWidget(label("把说话变成字幕，全程在本机完成，不上传音视频。", "aboutSub"))
        c.box.addWidget(label("软件用途", "label"))
        c.box.addWidget(self._para(
            "把音频或视频里的说话，自动转成带时间轴的字幕。适合短视频口播、课程讲解、"
            "会议记录、采访素材和影视粗剪；拖入文件即可识别，逐句改完可导出 TXT 或 SRT，"
            "剪映、Premiere、达芬奇都能直接导入。不需要登录账号，断网也能转写。"))
        c.box.addWidget(self._para(
            "· GPU 加速：可选，设置页「运行组件」里装好 CUDA 版 PyTorch 后 Whisper 走 GPU，"
            "长音频快数倍\n"
            "· VibeVoice 精度：4bit / 8bit / bf16 三档，按显存自选，默认 4bit（8 GB 显卡可跑）\n"
            "· 五档精度：tiny / base / small / medium / large-v3，按速度或准确度自选\n"
            "· 中文增强：内置 SenseVoice int8 轻量版，中文标点、数字和同音字通常更规整\n"
            "· 多人分人：可选 VibeVoice-ASR（8B），自动分出说话人，适合采访、播客、对话\n"
            "· 可只转一段：拖两个手柄或直接填时间，宣传片、片段素材不用整段跑\n"
            "· 结果可改：每句都能直接编辑，带「需核对」提示和智能纠错、热词\n"
            "· 留记录：每次转写自动存一条，可搜索、看详情、载入继续编辑"))
        v.addWidget(c)

        m = Card(margins=(22, 18, 22, 16), spacing=8)
        m.box.addWidget(label("基于什么模型制作", "label"))

        head = QHBoxLayout()
        head.setSpacing(8)
        head.addWidget(label("Whisper", "strong"))
        head.addWidget(label("OpenAI 开源 · MIT", "pillAccent"))
        head.addStretch(1)
        m.box.addLayout(head)
        m.box.addWidget(self._para(
            "多语种主力引擎。软件用 faster-whisper + CTranslate2 在本地推理，"
            "提供极速 tiny、快速 base、均衡 small、高精度 medium、最高精度 large-v3 五档。"
            "支持中、英、日、韩、俄、法等 99 种语言，可自动判断语种；基础包走 CPU，"
            "在设置里下载 GPU 组件后，显存够时自动走 GPU。"
            "档位越大越准，也更吃显存和时间。"))

        head2 = QHBoxLayout()
        head2.setSpacing(8)
        head2.addWidget(label("SenseVoice", "strong"))
        head2.addWidget(label("FunAudioLLM · 中文增强", "pillAccent"))
        head2.addStretch(1)
        m.box.addLayout(head2)
        m.box.addWidget(self._para(
            "中文首选引擎。软件用 sherpa-onnx + ONNX Runtime 本地推理，中文增强版支持"
            "中、英、日、韩、粤五种语言并自动识别语种，标点和数字更规整，同音字通常更少；"
            "纯 CPU 运行，不占显存，适合中文口播、访谈和会议。它不读热词，需要热词时改用 Whisper。"))

        head3 = QHBoxLayout()
        head3.setSpacing(8)
        head3.addWidget(label("VibeVoice", "strong"))
        head3.addWidget(label("微软开源 · 8B · 多人分人", "pillAccent"))
        head3.addStretch(1)
        m.box.addLayout(head3)
        m.box.addWidget(self._para(
            "可选的高精度引擎。微软 VibeVoice-ASR 8B 模型，4bit / 8bit / bf16 三档量化可切"
            "（设置里勾选即生效，默认 4bit），在本地显卡上推理，"
            "最多一次读 60 分钟音频，直接给出全文、说话人和每段起止时间，"
            "中文同音字比 SenseVoice、Whisper 都少。需要 NVIDIA 显卡和 15.5 GB 权重，"
            "速度慢于 SenseVoice，适合采访、播客、多人对话这类素材量不大但要求高的场景。"))

        head4 = QHBoxLayout()
        head4.setSpacing(8)
        head4.addWidget(label("技术底座", "strong"))
        head4.addWidget(label("全部本地", "pill"))
        head4.addStretch(1)
        m.box.addLayout(head4)
        m.box.addWidget(self._para(
            "界面 PySide6（Qt 6），音频解码 PyAV，运行时为内置 Python 3.12；"
            "模型文件都在软件目录 models 下，跟着软件走，不写系统盘。"
            "转写、编辑、导出全在本机完成，不经过任何服务器。"))

        acts = QHBoxLayout()
        acts.setSpacing(8)
        b1 = QPushButton("查看模型库")
        b1.setObjectName("ghostFlat")
        b1.setCursor(Qt.PointingHandCursor)
        b1.clicked.connect(lambda: self.win._switch(2))
        acts.addWidget(b1)
        b2 = QPushButton("模型来源与许可")
        b2.setObjectName("ghostFlat")
        b2.setCursor(Qt.PointingHandCursor)
        b2.clicked.connect(self._open_license)
        acts.addWidget(b2)
        acts.addStretch(1)
        m.box.addLayout(acts)
        lic = label("模型来源、许可与目录说明见软件目录「模型来源与许可.txt」。", "aboutNote")
        lic.setWordWrap(True)
        m.box.addWidget(lic)
        v.addWidget(m)

    # ---- 关于作者
    def _build_about_author(self, v: QVBoxLayout):
        c = Card(margins=(24, 20, 24, 18), spacing=12)
        top = QHBoxLayout()
        top.setSpacing(14)
        logo = QLabel()
        ip = Path(__file__).resolve().parent / "assets" / "logo.png"
        if ip.exists():
            logo.setPixmap(QPixmap(str(ip)).scaled(56, 56, Qt.KeepAspectRatio,
                                                   Qt.SmoothTransformation))
        else:
            logo.setPixmap(glyph_icon("mic", C["accent"], 48).pixmap(48, 48))
        top.addWidget(logo)
        col = QVBoxLayout()
        col.setSpacing(2)
        col.addWidget(label("醉清风影视制作", "aboutName"))
        col.addWidget(label("拾音成字 · 本地语音转字幕", "aboutSub"))
        top.addLayout(col, 1)
        c.box.addLayout(top)

        div = QFrame()
        div.setObjectName("divider")
        c.box.addWidget(div)

        self._author_row(c.box, "开发者", "醉清风影视制作", "复制", "醉清风影视制作")
        self._author_row(c.box, "QQ", "1416218511", "复制 QQ", "1416218511")
        self._author_row(c.box, "主页", "space.bilibili.com/32739052",
                         "打开主页", None, "https://space.bilibili.com/32739052")

        note = label("软件免费分享，转载请注明作者与出处；请勿用于商业转售。", "aboutNote")
        note.setWordWrap(True)
        c.box.addWidget(note)
        v.addWidget(c)

        tip = Card(margins=(22, 16, 22, 16), spacing=6)
        tip.box.addWidget(label("联系与反馈", "label"))
        tip.box.addWidget(self._para(
            "使用中遇到报错、识别不准或想要新功能，可以把复现步骤和日志发到 QQ；"
            "日志在软件目录 logs\\app.log，里面不含音视频内容。"))
        v.addWidget(tip)

    def _author_row(self, box, key: str, value: str, btn_text: str,
                    copy_text: Optional[str], url: str = ""):
        r = QHBoxLayout()
        r.setSpacing(12)
        k = label(key, "kvKey")
        k.setFixedWidth(72)
        r.addWidget(k)
        val = QLabel(value)
        val.setObjectName("kvValue")
        val.setTextInteractionFlags(Qt.TextSelectableByMouse)
        r.addWidget(val, 1)
        b = QPushButton(btn_text)
        b.setObjectName("ghostFlat")
        b.setCursor(Qt.PointingHandCursor)
        b.setFixedWidth(96)
        if url:
            b.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(url)))
        else:
            b.clicked.connect(lambda: self._copy(copy_text or value, b))
        r.addWidget(b)
        box.addLayout(r)

    def _copy(self, text: str, btn: QPushButton):
        QApplication.clipboard().setText(text)
        old = btn.text()
        btn.setText("已复制")
        QTimer.singleShot(1400, lambda: btn.setText(old) if btn else None)
        self.win.toast.show_text("已复制到剪贴板")

    def _open_license(self):
        p = Path(__file__).resolve().parents[1] / "模型来源与许可.txt"
        if p.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(p)))

    def _theme(self, mode: str):
        self.win.set_theme(mode)

    def mark(self):
        cur = self.win.config.get("theme", "light")
        if hasattr(self, "tile_dark"):
            self.tile_dark.set_active(cur == "dark")
            self.tile_light.set_active(cur == "light")

    def showEvent(self, e):
        super().showEvent(e)
        self.mark()

    def refresh(self):
        self.mark()
        self._paint_precision()
        self._refresh_dep()


# ----------------------------------------------------------------- 硬件状态
def usage_color(value: float) -> str:
    if value >= 85:
        return C["danger"]
    if value >= 60:
        return C["warn"]
    return C["accent"]


def chip_pixmap(size: int, outline: str, dot: str) -> QPixmap:
    """矢量绘制芯片 Logo：本体、引脚、状态点。"""
    dpr = 2.0
    pm = QPixmap(int(size * dpr), int(size * dpr))
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    pen = QPen(QColor(outline))
    pen.setWidthF(max(1.0, size * 0.045))
    p.setPen(pen)
    m = size * 0.27
    body = QRectF(m, m, size - 2 * m, size - 2 * m)
    p.drawRoundedRect(body, size * 0.09, size * 0.09)
    pin = size * 0.15
    for frac in (0.22, 0.42, 0.62, 0.82):
        x = body.left() + body.width() * frac
        p.drawLine(QPointF(x, body.top()), QPointF(x, body.top() - pin))
        p.drawLine(QPointF(x, body.bottom()), QPointF(x, body.bottom() + pin))
    for frac in (0.25, 0.50, 0.75):
        y = body.top() + body.height() * frac
        p.drawLine(QPointF(body.left(), y), QPointF(body.left() - pin, y))
        p.drawLine(QPointF(body.right(), y), QPointF(body.right() + pin, y))
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(dot))
    p.drawEllipse(QPointF(size * 0.5, size * 0.52), size * 0.075, size * 0.075)
    p.end()
    return pm


class UsageBar(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(8)
        self._value = 0.0
        self._fill = C["accent"]
        self._bg = C["panel2"]

    def set_value(self, value: float, color: str = ""):
        self._value = max(0.0, min(100.0, float(value or 0)))
        self._fill = color or usage_color(self._value)
        self.update()

    def set_theme(self):
        self._bg = C["panel2"]
        self._fill = usage_color(self._value)
        self.update()

    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        h = self.height()
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(self._bg))
        p.drawRoundedRect(QRectF(0, 0, self.width(), h), h / 2, h / 2)
        if self._value > 0:
            w = max(h, self.width() * self._value / 100)
            p.setBrush(QColor(self._fill))
            p.drawRoundedRect(QRectF(0, 0, w, h), h / 2, h / 2)
        p.end()


class GpuMiniCard(QFrame):
    """侧栏底部：显卡 + 显存占用的迷你卡。

    点卡片任意空白处打开硬件面板；底部「释放显存」是独立按钮，不会误触发。
    """

    opened = Signal()
    release = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("gpuMini")
        self.setFixedWidth(176)
        self.setCursor(Qt.PointingHandCursor)
        self._have_gpu = False
        self._hover = False

        v = QVBoxLayout(self)
        v.setContentsMargins(12, 10, 12, 10)
        v.setSpacing(0)

        top = QHBoxLayout()
        top.setSpacing(8)
        self.ic = QLabel()
        self.ic.setFixedSize(16, 16)
        top.addWidget(self.ic, 0, Qt.AlignVCenter)
        self.lb_name = QLabel("检测中…")
        top.addWidget(self.lb_name, 1, Qt.AlignVCenter)
        self.lb_chev = QLabel("›")
        top.addWidget(self.lb_chev, 0, Qt.AlignVCenter)
        v.addLayout(top)

        v.addSpacing(9)
        self.bar = UsageBar()
        self.bar.setFixedHeight(6)
        v.addWidget(self.bar)
        v.addSpacing(7)

        line = QHBoxLayout()
        line.setSpacing(6)
        self.lb_mem = QLabel("显存 —")
        line.addWidget(self.lb_mem, 1)
        self.lb_pct = QLabel("—")
        line.addWidget(self.lb_pct, 0, Qt.AlignRight)
        v.addLayout(line)

        v.addSpacing(10)
        self.btn_rel = QPushButton("释放显存")
        self.btn_rel.setObjectName("relBtn")
        self.btn_rel.setCursor(Qt.PointingHandCursor)
        self.btn_rel.setFixedHeight(26)
        self.btn_rel.setToolTip("把 VibeVoice 权重从显存里卸掉；下次转写要重新加载（3–4 分钟）")
        self.btn_rel.clicked.connect(self.release.emit)
        v.addWidget(self.btn_rel)

        for w in (self.ic, self.lb_name, self.lb_chev, self.lb_mem, self.lb_pct):
            w.setAttribute(Qt.WA_TransparentForMouseEvents, True)

    # ---- 数据
    def apply_data(self, d: dict):
        gpu = d.get("gpu")
        if not gpu:
            self._have_gpu = False
            ram = int(((d.get("static") or {}).get("ram_total_gb")) or 0)
            self.lb_name.setText("CPU 推理")
            self.lb_mem.setText(
                f"内存 {float(d.get('mem_used_gb') or 0):.1f} / {ram} GB" if ram else "内存 —")
            self.lb_pct.setText(f"{float(d.get('mem') or 0):.0f}%")
            self.bar.set_value(float(d.get("mem") or 0))
            self.btn_rel.setEnabled(False)
            self.btn_rel.setToolTip("没检测到 NVIDIA 显卡，没有显存可释放")
            return
        self._have_gpu = True
        name = (gpu.get("name") or "NVIDIA 显卡").replace("NVIDIA ", "").replace("GeForce ", "")
        if len(name) > 17:
            name = name[:16] + "…"
        self.lb_name.setText(name)
        mt = float(gpu.get("mem_total") or 0) / 1024
        mu = float(gpu.get("mem_used") or 0) / 1024
        pct = (mu / mt * 100) if mt else 0.0
        self.lb_mem.setText(f"显存 {mu:.1f} / {mt:.1f} GB")
        self.lb_pct.setText(f"{pct:.0f}%")
        self.bar.set_value(pct)
        self.btn_rel.setEnabled(True)

    # ---- 外观
    def apply_theme(self):
        self._paint()
        self.ic.setPixmap(chip_pixmap(14, C["sub"], C["accent"]))
        self.lb_name.setStyleSheet(
            f"color: {C['text']}; font-size: 12px; font-weight: 600;"
            f" background: transparent;")
        self.lb_chev.setStyleSheet(
            f"color: {C['sub2']}; font-size: 15px; background: transparent;")
        self.lb_mem.setStyleSheet(
            f"color: {C['sub']}; font-size: 10.5px; background: transparent;")
        self.lb_pct.setStyleSheet(
            f"color: {C['sub']}; font-size: 10.5px; font-weight: 600;"
            f" background: transparent;")
        self.bar.set_theme()
        # 卡内按钮高度只有 26，全局 ghost 的 8px 上下内边距会把字挤扁，这里单独给一套
        self.btn_rel.setStyleSheet(
            f"QPushButton#relBtn {{ background: {C['panel2']};"
            f" border: 1px solid {C['line2']}; border-radius: 7px;"
            f" color: {C['text']}; font-size: 11.5px; padding: 0px; }}"
            f"QPushButton#relBtn:hover {{ background: {C['chip_hover']};"
            f" border-color: {C['accent']}; }}"
            f"QPushButton#relBtn:disabled {{ color: {C['sub2']};"
            f" border-color: {C['line']}; background: {C['panel']}; }}")

    def _paint(self):
        bd = C["line2"] if self._hover else C["line"]
        self.setStyleSheet(
            f"QFrame#gpuMini {{ background: {C['panel']}; border: 1px solid {bd};"
            f" border-radius: 10px; }}")

    # ---- 交互
    def enterEvent(self, e):
        self._hover = True
        self._paint()
        super().enterEvent(e)

    def leaveEvent(self, e):
        self._hover = False
        self._paint()
        super().leaveEvent(e)

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self.opened.emit()
            return
        super().mousePressEvent(e)


class HardwarePanel(QFrame):
    def __init__(self, parent):
        super().__init__(parent)
        self.setObjectName("hwPanel")
        self.setFixedWidth(356)
        self._last = {}
        self._labels = []
        self._bars = []
        self._rows = {}
        v = QVBoxLayout(self)
        v.setContentsMargins(16, 14, 16, 14)
        v.setSpacing(10)

        head = QHBoxLayout()
        head.setSpacing(8)
        self.logo = QLabel()
        head.addWidget(self.logo)
        self.title = QLabel("硬件状态")
        head.addWidget(self.title)
        self.hint = QLabel("每 2 秒刷新")
        head.addWidget(self.hint)
        head.addStretch(1)
        self.btn_close = QPushButton("✕")
        self.btn_close.setObjectName("iconBtn")
        self.btn_close.setFixedSize(24, 24)
        self.btn_close.setCursor(Qt.PointingHandCursor)
        self.btn_close.clicked.connect(self.hide)
        head.addWidget(self.btn_close)
        v.addLayout(head)

        for key, name in (("cpu", "CPU"), ("gpu", "显卡"), ("mem", "内存")):
            v.addLayout(self._add_row(key, name))
        v.addStretch(1)

        self.monitor = hardware.HardwareMonitor(parent=self)
        self.monitor.updated.connect(self.apply_data)
        self.set_static(hardware.static_info())

        self.shadow = QGraphicsDropShadowEffect(self)
        self.shadow.setBlurRadius(30)
        self.shadow.setOffset(0, 9)
        self.setGraphicsEffect(self.shadow)
        self.apply_theme()

    def _add_row(self, key: str, name: str):
        box = QVBoxLayout()
        box.setSpacing(4)
        top = QHBoxLayout()
        top.setSpacing(6)
        t = QLabel(name)
        t.setFixedWidth(34)
        top.addWidget(t)
        model = QLabel("正在读取…")
        top.addWidget(model, 1)
        pct = QLabel("—")
        pct.setMinimumWidth(48)
        pct.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        top.addWidget(pct)
        box.addLayout(top)
        bar = UsageBar()
        box.addWidget(bar)
        sub = QLabel("")
        box.addWidget(sub)
        self._labels += [t, model, pct, sub]
        self._bars.append(bar)
        self._rows[key] = (t, model, pct, sub, bar)
        return box

    def set_static(self, info: dict):
        self._static = info
        _t, model, _p, sub, _b = self._rows["cpu"]
        model.setText(info.get("cpu_name") or "未知 CPU")
        c, th = info.get("cores") or 0, info.get("threads") or 0
        sub.setText(f"{c} 核 {th} 线程" if c and th else "本地 CPU 推理")
        _t, model, _p, sub, _b = self._rows["mem"]
        model.setText(f"{info.get('ram_total_gb') or 0} GB")
        sub.setText("正在读取占用…")

    def apply_data(self, d: dict):
        self._last = d
        info = d.get("static") or self._static
        cpu = float(d.get("cpu") or 0)
        mem = float(d.get("mem") or 0)
        # CPU
        _t, model, pct, sub, bar = self._rows["cpu"]
        model.setText(info.get("cpu_name") or "未知 CPU")
        pct.setText(f"{cpu:.0f}%")
        pct.setStyleSheet(f"color:{usage_color(cpu)}; font-size:13px; font-weight:700;")
        bar.set_value(cpu)
        c, th = info.get("cores") or 0, info.get("threads") or 0
        sub.setText(f"{c} 核 {th} 线程" if c and th else "本地 CPU 推理")
        # 内存
        used = float(d.get("mem_used_gb") or 0)
        total = info.get("ram_total_gb") or 0
        _t, model, pct, sub, bar = self._rows["mem"]
        model.setText(f"{total} GB")
        pct.setText(f"{mem:.0f}%")
        pct.setStyleSheet(f"color:{usage_color(mem)}; font-size:13px; font-weight:700;")
        bar.set_value(mem)
        sub.setText(f"已用 {used:.1f} / {total} GB" if total else f"已用 {used:.1f} GB")
        # 显卡
        gpu = d.get("gpu")
        _t, model, pct, sub, bar = self._rows["gpu"]
        if gpu:
            util = float(gpu.get("util") or 0)
            model.setText(gpu.get("name") or "NVIDIA 显卡")
            pct.setText(f"{util:.0f}%")
            pct.setStyleSheet(f"color:{usage_color(util)}; font-size:13px; font-weight:700;")
            bar.set_value(util)
            mt = float(gpu.get("mem_total") or 0) / 1024
            mu = float(gpu.get("mem_used") or 0) / 1024
            txt = f"显存 {mu:.1f} / {mt:.1f} GB"
            temp = gpu.get("temp")
            if temp:
                txt += f" · {temp:.0f}°C"
            sub.setText(txt)
        else:
            model.setText("未检测到 NVIDIA 显卡")
            pct.setText("—")
            pct.setStyleSheet(f"color:{C['sub2']}; font-size:13px;")
            bar.set_value(0)
            sub.setText("当前使用 CPU 推理，不影响转写")

    def apply_theme(self):
        self.title.setStyleSheet(
            f"color:{C['text']}; font-size:13px; font-weight:700;")
        self.hint.setStyleSheet(f"color:{C['sub2']}; font-size:10.5px;")
        self.btn_close.setStyleSheet(
            f"QPushButton#iconBtn {{ background: transparent; border: none;"
            f" border-radius: 6px; color: {C['sub']}; font-size: 12px; }}"
            f"QPushButton#iconBtn:hover {{ background: {C['chip_hover']}; color: {C['text']}; }}")
        self.logo.setPixmap(chip_pixmap(18, C["sub"], C["accent"]))
        self.setStyleSheet(
            f"QFrame#hwPanel {{ background: {C['card']}; border: 1px solid {C['line2']};"
            f" border-radius: 14px; }}"
            f"QFrame#hwPanel QLabel {{ background: transparent; border: none; }}")
        for t in self._labels:
            # 行标题、型号、百分比、副标题分别处理
            if t.text() in ("CPU", "显卡", "内存"):
                t.setStyleSheet(f"color:{C['sub']}; font-size:11px; font-weight:600;")
        for key in ("cpu", "gpu", "mem"):
            _t, model, pct, sub, bar = self._rows[key]
            model.setStyleSheet(f"color:{C['text']}; font-size:12px; font-weight:600;")
            sub.setStyleSheet(f"color:{C['sub2']}; font-size:10.5px;")
            bar.set_theme()
            if not pct.text().strip() or pct.text() == "—":
                pct.setStyleSheet(f"color:{C['sub2']}; font-size:13px;")
        self.shadow.setColor(QColor(0, 0, 0, 34 if theme.is_light() else 80))
        if self._last:
            self.apply_data(self._last)

    def showEvent(self, e):
        super().showEvent(e)
        self.apply_theme()
        self.monitor.start()

    def hideEvent(self, e):
        # 侧栏常显显存卡，监控线程不能随面板关闭而停
        super().hideEvent(e)


# ----------------------------------------------------------------- 对轴
def _paraformer_dir() -> Path:
    """Paraformer（ONNX）模型目录，和 sensevoice 平级。"""
    return WHISPER_DIR.parent / "paraformer"


TEXT_DROP_EXTS = (".txt", ".md", ".srt", ".csv")


class DropTextEdit(QPlainTextEdit):
    """能直接吃 txt 文件的文本框：拖进来就填，悬停时边框亮一下。"""

    fileDropped = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self._hot = False

    @staticmethod
    def _paths(mime) -> list:
        out = []
        if mime is None or not mime.hasUrls():
            return out
        for u in mime.urls():
            if not u.isLocalFile():
                continue
            p = u.toLocalFile()
            if Path(p).suffix.lower() in TEXT_DROP_EXTS:
                out.append(p)
        return out

    def _mark(self, on: bool):
        if on == self._hot:
            return
        self._hot = on
        if on:
            self.setStyleSheet(f"QPlainTextEdit {{ border: 1px solid {C['accent']};"
                               f" background: {C['input_bg']}; border-radius: 10px; }}")
        else:
            self.setStyleSheet("")

    def dragEnterEvent(self, ev):
        if self._paths(ev.mimeData()):
            ev.acceptProposedAction()
            self._mark(True)
            return
        super().dragEnterEvent(ev)

    def dragMoveEvent(self, ev):
        if self._paths(ev.mimeData()):
            ev.acceptProposedAction()
            return
        super().dragMoveEvent(ev)

    def dragLeaveEvent(self, ev):
        self._mark(False)
        super().dragLeaveEvent(ev)

    def dropEvent(self, ev):
        paths = self._paths(ev.mimeData())
        self._mark(False)
        if paths:
            ev.acceptProposedAction()
            self.fileDropped.emit(paths[0])
            return
        super().dropEvent(ev)


class AlignWorker(QThread):
    status = Signal(str)
    done = Signal(dict)
    fail = Signal(str)

    def __init__(self, mode: str, audio: str, text: str, engine: str, size: str,
                 lang: str, max_chars: int, rate: float, hold: float,
                 hotwords: str = "", parent=None):
        super().__init__(parent)
        self.mode = mode
        self.audio = audio
        self.text = text
        self.engine = engine
        self.size = size
        self.lang = lang
        self.max_chars = max_chars
        self.rate = rate
        self.hold = hold
        self.hotwords = hotwords
        self._stop = False

    def stop(self):
        self._stop = True

    def run(self):
        try:
            if self.mode == "audio":
                cues, ratio, total = align.align_cues(
                    self.audio, self.text, engine=self.engine, size=self.size,
                    language=self.lang, max_chars=self.max_chars, min_dur=0.8,
                    max_dur=6.0, hold=self.hold, hotwords=self.hotwords,
                    model_dir=str(_paraformer_dir()),
                    progress=self.status.emit,
                    should_stop=lambda: self._stop)
                if self._stop:
                    self.fail.emit("已取消")
                    return
                res = align.cues_to_result(cues, self.audio, "align",
                                           {"align_ratio": ratio, "align_total": total})
                self.status.emit(f"对齐完成 · 匹配率 {ratio * 100:.0f}%")
            else:
                cues = align.estimate_cues(self.text, rate=self.rate,
                                           max_chars=self.max_chars, min_dur=1.2,
                                           progress=self.status.emit)
                if self._stop:
                    self.fail.emit("已取消")
                    return
                res = align.cues_to_result(cues, "", "estimate")
            self.done.emit(res)
        except Exception as e:
            log("对轴失败：\n" + traceback.format_exc())
            self.fail.emit(str(e) or "未知错误")


class AlignResultCard(Card):
    """对轴结果：SRT 预览 + 右下角保存（格式可选）。"""

    def __init__(self, page):
        super().__init__(margins=(18, 14, 18, 14), spacing=10)
        self.page = page
        self.win = page.win
        self.result: Optional[dict] = None

        head = QHBoxLayout()
        head.setSpacing(8)
        head.addWidget(label("时间轴结果", "cardTitle"))
        self.lb_stat = QLabel("")
        self.lb_stat.setObjectName("modelMeta")
        head.addWidget(self.lb_stat)
        head.addStretch(1)
        self.btn_copy = QPushButton("复制 SRT")
        self.btn_copy.setObjectName("ghost")
        self.btn_copy.setCursor(Qt.PointingHandCursor)
        self.btn_copy.setFixedHeight(30)
        self.btn_copy.clicked.connect(self.copy)
        head.addWidget(self.btn_copy)
        self.box.addLayout(head)

        self.view = QPlainTextEdit()
        self.view.setObjectName("recordText")
        self.view.setReadOnly(True)
        self.view.setMinimumHeight(160)
        self.view.setPlaceholderText("生成后这里显示 SRT 预览，可以直接核对时间点")
        self.box.addWidget(self.view, 1)

        # 保存：按钮 + 格式下拉，放卡右下角，和「转写」页一致
        foot = QHBoxLayout()
        foot.setSpacing(8)
        foot.addStretch(1)
        self.btn_save = QPushButton("保存")
        self.btn_save.setObjectName("primary")
        self.btn_save.setCursor(Qt.PointingHandCursor)
        self.btn_save.setFixedSize(92, 38)
        self.btn_save.setEnabled(False)
        self.btn_save.setToolTip("按右侧选择的格式保存")
        self.cmb_export = Combo()
        self.cmb_export.setFixedWidth(188)
        for key, name, _filt, desc in EXPORT_FORMATS:
            self.cmb_export.addItem(f"{name} · {desc.split('，')[0]}", key)
        saved_fmt = self.win.config.get("export_format", "srt")
        self.cmb_export.setCurrentIndex(max(0, self.cmb_export.findData(saved_fmt)))
        self.cmb_export.setToolTip("选择保存格式")
        self.btn_save.clicked.connect(self.save_selected)
        self.cmb_export.currentIndexChanged.connect(self._save_export_format)
        foot.addWidget(self.btn_save)
        foot.addWidget(self.cmb_export)
        self.box.addLayout(foot)

    def _save_export_format(self, *_):
        fmt = self.cmb_export.currentData() or "srt"
        self.win.config.set("export_format", fmt)
        self.win.config.save()

    def save_selected(self):
        self.save(self.cmb_export.currentData() or "srt")

    def set_result(self, res: dict):
        self.result = res
        self.view.setPlainText(asr.to_srt(res))
        n = len(res.get("segments", []))
        dur = float(res.get("duration", 0) or 0)
        stat = f"{n} 条 · 总长 {fmt_hms(dur)}"
        ratio = res.get("align_ratio")
        if ratio is not None:
            stat += f" · 匹配率 {float(ratio) * 100:.0f}%"
        self.lb_stat.setText(stat)
        self.btn_save.setEnabled(True)

    def clear(self):
        self.result = None
        self.view.clear()
        self.lb_stat.setText("")
        self.btn_save.setEnabled(False)

    def copy(self):
        if not self.result:
            return
        QApplication.clipboard().setText(asr.to_srt(self.result))
        self.win.toast.show_text("SRT 已复制")

    def save(self, key: str):
        if not self.result:
            return
        info = next((x for x in EXPORT_FORMATS if x[0] == key), EXPORT_FORMATS[0])
        _k, name, filt, _d = info
        base_name = "对轴"
        src = self.result.get("path") or ""
        if src:
            base_name = Path(src).stem
        last = self.win.config.get("save_dir") or ""
        base = Path(last) if last and Path(last).exists() else (OUTPUTS_DIR / "字幕")
        base.mkdir(parents=True, exist_ok=True)
        dst, _ = QFileDialog.getSaveFileName(
            self, f"保存 {name}", str(base / f"{base_name}.{key}"), f"{filt};;所有文件 (*)")
        if not dst:
            return
        try:
            getattr(asr, f"save_{key}")(self.result, dst)
        except Exception as e:
            self.win.toast.show_text(f"保存失败：{e}", 4600)
            return
        self.win.config.set("save_dir", str(Path(dst).parent))
        self.win.config.save()
        self.win._status(f"已保存 {name}：{dst}")
        self.win.toast.show_text(f"{name} 已保存到 {Path(dst).name}")


class AlignPage(QWidget):
    """对轴：①音频+校对稿做强制对齐　②纯文稿按语速估时间轴。"""

    TABS = ("音频对轴", "文稿转字幕")
    MEDIA = ("音频 / 视频 (*.mp3 *.wav *.m4a *.aac *.flac *.ogg *.opus *.wma "
             "*.mp4 *.mkv *.mov *.avi *.flv *.wmv *.ts *.webm);;所有文件 (*)")

    def __init__(self, win):
        super().__init__()
        self.win = win
        self.worker: Optional[AlignWorker] = None
        self.audio = ""
        self.audio_dur = 0.0
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 4, 0, 0)
        v.setSpacing(12)

        bar = QFrame()
        bar.setObjectName("segbar")
        bar.setFixedWidth(240)
        hb = QHBoxLayout(bar)
        hb.setContentsMargins(4, 4, 4, 4)
        hb.setSpacing(2)
        self.tab_btns = []
        for i, title in enumerate(self.TABS):
            b = QPushButton(title)
            b.setObjectName("seg")
            b.setCheckable(True)
            b.setAutoExclusive(True)
            b.setCursor(Qt.PointingHandCursor)
            b.setFixedHeight(32)
            b.setMinimumWidth(110)
            b.clicked.connect(lambda _=False, idx=i: self._tab(idx))
            hb.addWidget(b)
            self.tab_btns.append(b)
        hb.addStretch(1)
        v.addWidget(bar)

        self.tabs = QStackedWidget()
        v.addWidget(self.tabs, 1)
        self.tabs.addWidget(self._pane(self._build_audio_pane))
        self.tabs.addWidget(self._pane(self._build_text_pane))
        self.tab_btns[0].setChecked(True)


    # ---- 骨架
    def _pane(self, builder) -> QWidget:
        """左列固定 480（和「转写」页一致），右列整块给时间轴结果。"""
        page = QWidget()
        body = QHBoxLayout(page)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(20)

        left_col = QWidget()
        left_col.setFixedWidth(480)
        lv = QVBoxLayout(left_col)
        lv.setContentsMargins(0, 2, 0, 0)
        lv.setSpacing(10)

        holder = QWidget()
        holder.setObjectName("alignHolder")
        # 只给 holder 自己透明，别用无选择器的 background 覆盖掉子控件的渐变按钮
        holder.setStyleSheet("QWidget#alignHolder { background: transparent; }")
        inner = QVBoxLayout(holder)
        inner.setContentsMargins(0, 0, 8, 0)
        inner.setSpacing(10)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        scroll.setWidget(holder)
        lv.addWidget(scroll, 1)

        # 主按钮固定在左栏底部，滚卡片时也始终能点到
        foot = QVBoxLayout()
        foot.setSpacing(6)
        foot.setContentsMargins(0, 0, 8, 0)
        lv.addLayout(foot)

        result = builder(inner, foot)
        inner.addStretch(1)   # 卡片贴着顶部排，多出来的高度留白在下面

        body.addWidget(left_col)
        right = QVBoxLayout()
        right.setSpacing(0)
        body.addLayout(right, 1)
        right.addWidget(result, 1)
        return page

    def _tab(self, idx: int):
        self.tabs.setCurrentIndex(idx)
        if 0 <= idx < len(self.tab_btns):
            self.tab_btns[idx].setChecked(True)
        self.win._status("对轴 · " + self.TABS[idx])

    # ---- 音频对轴
    def _build_audio_pane(self, lay: QVBoxLayout, foot: QVBoxLayout):
        # ① 音频或视频：复用转写页的源文件卡（波形 / 画面 + 播放暂停 + 时间轴拖动）
        self.src_audio = AsrSourceCard(
            title="① 音频或视频",
            note="",
            show_range=False, wave_for_video=True,
            wave_h=200, preview_mode="video", fit_video=True)
        self.src_audio.picked.connect(self._on_audio_picked)
        lay.addWidget(self.src_audio)

        c2 = Card(margins=(16, 12, 16, 12), spacing=8)
        top2 = QHBoxLayout()
        top2.setSpacing(8)
        top2.addWidget(label("② 校对好的文稿", "cardTitle"))
        top2.addStretch(1)
        self.lb_chars = QLabel("0 字")
        self.lb_chars.setObjectName("modelMeta")
        top2.addWidget(self.lb_chars)
        c2.box.addLayout(top2)
        r2 = QHBoxLayout()
        r2.setSpacing(8)
        self.btn_script = QPushButton("导入 txt")
        self.btn_script.setObjectName("ghost")
        self.btn_script.setCursor(Qt.PointingHandCursor)
        self.btn_script.setFixedHeight(30)
        self.btn_script.clicked.connect(self.pick_script)
        r2.addWidget(self.btn_script)
        r2.addWidget(label("也可以直接把 txt 拖进框里", "hint"), 1)
        c2.box.addLayout(r2)
        self.ed_audio_text = DropTextEdit()
        self.ed_audio_text.setObjectName("text")
        self.ed_audio_text.setMinimumHeight(100)
        self.ed_audio_text.setMaximumHeight(132)
        self.ed_audio_text.setPlaceholderText("把校对好的文稿粘贴到这里，或者直接把 txt 拖进来")
        self.ed_audio_text.fileDropped.connect(lambda p: self.load_script_file(p, self.ed_audio_text))
        self.ed_audio_text.textChanged.connect(self._count_chars)
        c2.box.addWidget(self.ed_audio_text)
        lay.addWidget(c2)

        c3 = Card(margins=(16, 12, 16, 12), spacing=8)
        c3.box.addWidget(label("③ 对齐参数", "cardTitle"))
        g = QHBoxLayout()
        g.setSpacing(8)
        g.addWidget(label("档位", "label"))
        self.cmb_size = Combo()
        self.cmb_size.setFixedWidth(158)
        for key, name, _d, _mb in SPECS:
            self.cmb_size.addItem(f"{name} · {key}", userData=key)
        # 默认用 medium：对轴只拿它取时间点，档位越高时间点越稳，base 容易把停顿切碎
        self.cmb_size.setCurrentIndex(max(0, self.cmb_size.findData("medium")))
        g.addWidget(self.cmb_size)
        g.addWidget(label("每行字数", "label"))
        self.cmb_chars = Combo()
        self.cmb_chars.setFixedWidth(80)
        for n in (12, 14, 16, 18, 20, 24):
            self.cmb_chars.addItem(str(n), userData=n)
        self.cmb_chars.setCurrentIndex(2)
        g.addWidget(self.cmb_chars)
        g.addStretch(1)
        c3.box.addLayout(g)

        self.lb_engine_hint = label("", "hint")
        self.lb_engine_hint.setWordWrap(True)
        c3.box.addWidget(self.lb_engine_hint)
        lay.addWidget(c3)

        act = QHBoxLayout()
        act.setSpacing(10)
        self.btn_run = QPushButton("开始对轴")
        self.btn_run.setObjectName("primary")
        self.btn_run.setCursor(Qt.PointingHandCursor)
        self.btn_run.setFixedHeight(38)
        self.btn_run.setMinimumWidth(128)
        self.btn_run.clicked.connect(lambda: self.start("audio"))
        act.addWidget(self.btn_run)
        self.btn_stop = QPushButton("取消")
        self.btn_stop.setObjectName("ghost")
        self.btn_stop.setCursor(Qt.PointingHandCursor)
        self.btn_stop.setFixedHeight(38)
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self.stop)
        act.addWidget(self.btn_stop)
        self.lb_state_a = label("等待开始", "hint")
        act.addWidget(self.lb_state_a, 1)
        foot.addLayout(act)

        self.prog_a = QProgressBar()
        self.prog_a.setRange(0, 0)
        self.prog_a.setFixedHeight(3)
        self.prog_a.hide()
        foot.addWidget(self.prog_a)

        tip = label("结果文字 100% 来自你的文稿，识别只用来定时间点", "tiny")
        tip.setWordWrap(True)
        foot.addWidget(tip)

        self.res_a = AlignResultCard(self)
        self._engine_hint()
        return self.res_a

    # ---- 文稿转字幕
    def _build_text_pane(self, lay: QVBoxLayout, foot: QVBoxLayout):
        c1 = Card(margins=(16, 12, 16, 12), spacing=8)
        top = QHBoxLayout()
        top.setSpacing(8)
        top.addWidget(label("① 文稿", "cardTitle"))
        top.addStretch(1)
        self.lb_chars_b = QLabel("0 字")
        self.lb_chars_b.setObjectName("modelMeta")
        top.addWidget(self.lb_chars_b)
        c1.box.addLayout(top)
        r = QHBoxLayout()
        r.setSpacing(8)
        b = QPushButton("导入 txt")
        b.setObjectName("ghost")
        b.setCursor(Qt.PointingHandCursor)
        b.setFixedHeight(30)
        b.clicked.connect(lambda: self.pick_script(to_editor=self.ed_text))
        r.addWidget(b)
        r.addWidget(label("也可以直接把 txt 拖进框里", "hint"), 1)
        c1.box.addLayout(r)
        self.ed_text = DropTextEdit()
        self.ed_text.setObjectName("text")
        self.ed_text.setMinimumHeight(240)
        self.ed_text.setPlaceholderText("把稿子粘贴进来，标点越完整、断句越准；也可以直接把 txt 拖到这里")
        self.ed_text.textChanged.connect(self._count_chars_b)
        self.ed_text.fileDropped.connect(lambda p: self.load_script_file(p, self.ed_text))
        c1.box.addWidget(self.ed_text)
        lay.addWidget(c1)

        # 只有稿子：想用真实时间点就去「音频对轴」，这里不再放参考音频卡
        r_ref = QHBoxLayout()
        r_ref.setSpacing(8)
        self.btn_carry = QPushButton("带到「音频对轴」")
        self.btn_carry.setObjectName("ghost")
        self.btn_carry.setCursor(Qt.PointingHandCursor)
        self.btn_carry.setFixedHeight(30)
        self.btn_carry.clicked.connect(self.carry_to_align)
        r_ref.addWidget(self.btn_carry)
        r_ref.addWidget(label("把这份稿子带过去，那边选好音频就能按真实时间点出行", "hint"), 1)
        lay.addLayout(r_ref)

        c2 = Card(margins=(16, 12, 16, 12), spacing=8)
        c2.box.addWidget(label("② 断句节奏", "cardTitle"))
        g = QHBoxLayout()
        g.setSpacing(8)
        g.addWidget(label("语速", "label"))
        self.cmb_rate = Combo()
        self.cmb_rate.setFixedWidth(158)
        for val, name in ((3.4, "偏慢 · 3.4 字/秒"), (4.3, "正常 · 4.3 字/秒"),
                          (5.2, "偏快 · 5.2 字/秒")):
            self.cmb_rate.addItem(name, userData=val)
        self.cmb_rate.setCurrentIndex(1)
        g.addWidget(self.cmb_rate)
        g.addWidget(label("每行字数", "label"))
        self.cmb_chars_b = Combo()
        self.cmb_chars_b.setFixedWidth(80)
        for n in (12, 14, 16, 18, 20, 24):
            self.cmb_chars_b.addItem(str(n), userData=n)
        self.cmb_chars_b.setCurrentIndex(2)
        g.addWidget(self.cmb_chars_b)
        g.addStretch(1)
        c2.box.addLayout(g)
        hint2 = label("断句先看标点；没标点会先自动补标点，再按停顿、词和数字找落点", "hint")
        hint2.setWordWrap(True)
        c2.box.addWidget(hint2)
        lay.addWidget(c2)

        act = QHBoxLayout()
        act.setSpacing(10)
        self.btn_make = QPushButton("生成时间轴")
        self.btn_make.setObjectName("primary")
        self.btn_make.setCursor(Qt.PointingHandCursor)
        self.btn_make.setFixedHeight(38)
        self.btn_make.setMinimumWidth(128)
        self.btn_make.clicked.connect(lambda: self.start("text"))
        act.addWidget(self.btn_make)
        self.lb_state_b = label("等待开始", "hint")
        act.addWidget(self.lb_state_b, 1)
        foot.addLayout(act)

        tipb = label("没有音频也能用：按语速估轴，适合先出草稿再进剪辑软件微调", "tiny")
        tipb.setWordWrap(True)
        foot.addWidget(tipb)

        self.res_b = AlignResultCard(self)
        return self.res_b

    # ---- 交互
    def _count_chars(self):
        n = len((self.ed_audio_text.toPlainText() or "").strip())
        self.lb_chars.setText(f"{n} 字")

    def _count_chars_b(self):
        n = len((self.ed_text.toPlainText() or "").strip())
        self.lb_chars_b.setText(f"{n} 字")

    def _engine_hint(self, *_):
        self.lb_engine_hint.setText(
            "时间点由本机 faster-whisper 出字级时间戳，文字一律取你的校对稿；"
            "档位越高时间点越稳，默认 medium；机器慢或长音频可以降回 base / small。")

    def _on_audio_picked(self, path: str):
        self.audio = path
        self.audio_dur = align.probe_duration(path)
        self.win.config.set("align_dir", str(Path(path).parent))
        self.win.config.save()
        self.win._status("已选择音频：" + Path(path).name)

    def pick_audio(self):
        self.src_audio.pick_file()

    def load_script_file(self, path: str, target=None):
        """把 txt/md/srt 读进文本框（导入按钮和拖拽共用一套逻辑）。"""
        target = target or self.ed_audio_text
        body = ""
        for enc in ("utf-8-sig", "utf-8", "gbk", "gb18030", "utf-16"):
            try:
                body = Path(path).read_text(encoding=enc)
                break
            except Exception:
                continue
        if not body:
            self.win.toast.show_text("这个文件读不出来，换个 txt 试试", 4200)
            return
        body = re.sub(r"^\s*\d+\s*$\n?", "", body)
        body = re.sub(r"\d{1,2}:\d{2}:\d{2}[,.]\d{1,3}\s*-->\s*\d{1,2}:\d{2}:\d{2}[,.]\d{1,3}", "", body)
        target.setPlainText(normalize_body(body))
        self.win._status("已导入文稿：" + Path(path).name)

    def pick_script(self, to_editor=None):
        target = to_editor or self.ed_audio_text
        start = self.win.config.get("align_dir") or self.win.config.get("save_dir") or ""
        path, _ = QFileDialog.getOpenFileName(
            self, "选择校对稿", start, "文本文件 (*.txt *.md *.srt);;所有文件 (*)")
        if path:
            self.load_script_file(path, target)

    def carry_to_align(self):
        """把这份文稿带到「音频对轴」页，音频在那页选。"""
        text = (self.ed_text.toPlainText() or "").strip()
        if len(text) < 4:
            self.win.toast.show_text("先把稿子贴进来", 3200)
            return
        self.ed_audio_text.setPlainText(text)
        self._tab(0)
        self.win.toast.show_text("已把文稿带到「音频对轴」，选好音频后点开始对轴", 3600)

    def start(self, mode: str):
        if self.worker is not None:
            self.win.toast.show_text("正在跑，先等一下或点取消", 3200)
            return
        # 开跑前先停播放，别让试听和识别抢音频设备
        card = getattr(self, "src_audio", None)
        if card is not None:
            try:
                card.stop()
            except Exception:
                pass
        if mode == "audio":
            if not self.audio:
                self.win.toast.show_text("先选一个音频或视频", 3200)
                return
            if not Path(self.audio).exists():
                self.win.toast.show_text("这个音频文件已经不在了，重新选一个", 3600)
                return
            text = (self.ed_audio_text.toPlainText() or "").strip()
            if len(text) < 4:
                self.win.toast.show_text("先把校对稿贴进来（或导入 txt）", 3600)
                return
            engine = "whisper"

            size = self.cmb_size.currentData() or "medium"
            if model_scan.whisper_model_path(size) is None:
                self.win._goto_models(size)
                self.win.toast.show_text(f"{size} 档位还没下载，去模型库下一份", 4200)
                return
            worker = AlignWorker("audio", self.audio, text, engine, size, "zh",
                                 int(self.cmb_chars.currentData() or 16), 0.0, 0.12)
            self._set_busy(True, "audio", "准备音频时间点…")
        else:
            text = (self.ed_text.toPlainText() or "").strip()
            if len(text) < 4:
                self.win.toast.show_text("先把稿子贴进来", 3200)
                return
            worker = AlignWorker("text", "", text, "whisper", "base", "zh",
                                 int(self.cmb_chars_b.currentData() or 16),
                                 float(self.cmb_rate.currentData() or 4.3), 0.0)
            self._set_busy(True, "text", "按语速排时间轴…")

        worker.status.connect(lambda msg: self._on_status(msg, mode))
        worker.done.connect(lambda res: self._on_done(res, mode))
        worker.fail.connect(lambda msg: self._on_fail(msg, mode))
        worker.finished.connect(lambda: self._set_busy(False, mode))
        self.worker = worker
        worker.start()

    def stop(self):
        if self.worker is not None:
            self.worker.stop()
            self.lb_state_a.setText("正在取消…")

    def _set_busy(self, busy: bool, mode: str, msg: str = ""):
        if not busy:
            self.worker = None
        is_a = mode == "audio"
        self.btn_run.setEnabled(not busy)
        self.btn_make.setEnabled(not busy)
        self.btn_stop.setEnabled(busy and is_a)
        self.src_audio.setEnabled(not busy)
        self.prog_a.setVisible(busy and is_a)
        if msg:
            (self.lb_state_a if is_a else self.lb_state_b).setText(msg)

    def _on_status(self, msg: str, mode: str):
        (self.lb_state_a if mode == "audio" else self.lb_state_b).setText(msg)
        self.win._status(msg)

    def _on_done(self, res: dict, mode: str):
        card = self.res_a if mode == "audio" else self.res_b
        card.set_result(res)
        n = len(res.get("segments", []))
        self._on_status(f"完成 · {n} 条字幕", mode)
        self.win.toast.show_text(f"时间轴好了 · {n} 条字幕")

    def _on_fail(self, msg: str, mode: str):
        self._on_status("失败：" + msg.splitlines()[0], mode)
        self.win.toast.show_text(msg.splitlines()[0], 5200)

    def refresh(self):
        self._engine_hint()
        self._count_chars()
        self._count_chars_b()

    def shutdown(self):
        card = getattr(self, "src_audio", None)
        if card is not None:
            try:
                card.stop()
            except Exception:
                pass
        if self.worker is not None:
            self.worker.stop()
            self.worker.wait(1500)


def normalize_body(text: str) -> str:
    """导入 txt 时顺手清掉 SRT 序号、时间码和多余空行。"""
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    lines = []
    for ln in text.split("\n"):
        s = ln.strip()
        if not s:
            continue
        if s.isdigit():
            continue
        if "-->" in s:
            continue
        lines.append(s)
    return "\n".join(lines)


# ----------------------------------------------------------------- 主窗口
class MainWindow(QMainWindow):
    TITLES = {0: "语音转字幕", 1: "对轴", 2: "模型库", 3: "输出记录", 4: "设置"}

    def __init__(self):
        super().__init__()
        self.config = Config()
        self.result: Optional[dict] = None
        self.worker: Optional[AsrWorker] = None
        self.current_record: str = ""
        self._rows: list[QWidget] = []
        self._edits: list[QLineEdit] = []
        self._alias: dict = {}
        self.setWindowTitle("拾音成字 · 声音变字幕")
        icon_path = Path(__file__).resolve().parent / "assets" / "logo.png"
        if icon_path.exists():
            self.setWindowIcon(QIcon(str(icon_path)))
        self.resize(int(self.config.get("win_w", 1440)), int(self.config.get("win_h", 920)))
        self.setMinimumSize(1240, 720)

        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        outer = QHBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self.side = self._build_sidebar()
        outer.addWidget(self.side)

        main = QWidget()
        mv = QVBoxLayout(main)
        mv.setContentsMargins(26, 0, 26, 12)
        mv.setSpacing(0)
        outer.addWidget(main, 1)

        mv.addWidget(self._build_header())
        mv.addSpacing(8)

        self.stack = QStackedWidget()
        mv.addWidget(self.stack, 1)
        self.stack.addWidget(self._build_asr_page())
        self.page_align = AlignPage(self)
        self.stack.addWidget(self.page_align)
        self.page_models = ModelsPage(self)
        self.stack.addWidget(self.page_models)
        self.page_outputs = OutputsPage(self)
        self.stack.addWidget(self.page_outputs)
        self.page_settings = SettingsPage(self)
        self.stack.addWidget(self.page_settings)

        self._lb_footer = label("就绪 · 选择文件开始", "tiny")
        mv.addWidget(self._lb_footer)

        self.toast = Toast(root)
        self.overlay = self._build_overlay(root)
        self.hw_panel = HardwarePanel(root)
        self.hw_panel.hide()
        # 侧栏显存卡常显：监控常驻（面板开关不再启停线程）
        self.hw_panel.monitor.updated.connect(self.hw_card.apply_data)
        self.hw_panel.monitor.start()

        self.gpu_thread = GpuWarm(self)
        self.gpu_thread.ready.connect(self._on_gpu)
        QTimer.singleShot(600, self.gpu_thread.start)
        QTimer.singleShot(900, self._sync_stars)
        self._apply_chrome()
        self._switch(0)

    # ---- 侧栏
    def _build_sidebar(self):
        side = QFrame()
        side.setObjectName("sidebar")
        side.setFixedWidth(208)
        v = QVBoxLayout(side)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)

        brand = QWidget()
        bl = QHBoxLayout(brand)
        bl.setContentsMargins(20, 22, 12, 0)
        bl.setSpacing(10)
        lg = QLabel()
        ip = Path(__file__).resolve().parent / "assets" / "logo.png"
        if ip.exists():
            lg.setPixmap(QPixmap(str(ip)).scaled(32, 32, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        else:
            lg.setPixmap(glyph_icon("mic", C["accent"], 30).pixmap(30, 30))
        bl.addWidget(lg)
        col = QVBoxLayout()
        col.setSpacing(0)
        self.lb_brand = QLabel("拾音成字")
        self.lb_brand.setObjectName("brandName")
        col.addWidget(self.lb_brand)
        col.addWidget(label("本地 · 离线 · 不上传", "tiny"))
        bl.addLayout(col, 1)
        v.addWidget(brand)

        nav = QWidget()
        nl = QVBoxLayout(nav)
        nl.setContentsMargins(12, 18, 12, 0)
        nl.setSpacing(4)
        self.nav_buttons = []
        for i, (kind, text) in enumerate([("caption", "转写"), ("align", "对轴"),
                                          ("cube", "模型库"), ("folder", "输出记录"),
                                          ("gear", "设置")]):
            b = QPushButton("  " + text)
            b.setObjectName("navItem")
            b.setCursor(Qt.PointingHandCursor)
            b.setFixedHeight(38)
            b.setIconSize(QSize(16, 16))
            b.setIcon(glyph_icon(kind, C["sub"], 16))
            b.clicked.connect(lambda _=False, idx=i: self._switch(idx))
            nl.addWidget(b)
            self.nav_buttons.append((b, kind))
        v.addWidget(nav)
        v.addStretch(1)

        foot = QWidget()
        fl = QVBoxLayout(foot)
        fl.setContentsMargins(18, 8, 14, 14)
        fl.setSpacing(0)
        self.hw_card = GpuMiniCard(self)
        self.hw_card.opened.connect(self._toggle_hardware)
        self.hw_card.release.connect(self._release_vram)
        fl.addWidget(self.hw_card)
        v.addWidget(foot)
        return side

    def _build_header(self):
        w = QWidget()
        w.setFixedHeight(56)
        h = QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(4)
        t = QLabel("语音转字幕")
        t.setObjectName("pageTitle")
        self.lb_page_title = t
        h.addWidget(t)
        h.addStretch(1)
        self._hbtn_theme = icon_button("sparkle", C["sub"], 17, "切换主题")
        self._hbtn_theme.setFixedSize(32, 32)
        self._hbtn_theme.clicked.connect(self._toggle_theme)
        h.addWidget(self._hbtn_theme)
        return w

    # ---- 转写页
    def _build_asr_page(self):
        page = QWidget()
        body = QHBoxLayout(page)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(20)

        left_col = QWidget()
        left_col.setFixedWidth(480)
        lv = QVBoxLayout(left_col)
        lv.setContentsMargins(0, 0, 0, 0)
        lv.setSpacing(10)

        left_w = QWidget()
        left_w.setMinimumWidth(432)
        left = QVBoxLayout(left_w)
        left.setContentsMargins(0, 0, 0, 0)
        left.setSpacing(12)
        self.left_scroll = QScrollArea()
        self.left_scroll.setWidgetResizable(True)
        self.left_scroll.setFrameShape(QFrame.NoFrame)
        self.left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.left_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.left_scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        self.left_scroll.setWidget(left_w)
        lv.addWidget(self.left_scroll, 1)

        # 视频也看画面：默认「画面」，后台把波形也算好，右上角可切
        self.src = AsrSourceCard(wave_for_video=True, wave_h=230,
                                 preview_mode="video", fit_video=True)
        self.src.picked.connect(lambda p: self._status(f"已选择：{Path(p).name}"))
        left.addWidget(self.src)
        left.addWidget(self._build_settings())
        left.addStretch(1)

        # 主按钮固定在左栏底部，滚动设置时也始终可见
        self.btn_run = QPushButton("开始转写")
        self.btn_run.setObjectName("primary")
        self.btn_run.setCursor(Qt.PointingHandCursor)
        self.btn_run.setFixedHeight(38)
        self.btn_run.clicked.connect(self.run_asr)
        lv.addWidget(self.btn_run)
        tip = label("中文口播建议 SenseVoice；采访、多人对话用 VibeVoice（自动分说话人）；赶时间用 tiny / base。"
                    "识别不准的词写进「热词」，再用「智能纠错」批量改。", "tiny")
        tip.setWordWrap(True)
        lv.addWidget(tip)
        body.addWidget(left_col)

        right = QVBoxLayout()
        right.setSpacing(0)
        body.addLayout(right, 1)
        right.addWidget(self._build_result(), 1)
        return page

    # ---- 设置卡
    def _build_settings(self):
        c = Card(margins=(16, 12, 16, 12), spacing=8)
        c.box.addWidget(label("识别设置", "label"))

        self.cmb_engine = Combo()
        self.cmb_engine.addItem("Whisper（多语种 · CPU/GPU 可选）", "whisper")
        self.cmb_engine.addItem("SenseVoice（中文增强 · CPU）", "sense")
        self.cmb_engine.addItem("VibeVoice（多人分人 · 需显卡）", "vibe")
        self.cmb_engine.setCurrentIndex(max(0, self.cmb_engine.findData(self.config.get("engine", "sense"))))
        self.cmb_engine.currentIndexChanged.connect(self._engine_changed)

        self.cmb_size = Combo()
        saved_size = self.config.get("whisper_size", "small")
        self._whisper_size = saved_size if saved_size in SIZE_DESC else "small"
        for key, name, desc, _mb in SPECS:
            mark = "✓ " if asr.whisper_installed(key) else "· "
            self.cmb_size.addItem(f"{mark}{name} · {desc}", key)
        self.cmb_size.setCurrentIndex(max(0, self.cmb_size.findData(self._whisper_size)))
        self.cmb_size.currentIndexChanged.connect(self._size_changed)

        self.lb_size_ro = QLabel("SenseVoice 中文增强 · 无需选档")
        self.lb_size_ro.setObjectName("readonlyField")
        self.lb_size_ro.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.lb_size_ro.setMinimumHeight(38)
        self.size_stack = QStackedWidget()
        self.size_stack.setStyleSheet("QStackedWidget { background: transparent; border: none; }")
        self.size_stack.addWidget(self.cmb_size)
        self.size_stack.addWidget(self.lb_size_ro)

        self.cmb_lang = Combo()
        for key, name in asr.LANGS:
            self.cmb_lang.addItem(name, key)
        self.cmb_lang.setCurrentIndex(max(0, self.cmb_lang.findData(self.config.get("language", "zh"))))

        self.ed_hot = QLineEdit()
        self.ed_hot.setPlaceholderText("地名、菜名、人名，逗号分隔")
        self.ed_hot.setText(str(self.config.get("hotwords", "") or ""))
        self.ed_hot.editingFinished.connect(self._save_hotwords)

        for text, widget in (("引擎", self.cmb_engine), ("模型", self.size_stack),
                             ("语言", self.cmb_lang), ("热词", self.ed_hot)):
            row = QHBoxLayout()
            row.setSpacing(10)
            lab = label(text, "label")
            lab.setFixedWidth(38)
            row.addWidget(lab)
            row.addWidget(widget, 1)
            c.box.addLayout(row)

        self.lb_dev = label("", "tiny")
        self.lb_dev.setWordWrap(True)
        c.box.addWidget(self.lb_dev)
        self._engine_changed()
        return c

    # ---- 结果卡
    def _build_result(self):
        c = Card(margins=(20, 16, 20, 14), spacing=10)
        c.setMinimumWidth(480)
        head = QHBoxLayout()
        head.setSpacing(8)
        t = QLabel("识别结果")
        t.setObjectName("cardTitle")
        t.setMinimumHeight(26)
        self.lb_card_title = t
        head.addWidget(t)
        self.lb_meta = label("", "tiny")
        head.addWidget(self.lb_meta)
        head.addStretch(1)
        self.btn_fix = QPushButton("智能纠错")
        self.btn_copy = QPushButton("复制")
        self.btn_copy.setToolTip("复制全文到剪贴板")
        for b in (self.btn_fix, self.btn_copy):
            b.setObjectName("ghostFlat")
            b.setCursor(Qt.PointingHandCursor)
            b.setMinimumHeight(30)
            b.setEnabled(False)
            head.addWidget(b)
        self.btn_fix.clicked.connect(self._smart_fix)
        self.btn_copy.clicked.connect(self._copy)
        c.box.addLayout(head)
        self.lb_edit_hint = label("点句子可直接修改，回车生效", "tiny")
        c.box.addWidget(self.lb_edit_hint)

        # 人物改名区：标题行 + 可折叠的竖列名单（人数多时名单内部滚动）
        self.speaker_bar = QFrame()
        self.speaker_bar.setObjectName("speakerCard")
        self.speaker_bar.setStyleSheet(
            f"QFrame#speakerCard {{ background: {C['panel']}; border: 1px solid {C['line']};"
            f" border-radius: 12px; }}")
        sb_lay = QVBoxLayout(self.speaker_bar)
        sb_lay.setContentsMargins(14, 10, 14, 10)
        sb_lay.setSpacing(8)

        head_row = QHBoxLayout()
        head_row.setSpacing(8)
        self.lb_speaker_title = label("人物改名", "tiny")
        head_row.addWidget(self.lb_speaker_title)
        head_row.addStretch(1)
        self.btn_speaker_toggle = QPushButton("▾")
        self.btn_speaker_toggle.setCursor(Qt.PointingHandCursor)
        self.btn_speaker_toggle.setFixedSize(24, 24)
        self.btn_speaker_toggle.setStyleSheet(
            f"QPushButton {{ background: transparent; border: none; color: {C['sub']};"
            f" font-size: 13px; }} QPushButton:hover {{ color: {C['text']}; }}")
        self.btn_speaker_toggle.clicked.connect(self._toggle_speaker)
        head_row.addWidget(self.btn_speaker_toggle)
        sb_lay.addLayout(head_row)

        self.speaker_body = QWidget()
        self.speaker_body.setVisible(False)
        body_lay = QVBoxLayout(self.speaker_body)
        body_lay.setContentsMargins(0, 0, 0, 0)
        body_lay.setSpacing(6)
        self.speaker_scroll = QScrollArea()
        self.speaker_scroll.setWidgetResizable(True)
        self.speaker_scroll.setFrameShape(QFrame.NoFrame)
        self.speaker_scroll.setFixedHeight(158)
        self._speaker_host = QWidget()
        self._speaker_rows_lay = QVBoxLayout(self._speaker_host)
        self._speaker_rows_lay.setContentsMargins(0, 0, 0, 0)
        self._speaker_rows_lay.setSpacing(6)
        self.speaker_scroll.setWidget(self._speaker_host)
        body_lay.addWidget(self.speaker_scroll)
        sb_lay.addWidget(self.speaker_body)
        c.box.addWidget(self.speaker_bar)

        srow = QHBoxLayout()
        srow.setSpacing(0)
        self.st_used = label("—", "statValue")
        self.st_dur = label("—", "statValue")
        self.st_rt = label("—", "statValue")
        self.st_n = label("—", "statValue")
        for val, cap in ((self.st_used, "本次转写用时"), (self.st_dur, "实际转写时长"),
                         (self.st_rt, "实时倍速"), (self.st_n, "句数")):
            box = QVBoxLayout()
            box.setSpacing(1)
            box.addWidget(val)
            box.addWidget(label(cap, "tiny"))
            holder = QWidget()
            holder.setLayout(box)
            holder.setMinimumWidth(92)
            srow.addWidget(holder, 1)
        srow.addStretch(0)
        c.box.addLayout(srow)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.NoFrame)
        holder = QWidget()
        holder.setStyleSheet("background: transparent;")
        self.vbox = QVBoxLayout(holder)
        self.vbox.setContentsMargins(0, 0, 6, 0)
        self.vbox.setSpacing(0)
        self.vbox.addStretch(1)
        self.scroll.setWidget(holder)

        self.result_stack = QStackedWidget()
        empty_page = QWidget()
        el = QVBoxLayout(empty_page)
        el.setContentsMargins(0, 0, 0, 0)
        el.addStretch(1)
        self.empty = label("转写结果会逐句显示在这里，每句都带时间轴，可直接修改文字", "hint")
        self.empty.setAlignment(Qt.AlignCenter)
        el.addWidget(self.empty)
        el.addStretch(1)
        self.result_stack.addWidget(empty_page)
        self.result_stack.addWidget(self.scroll)
        c.box.addWidget(self.result_stack, 1)

        foot = QHBoxLayout()
        foot.setSpacing(8)
        foot.addStretch(1)
        self.ck_speaker = QCheckBox("人物")
        self.ck_speaker.setChecked(bool(self.config.get("export_speaker", False)))
        self.ck_speaker.setCursor(Qt.PointingHandCursor)
        self.ck_speaker.setToolTip("导出 SRT / ASS / VTT 时是否带上人物前缀")
        self.ck_speaker.toggled.connect(self._save_export_speaker)
        self.btn_save = QPushButton("保存")
        self.btn_save.setObjectName("primary")
        self.btn_save.setCursor(Qt.PointingHandCursor)
        self.btn_save.setFixedSize(92, 38)
        self.btn_save.setEnabled(False)
        self.btn_save.setToolTip("按右侧选择的格式保存")
        self.cmb_export = Combo()
        self.cmb_export.setFixedWidth(188)
        for key, name, _filt, desc in EXPORT_FORMATS:
            self.cmb_export.addItem(f"{name} · {desc.split('，')[0]}", key)
        saved_fmt = self.config.get("export_format", "srt")
        self.cmb_export.setCurrentIndex(max(0, self.cmb_export.findData(saved_fmt)))
        self.cmb_export.setToolTip("选择保存格式")
        self.btn_save.clicked.connect(self._export_selected)
        self.cmb_export.currentIndexChanged.connect(self._save_export_format)
        foot.addWidget(self.ck_speaker)
        foot.addWidget(self.btn_save)
        foot.addWidget(self.cmb_export)
        c.box.addLayout(foot)
        return c

    def _build_overlay(self, parent):
        ov = QFrame(parent)
        ov.setObjectName("loadOverlay")
        lay = QVBoxLayout(ov)
        lay.setAlignment(Qt.AlignCenter)
        self.ov_title = QLabel("正在加载识别模型…")
        self.ov_title.setObjectName("h1")
        self.ov_title.setAlignment(Qt.AlignCenter)
        lay.addWidget(self.ov_title)
        bar = QProgressBar()
        bar.setRange(0, 0)
        bar.setFixedSize(220, 6)
        lay.addWidget(bar, 0, Qt.AlignHCenter)
        self.ov_tip = QLabel("首次加载大模型会慢一些，界面可能短暂停顿，属正常")
        self.ov_tip.setAlignment(Qt.AlignCenter)
        self.ov_tip.setObjectName("hint")
        lay.addWidget(self.ov_tip)
        ov.hide()
        return ov

    # ---- 页切换
    def _switch(self, idx: int):
        if hasattr(self, "hw_panel") and self.hw_panel.isVisible():
            self.hw_panel.hide()
        self.stack.setCurrentIndex(idx)
        for i, (b, kind) in enumerate(self.nav_buttons):
            active = i == idx
            b.setProperty("active", active)
            b.setIcon(glyph_icon(kind, C["accent"] if active else C["sub"], 16))
            b.style().unpolish(b)
            b.style().polish(b)
        self.lb_page_title.setText(self.TITLES.get(idx, ""))
        page = self.stack.widget(idx)
        if hasattr(page, "refresh"):
            page.refresh()
        if idx == 0 and not self.result:
            self._status("就绪 · 选择文件开始")
        elif idx == 1:
            self._status("对轴 · 文稿与音频对时间轴")
        elif idx == 4:
            self._status("设置 · 外观、软件说明与作者")

    def _goto_models(self, key: str = ""):
        self._switch(2)
        if key:
            try:
                self.page_models.focus_key(key)
            except Exception:
                log("定位模型失败：\n" + traceback.format_exc())

    def _goto_runtime(self):
        """从模型库跳到设置页的「运行组件」。"""
        self._switch(4)
        try:
            self.page_settings.focus_runtime()
        except Exception:
            log("定位运行组件失败：\n" + traceback.format_exc())

    # ---- 主题
    def set_theme(self, mode: str):
        theme.set_mode(mode)
        app = QApplication.instance()
        if app is not None:
            theme.reapply(app)
        self.config.set("theme", mode)
        self.config.save()
        self._apply_chrome()
        self._restyle_rows()
        self._restyle_speaker_bar()
        cur = self.stack.currentWidget()
        if hasattr(cur, "refresh"):
            cur.refresh()

    def _toggle_theme(self):
        self.set_theme("light" if self.config.get("theme", "light") == "dark" else "dark")

    def _apply_chrome(self):
        light = theme.is_light()
        self.side.setStyleSheet(f"""
            QFrame#sidebar {{ background: {_side_bg()}; border-right: 1px solid {C['line']}; }}
            QLabel#brandName {{ font-size: 15px; font-weight: 700; color: {C['text']}; }}
            QFrame#sideLine {{ background: {C['line']}; border: none; }}
            QPushButton#navItem {{ background: transparent; border: none; border-radius: 8px;
                text-align: left; padding-left: 21px; color: {C['sub']}; font-size: 12.5px; }}
            QPushButton#navItem:hover {{ background: {C['chip_hover']}; color: {C['text']}; }}
            QPushButton#navItem[active="true"] {{ background: {_accent_soft()}; color: {C['text']};
                border-left: 3px solid {C['accent']}; padding-left: 18px; font-weight: 600; }}
        """)
        for b, kind in self.nav_buttons:
            b.setIcon(glyph_icon(kind, C["accent"] if b.property("active") else C["sub"], 16))
        self.lb_page_title.setStyleSheet(
            f"font-size: 15px; font-weight: 600; color: {C['text']};")
        self.lb_card_title.setStyleSheet(
            f"font-size: 13px; font-weight: 700; color: {C['text']};")
        self._hbtn_theme.setStyleSheet(
            f"QPushButton#iconBtn {{ background: transparent; border: none; border-radius: 8px; }}"
            f"QPushButton#iconBtn:hover {{ background: {C['chip_hover']}; }}")
        self._hbtn_theme.setIcon(
            glyph_icon("sparkle", C["accent"] if light else C["sub"], 17))
        self.hw_card.apply_theme()
        tip = "硬件状态 · 点击查看 CPU / 显卡 / 内存占用"
        if getattr(self, "_gpu_text", ""):
            tip += f"\n{self._gpu_text}"
        self.hw_card.setToolTip(tip)
        if hasattr(self, "hw_panel"):
            self.hw_panel.apply_theme()
        ov_bg = QColor(C["bg"])
        ov_bg.setAlphaF(0.9)
        self.overlay.setStyleSheet(
            f"QFrame#loadOverlay {{ background: {ov_bg.name(QColor.HexArgb)}; }}")
        if hasattr(self, "page_settings"):
            self.page_settings.mark()

    def _edit_style(self):
        return (f"QLineEdit {{ background: transparent; border: 1px solid transparent;"
                f" border-radius: 6px; padding: 4px 6px; color: {C['text']}; font-size: 12.5px; }}"
                f"QLineEdit:hover {{ border-color: {C['line2']}; }}"
                f"QLineEdit:focus {{ border-color: {C['accent']}; background: {C['panel2']}; }}")

    def _speaker_edit_style(self):
        """人物改名输入框：常驻可见的圆角底板与边框。"""
        return (f"QLineEdit {{ background: {C['panel2']}; border: 1px solid {C['line']};"
                f" border-radius: 6px; padding: 4px 8px; color: {C['text']}; font-size: 12.5px; }}"
                f"QLineEdit:hover {{ border-color: {C['line2']}; }}"
                f"QLineEdit:focus {{ border-color: {C['accent']}; }}")

    def _restyle_rows(self):
        for edit in self._edits:
            edit.setStyleSheet(self._edit_style())
        for row in self._rows:
            row.setStyleSheet(self._row_style())

    def _restyle_speaker_bar(self):
        """主题切换后重设改名区颜色并按新主题重建名单。"""
        self.speaker_bar.setStyleSheet(
            f"QFrame#speakerCard {{ background: {C['panel']}; border: 1px solid {C['line']};"
            f" border-radius: 12px; }}")
        self.btn_speaker_toggle.setStyleSheet(
            f"QPushButton {{ background: transparent; border: none; color: {C['sub']};"
            f" font-size: 13px; }} QPushButton:hover {{ color: {C['text']}; }}")
        self._rebuild_speaker_bar()

    def _row_style(self):
        return (f"QFrame#asrRow {{ background: transparent;"
                f" border-bottom: 1px solid {C['line']}; }}")

    def _refresh_combos(self):
        cur = self.cmb_size.currentData()
        self.cmb_size.blockSignals(True)
        for i in range(self.cmb_size.count()):
            key = self.cmb_size.itemData(i)
            if key not in SIZE_DESC:
                continue
            name, desc, _mb = SIZE_DESC.get(key, ("", "", 0))
            self.cmb_size.setItemText(
                i, f"{'✓ ' if asr.whisper_installed(key) else '· '}{name} · {desc}")
        if cur in SIZE_DESC:
            self.cmb_size.setCurrentIndex(max(0, self.cmb_size.findData(cur)))
        self.cmb_size.blockSignals(False)
        self._engine_changed()

    def _size_changed(self, _idx=0):
        key = self.cmb_size.currentData()
        if key in SIZE_DESC:
            self._whisper_size = key

    def _engine_changed(self):
        engine = self.cmb_engine.currentData()
        vibe = engine == "vibe"
        sense = engine == "sense"
        if vibe and not getattr(self, "_vibe_ro", None):
            self._vibe_ro = QLabel("VibeVoice-ASR · 8B · 4bit 量化 · 自动识别语种")
            self._vibe_ro.setObjectName("readonlyField")
            self._vibe_ro.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
            self._vibe_ro.setMinimumHeight(38)
            self.size_stack.addWidget(self._vibe_ro)
        if self.cmb_size.currentData() in SIZE_DESC:
            self._whisper_size = self.cmb_size.currentData()
        self.cmb_size.setEnabled(not (sense or vibe))
        if vibe:
            self.size_stack.setCurrentWidget(self._vibe_ro)
        else:
            self.size_stack.setCurrentIndex(1 if sense else 0)
        self.cmb_lang.setEnabled(not (sense or vibe))
        self.ed_hot.setEnabled(True)
        if sense:
            self.lb_dev.setText("SenseVoice 支持 中文 / 英文 / 日文 / 韩文 / 粤语，自动识别语种，"
                                "标点和数字更规整；不读热词。"
                                + ("模型已安装。" if asr.sense_installed() else "模型未安装，去「模型库」下载。"))
        elif vibe:
            if not asr.vibe_installed():
                tip = "VibeVoice 权重未下载，去「模型库」点下载（约 15.5 GB）。"
            elif vibe_pack.missing():
                tip = ("VibeVoice 还缺运行组件（" + "、".join(vibe_pack.missing())
                       + "），去「模型库」点「装运行组件」。")
            else:
                tip = "已就绪：8B 模型 4bit 量化，首次加载 3–4 分钟，之后常驻显存。"
            self.lb_dev.setText("VibeVoice 自带说话人分离，结果会标「人物1 / 人物2」；"
                                "热词会作为背景提示一起喂给模型，能提高人名、术语的准确率。" + tip)
        else:
            size = self._whisper_size or "small"
            name = SIZE_DESC.get(size, ("", "", 0))[1]
            self.lb_dev.setText(f"当前 {name} 模型；大模型更准也更慢。"
                                + ("" if asr.whisper_installed(size) else " 该档尚未下载，去「模型库」。"))

    def _on_gpu(self, text: str):
        self._gpu_text = text
        tip = "硬件状态 · 点击查看 CPU / 显卡 / 内存占用"
        if text:
            tip += f"\n{text}"
        self.hw_card.setToolTip(tip)

    def _release_vram(self):
        """把 VibeVoice 权重从显存里卸掉：下次转写要重新冷加载，所以先问一遍。"""
        busy = getattr(self, "worker", None)
        if busy is not None and busy.isRunning():
            self.toast.show_text("正在转写，等这次结束再释放显存", 3800)
            return
        try:
            loaded = bool(asr.VibeEngine.loaded())
        except Exception:
            loaded = False
        if not loaded:
            self.toast.show_text("显存里没有 VibeVoice 权重，无需释放", 3200)
            return
        ans = QMessageBox.question(
            self, "释放显存",
            "会把 VibeVoice 的权重从显存里卸掉，立刻腾出这几 GB。\n\n"
            "代价：下次转写要重新加载权重（3–4 分钟）。确定释放吗？",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if ans != QMessageBox.Yes:
            return
        try:
            asr.VibeEngine.reset()
        except Exception:
            log("释放显存失败：\n" + traceback.format_exc())
            self.toast.show_text("释放失败，详情见日志", 3600)
            return
        self.toast.show_text("已释放显存，下次转写会重新加载权重", 4200)
        self._status("已释放 VibeVoice 显存")

    def _toggle_hardware(self):
        if self.hw_panel.isVisible():
            self.hw_panel.hide()
            return
        self.hw_panel.show()
        self.hw_panel.adjustSize()
        self._place_hardware_panel()
        self.hw_panel.raise_()

    def _place_hardware_panel(self):
        if not hasattr(self, "hw_panel") or not self.hw_panel.isVisible():
            return
        root = self.centralWidget()
        h = self.hw_panel.height() or self.hw_panel.sizeHint().height()
        y = max(12, root.height() - h - 128)
        self.hw_panel.move(18, y)

    def _sync_stars(self, force: bool = False):
        """启动时自动跑一次；force=True 供模型库的按钮手动再跑。"""
        if getattr(self, "_star_sync", None) is None:
            self._star_sync = github_stars.StarSync(self)
            self._star_sync.updated.connect(self._on_stars)
            self._star_sync.finished.connect(self._on_stars_done)
        return self._star_sync.start()

    def _on_stars(self, data: dict):
        at = int(data.get("_at") or time.time())
        clean = {k: v for k, v in data.items()
                 if k in ("openai", "faster", "sense", "vibe")}
        old = self.config.get("github_stars", {})
        merged = dict(old) if isinstance(old, dict) else {}
        merged.update(clean)
        self.config.set("github_stars", merged)
        self.config.set("github_stars_at", at)
        self.config.save()
        self.page_models.set_stars(merged, at)

    def _on_stars_done(self, data: dict):
        try:
            got = int(data.get("_got") or 0)
        except Exception:
            got = 0
        self.page_models.star_sync_done(got)

    def _status(self, text: str):
        self._lb_footer.setText(text)

    def _sync_empty(self):
        has = bool(self.result and self.result.get("segments"))
        self.result_stack.setCurrentIndex(1 if has else 0)
        for b in (self.btn_fix, self.btn_copy, self.btn_save):
            b.setEnabled(has)
        if has:
            self._rebuild_speaker_bar()
        else:
            self.speaker_bar.setVisible(False)

    def _clear_rows(self):
        while self.vbox.count() > 1:
            item = self.vbox.takeAt(0)
            w = item.widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()
        self._rows.clear()
        self._edits.clear()

    # ---- 转写
    def run_asr(self):
        if self.worker is not None and self.worker.isRunning():
            return
        if not getattr(self.src, "path", None):
            self.toast.show_text("请先选一个音频或视频文件")
            return
        engine = self.cmb_engine.currentData()
        size = self.cmb_size.currentData()
        if size not in SIZE_DESC:
            size = self._whisper_size
        lang = self.cmb_lang.currentData() or "auto"
        hot = self.ed_hot.text().strip()
        self.config.set("engine", engine)
        self.config.set("whisper_size", size)
        self.config.set("language", lang)
        self.config.set("hotwords", hot)
        self.config.save()

        if engine == "sense" and not asr.sense_installed():
            self.toast.show_text("SenseVoice 未安装，已切到模型库，点「下载」即可")
            self._goto_models("sense")
            return
        if engine == "vibe":
            if not asr.vibe_installed():
                self.toast.show_text("VibeVoice 权重未下载，已切到模型库（约 15.5 GB）", 4600)
                self._goto_models("vibe")
                return
            if vibe_pack.missing():
                self.toast.show_text("VibeVoice 缺运行组件，已切到模型库，点「装运行组件」", 4600)
                self._goto_models("vibe")
                return
        if engine not in ("sense", "vibe") and not asr.whisper_installed(size):
            self.toast.show_text(f"{size} 未安装，已切到模型库，点「下载」即可")
            self._goto_models(size)
            return

        self.src.stop()
        self._clear_rows()
        self.result = None
        self._alias = {}
        self._reset_stats()
        self._sync_empty()
        self.btn_run.setEnabled(False)
        self.btn_run.setText("转写中…")
        self.lb_meta.setText("准备中…")
        self._status("正在加载识别模型…")
        if engine == "vibe":
            self.ov_title.setText("正在加载 VibeVoice（首次约 3–4 分钟）…")
        elif engine != "sense":
            self.ov_title.setText(f"正在加载 {SIZE_DESC.get(size, ('', size, 0))[0]} 模型…")
        else:
            self.ov_title.setText("正在加载 SenseVoice…")
        self._show_overlay(True)

        a, b = self.src.range_sec()
        if b - a < 0.5:
            a, b = 0.0, None
        elif b >= (self.src._range_total - 0.5):
            b = None
        self.worker = AsrWorker(self.src.path, engine, size, lang, a, b, hot, self)
        self.worker.status.connect(self._on_status)
        self.worker.done.connect(self._on_done)
        self.worker.fail.connect(self._on_fail)
        self.worker.start()

    def _show_overlay(self, show: bool):
        if show:
            self.overlay.setGeometry(QRect(0, 0, self.centralWidget().width(),
                                           self.centralWidget().height()))
            self.overlay.show()
            self.overlay.raise_()
        else:
            self.overlay.hide()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if hasattr(self, "overlay") and self.overlay.isVisible():
            self._show_overlay(True)
        self._place_hardware_panel()

    def _on_status(self, text: str):
        self._status(text)
        self.lb_meta.setText(text)
        if "就绪" in text or "转写中" in text:
            QTimer.singleShot(150, lambda: self._show_overlay(False))

    def _reset_stats(self):
        for lb in (self.st_used, self.st_dur, self.st_rt, self.st_n):
            lb.setText("—")

    def _set_stats(self, used: float, clip_len: float, total: float):
        hour = clip_len >= 3600
        self.st_used.setText(f"{used:.1f} 秒" if used >= 0.1 else "—")
        self.st_dur.setText(fmt_hms(clip_len, hour))
        self.st_rt.setText(f"{clip_len / used:.1f}x" if used >= 0.1 and clip_len > 0 else "—")

    def _on_done(self, res: dict):
        self._show_overlay(False)
        self.result = res
        self._alias = {}
        engine = res.get("engine") or "whisper"
        if engine == "sense":
            model = "SenseVoice"
        elif engine == "vibevoice":
            model = "VibeVoice-ASR 8B"
        else:
            model = self.cmb_size.currentText() or ""
        try:
            rec = hist.add_transcription(res, engine, model)
            self.current_record = rec.get("id", "")
        except Exception:
            self.current_record = ""
            log("写入转写记录失败：\n" + traceback.format_exc())
        self.btn_run.setEnabled(True)
        self.btn_run.setText("开始转写")
        if engine == "sense":
            lang_name = "SenseVoice"
        elif engine == "vibevoice":
            n_spk = int(res.get("speaker_count") or 0)
            lang_name = "VibeVoice" + (f" · {n_spk} 人" if n_spk > 1 else "")
        else:
            lang_name = next((n for k, n in asr.LANGS if k == res.get("language")),
                             res.get("language"))
        used = float(res.get("seconds", 0) or 0)
        clip_a = float(res.get("clip_start", 0) or 0)
        clip_b = res.get("clip_end") or float(res.get("duration", 0) or 0)
        self.lb_meta.setText(f"{lang_name} · {len(res.get('segments', []))} 句")
        self._set_stats(used, clip_b - clip_a, float(res.get("duration", 0) or 0))
        self.st_n.setText(str(len(res.get("segments", []))))
        self._render_rows()
        self._rebuild_speaker_bar()
        self._sync_empty()
        try:
            self.page_outputs.refresh()
        except Exception:
            pass
        self._status("转写完成 · 可直接改句子，或选择格式保存")
        self.toast.show_text("转写完成，可以逐句修改再导出")

    def load_record(self, rec: dict):
        segs = [dict(s) for s in (rec.get("segs") or [])]
        if not segs:
            self.toast.show_text("这条记录只有导出文件，没有逐句数据")
            return
        text = rec.get("text") or "\n".join(s.get("text", "") for s in segs)
        res = {
            "path": rec.get("source") or "",
            "engine": rec.get("engine") or "whisper",
            "language": rec.get("language") or "",
            "duration": float(rec.get("duration", 0) or 0),
            "clip_start": float(rec.get("clip_start", 0) or 0),
            "clip_end": rec.get("clip_end"),
            "seconds": float(rec.get("seconds", 0) or 0),
            "segments": segs,
            "text": text,
        }
        self.result = res
        self._alias = {}
        self.current_record = rec.get("id", "")
        src = res["path"]
        if src and Path(src).exists():
            self.src.set_file(src)
        idx = self.cmb_engine.findData(res.get("engine") or "whisper")
        if idx >= 0 and idx != self.cmb_engine.currentIndex():
            self.cmb_engine.setCurrentIndex(idx)
        self._clear_rows()
        self._render_rows()
        self._rebuild_speaker_bar()
        self._sync_empty()
        used = float(res.get("seconds", 0) or 0)
        a = float(res.get("clip_start", 0) or 0)
        b = res.get("clip_end") or float(res.get("duration", 0) or 0)
        eng = {"sense": "SenseVoice", "vibevoice": "VibeVoice"}.get(
            res.get("engine"), "Whisper")
        if res.get("engine") == "vibevoice":
            n_spk = len({s.get("speaker") for s in segs if s.get("speaker")})
            eng += f" · {n_spk} 人" if n_spk > 1 else ""
        self.lb_meta.setText(f"{eng} · {len(segs)} 句")
        self._set_stats(used, b - a, float(res.get("duration", 0) or 0))
        self.st_n.setText(str(len(segs)))
        self._switch(0)
        self._status("已载入历史记录，可继续改句子或重新导出")
        self.toast.show_text("已载入记录，接着改或导出都行")

    def _on_fail(self, msg: str):
        self._show_overlay(False)
        self.btn_run.setEnabled(True)
        self.btn_run.setText("开始转写")
        self.lb_meta.setText("转写失败")
        self._status(f"转写失败：{msg}")
        self.toast.show_text(f"转写失败：{msg}", 4600)

    def _render_rows(self):
        self._clear_rows()
        segs = (self.result or {}).get("segments", [])
        alias = self._alias
        order = _speaker_order(segs)
        for seg in segs:
            row = QFrame()
            row.setObjectName("asrRow")
            row.setStyleSheet(self._row_style())
            h = QHBoxLayout(row)
            h.setContentsMargins(2, 8, 2, 8)
            h.setSpacing(10)
            stamp = label(f"{fmt_time(seg['start'])} → {fmt_time(seg['end'])}", "tiny")
            stamp.setFixedWidth(96)
            h.addWidget(stamp, alignment=Qt.AlignTop)
            conf = float(seg.get("conf", 0) or 0)
            dot = label("需核对", "tiny")
            dot.setFixedWidth(34)
            dot.setStyleSheet("color: #E9A23B;")
            dot.setVisible(bool(conf and conf < -1.0))
            h.addWidget(dot, alignment=Qt.AlignTop)
            spk = seg.get("speaker") or ""
            if spk:
                shown = asr.display_name(spk, alias)
                color = _speaker_color(spk, order)
                c_bg = QColor(color); c_bg.setAlphaF(0.12)
                c_bd = QColor(color); c_bd.setAlphaF(0.45)
                tag = QLabel(shown)
                tag.setAlignment(Qt.AlignCenter)
                tag.setStyleSheet(
                    f"QLabel {{ background: {c_bg.name(QColor.HexArgb)}; color: {color};"
                    f" border: 1px solid {c_bd.name(QColor.HexArgb)}; border-radius: 9px;"
                    f" font-size: 11px; font-weight: 600; padding: 2px 8px; }}")
                h.addWidget(tag, alignment=Qt.AlignTop)
            edit = QLineEdit(seg["text"])
            edit.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
            edit.setCursorPosition(0)
            edit.setStyleSheet(self._edit_style())
            edit.editingFinished.connect(lambda s=seg, e=edit: self._on_row_edited(s, e))
            h.addWidget(edit, 1)
            self.vbox.insertWidget(self.vbox.count() - 1, row)
            self._rows.append(row)
            self._edits.append(edit)
        self.vbox.activate()

    def _on_row_edited(self, seg: dict, edit: QLineEdit):
        text = edit.text().strip()
        if not text:
            edit.setText(seg.get("text", ""))
            return
        if text != seg.get("text"):
            seg["text"] = text
            if self.result is not None:
                self.result["text"] = "\n".join(r["text"] for r in self.result.get("segments", []))
                self._sync_record()
            self._status("已修改一句，导出用改后的文字")

    def _sync_record(self):
        if not self.result or not self.current_record:
            return
        try:
            hist.update_segments(self.current_record, self.result.get("segments", []),
                                 self.result.get("text", ""))
        except Exception:
            log("同步记录失败：\n" + traceback.format_exc())

    def _save_hotwords(self):
        self.config.set("hotwords", self.ed_hot.text().strip())
        self.config.save()

    def _save_export_speaker(self, *_):
        self.config.set("export_speaker", self.ck_speaker.isChecked())
        self.config.save()

    def _toggle_speaker(self):
        expanded = not self.speaker_body.isVisible()
        self._apply_speaker_expanded(expanded)
        self.config.set("speaker_expanded", expanded)
        self.config.save()

    def _apply_speaker_expanded(self, expanded: bool):
        self.speaker_body.setVisible(expanded)
        self.btn_speaker_toggle.setText("▴" if expanded else "▾")

    def _rebuild_speaker_bar(self):
        """按当前结果去重人物，填充竖列名单；无人物标签时隐藏。"""
        while self._speaker_rows_lay.count():
            item = self._speaker_rows_lay.takeAt(0)
            w = item.widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()
        segs = (self.result or {}).get("segments", [])
        order, counts, speakers = {}, {}, []
        for s in segs:
            spk = s.get("speaker") or ""
            if not spk:
                continue
            counts[spk] = counts.get(spk, 0) + 1
            if spk not in order:
                order[spk] = len(speakers)
                speakers.append(spk)
        alias = self._alias
        self.speaker_bar.setVisible(len(speakers) >= 1)
        if not speakers:
            return
        self._apply_speaker_expanded(bool(self.config.get("speaker_expanded", False)))
        for spk in speakers:
            color = _speaker_color(spk, order)
            shown = asr.display_name(spk, alias)
            row = QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(8)
            dot = QLabel()
            dot.setFixedSize(10, 10)
            dot.setStyleSheet(f"background: {color}; border-radius: 5px;")
            row.addWidget(dot, alignment=Qt.AlignVCenter)
            ed = QLineEdit(str(alias.get(spk, "")))
            ed.setPlaceholderText(shown)
            ed.setMinimumWidth(120)
            ed.setMinimumHeight(30)
            ed.setStyleSheet(self._speaker_edit_style())
            ed.editingFinished.connect(lambda s=spk, e=ed: self._rename_speaker(s, e))
            row.addWidget(ed, 1, Qt.AlignVCenter)
            cnt = QLabel(f"{counts.get(spk, 0)} 句")
            cnt.setStyleSheet(f"color: {C['sub2']}; font-size: 11px;")
            row.addWidget(cnt, alignment=Qt.AlignVCenter)
            host = QWidget()
            host.setFixedHeight(34)
            host.setLayout(row)
            self._speaker_rows_lay.addWidget(host)

    def _rename_speaker(self, spk: str, edit: QLineEdit):
        name = edit.text().strip()
        if name:
            self._alias[spk] = name
        else:
            self._alias.pop(spk, None)
        self._render_rows()
        self._rebuild_speaker_bar()

    def _smart_fix(self):
        if not self.result or not self.result.get("segments"):
            return
        dlg = FixDialog(self.config, self)
        if dlg.exec() != QDialog.Accepted:
            return
        rules = dlg.rules()
        clean, punct = dlg.flags()
        self.config.set("fix_rules", [[a, b] for a, b in rules])
        self.config.set("fix_clean", clean)
        self.config.set("fix_punct", punct)
        self.config.save()

        changed = 0
        for seg, edit in zip(self.result["segments"], self._edits):
            old = seg.get("text", "")
            new = old
            for a, b in rules:
                new = new.replace(a, b)
            if clean:
                new = re.sub(r"(^|[，。！？、；：\s])(嗯|呃|啊|哎|诶)(?=[，。！？、；：\s]|$)", r"\1", new)
                new = re.sub(r"^(嗯|呃|啊|哎|诶)[，、]?", "", new)
            if punct:
                if re.search(r"[\u4e00-\u9fff]", new):
                    new = new.replace(" ", "").replace(",", "，").replace(".", "。")
                    new = (new.replace("?", "？").replace("!", "！")
                           .replace(":", "：").replace(";", "；"))
                new = re.sub(r"([，。！？、；：])\1+", r"\1", new)
                new = re.sub(r"[，,]+$", "，", new.strip())
                if new and new[-1] not in "。！？…，；：":
                    new = new.rstrip("，") + "。"
            new = new.strip()
            if new and new != old:
                seg["text"] = new
                edit.setText(new)
                changed += 1
        if self.result:
            self.result["text"] = "\n".join(r["text"] for r in self.result["segments"])
            self._sync_record()
        msg = f"已纠正 {changed} 句，其余可直接在句子上改" if changed else "没有命中替换规则，可直接手动改句子"
        self._status(msg)
        self.toast.show_text(msg)

    def _save_export_format(self, _idx=0):
        key = self.cmb_export.currentData() or "srt"
        self.config.set("export_format", key)
        self.config.save()

    def _export_selected(self):
        kind = self.cmb_export.currentData() or "srt"
        self._export(kind)

    def _export(self, kind: str):
        if not self.result:
            return
        info = next((x for x in EXPORT_FORMATS if x[0] == kind), EXPORT_FORMATS[0])
        key, name, filt, _desc = info
        stem = Path(self.result.get("path", "transcript")).stem
        last = self.config.get("save_dir") or ""
        base = Path(last) if last and Path(last).exists() else (OUTPUTS_DIR / "字幕")
        base.mkdir(parents=True, exist_ok=True)
        dst, _ = QFileDialog.getSaveFileName(
            self, f"保存 {name}", str(base / f"{stem}.{key}"), f"{filt};;所有文件 (*)")
        if not dst:
            return
        try:
            fn = getattr(asr, f"save_{key}")
            if key in ("srt", "ass", "vtt"):
                alias = self._alias
                fn(self.result, dst, self.ck_speaker.isChecked(), alias)
            else:
                fn(self.result, dst)
        except Exception as e:
            self.toast.show_text(f"保存失败：{e}", 4600)
            return
        self.config.set("save_dir", str(Path(dst).parent))
        self.config.set("export_format", key)
        self.config.save()
        if self.current_record:
            try:
                hist.attach_export(self.current_record, key, dst)
            except Exception:
                log("挂导出记录失败：\n" + traceback.format_exc())
        self._status(f"已保存 {name}：{dst}")
        self.toast.show_text(f"{name} 已保存到 {Path(dst).name}")
        self.page_outputs.refresh()

    def _copy(self):
        if not self.result:
            return
        QApplication.clipboard().setText(asr.to_txt(self.result).strip())
        self._status("全文已复制到剪贴板")
        self.toast.show_text("全文已复制")

    def closeEvent(self, e):
        self.config.set("win_w", self.width())
        self.config.set("win_h", self.height())
        self.config.save()
        self.src.stop()
        try:
            self.page_align.shutdown()
        except Exception:
            pass
        try:
            self.page_models.shutdown()   # 等下载线程收尾，避免句柄悬空
        except Exception:
            log("关闭时收尾下载线程失败：\n" + traceback.format_exc())
        try:
            self.page_settings.shutdown()  # 终止 GPU 安装线程与 pip 子进程
        except Exception:
            log("关闭时收尾 GPU 安装线程失败：\n" + traceback.format_exc())
        super().closeEvent(e)



