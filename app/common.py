# -*- coding: utf-8 -*-
"""拾音成字 · 公共配置与工具函数。"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
WHISPER_DIR = MODELS_DIR / "whisper"
SENSE_DIR = MODELS_DIR / "sensevoice"
VIBE_DIR = MODELS_DIR / "vibevoice"
PUNCT_DIR = MODELS_DIR / "punctuation"
OUTPUTS_DIR = ROOT / "outputs"
CONFIG_PATH = ROOT / "config.json"
LOG_DIR = ROOT / "logs"


def log(text: str):
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        with open(LOG_DIR / "app.log", "a", encoding="utf-8") as f:
            f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {text}\n")
    except Exception:
        pass


LEFTOVER_SUFFIXES = (".part", ".incomplete", ".lock")


def clean_model_leftovers(max_age_hours: float = 2.0) -> list:
    """清扫 models 目录里下载遗留的临时文件，返回被删掉的路径列表。

    清理对象：
    * ``.cache`` 目录（huggingface_hub 在模型目录里建的下载缓存，锁文件就在里面）
    * ``*.part`` / ``*.incomplete`` / ``*.lock`` 半成品与锁文件

    只清理超过 max_age_hours 没写入过的，避免误删另一个实例正在下载的临时文件。
    这一步不涉及任何模型本体，出错只记日志，不影响启动。
    """
    import shutil

    if not MODELS_DIR.is_dir():
        return []
    removed = []
    cutoff = time.time() - max_age_hours * 3600
    try:
        for dirpath, dirnames, filenames in os.walk(MODELS_DIR):
            base = Path(dirpath)
            for d in list(dirnames):
                if d.lower() != ".cache":
                    continue
                target = base / d
                try:
                    stamps = [p.stat().st_mtime for p in target.rglob("*") if p.is_file()]
                    newest = max(stamps) if stamps else target.stat().st_mtime
                except OSError:
                    newest = 0
                if newest < cutoff:
                    shutil.rmtree(target, ignore_errors=True)
                    removed.append(str(target))
                    dirnames.remove(d)
            for name in filenames:
                if not name.lower().endswith(LEFTOVER_SUFFIXES):
                    continue
                p = base / name
                try:
                    if p.stat().st_mtime < cutoff:
                        p.unlink()
                        removed.append(str(p))
                except OSError:
                    pass
    except Exception:
        log("模型残留清理失败：\n" + traceback.format_exc())
    if removed:
        log(f"启动清理模型下载残留 {len(removed)} 项：" + "；".join(removed[:20]))
    return removed


class Config:
    """极简 JSON 配置：主题、默认模型、输出目录、纠错词典等。"""

    DEFAULTS = {
        "theme": "light",
        "engine": "sense",
        "whisper_size": "small",
        "language": "auto",
        "hotwords": "",
        "save_dir": "",
        "sense_speed": "auto",
        "fix_rules": [],
        "fix_clean": True,
        "fix_punct": True,
        "export_speaker": False,
        "speaker_expanded": False,
        "win_w": 1440,
        "win_h": 920,
    }

    def __init__(self):
        self.data = dict(self.DEFAULTS)
        try:
            if CONFIG_PATH.exists():
                loaded = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self.data.update(loaded)
        except Exception:
            pass
        # 旧版本曾把人名别名全局持久化，现已改为按结果临时生效，剔除残留键
        self.data.pop("speaker_alias", None)

    def get(self, key, default=None):
        return self.data.get(key, self.DEFAULTS.get(key, default))

    def set(self, key, value):
        self.data[key] = value

    def save(self):
        try:
            CONFIG_PATH.write_text(json.dumps(self.data, ensure_ascii=False, indent=2),
                                   encoding="utf-8")
        except Exception:
            log("配置保存失败：\n" + traceback.format_exc())


def probe_duration(path) -> float:
    """秒；失败返回 0。"""
    try:
        import av
        with av.open(str(path)) as c:
            if c.duration:
                return float(c.duration) / 1_000_000
            st = c.streams.audio[0] if c.streams.audio else c.streams.video[0]
            if st.duration and st.time_base:
                return float(st.duration * st.time_base)
    except Exception:
        return 0.0
    return 0.0


def fmt_ms(ms) -> str:
    sec = max(0, int(ms // 1000))
    return f"{sec // 60:02d}:{sec % 60:02d}"


def fmt_hms(sec: float, hour: bool = False) -> str:
    sec = max(0, int(sec or 0))
    h, m, s = sec // 3600, (sec % 3600) // 60, sec % 60
    if hour or h:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def fmt_time(sec: float) -> str:
    sec = max(0.0, float(sec or 0))
    return f"{int(sec // 60):02d}:{int(sec % 60):02d}"


def parse_time(text):
    text = (text or "").strip().replace("：", ":").replace(" ", "")
    if not text:
        return None
    try:
        if ":" in text:
            sec = 0.0
            for part in text.split(":"):
                sec = sec * 60 + float(part or 0)
            return sec
        return float(text)
    except ValueError:
        return None


VIDEO_EXTS = {"mp4", "mov", "mkv", "avi", "flv", "webm", "m4v", "wmv", "mpg", "mpeg", "ts"}
AUDIO_EXTS = {"wav", "mp3", "flac", "m4a", "ogg", "aac", "wma", "opus", "aiff", "amr"}
ASR_EXTS = " ".join(f"*.{e}" for e in sorted(VIDEO_EXTS | AUDIO_EXTS))
