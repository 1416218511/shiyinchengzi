"""语音转字幕：faster-whisper 封装（含 SRT / TXT / ASS / VTT / JSON 导出）。

模型放在 models\\whisper 下，跟着便携包走；CUDA 需要 torch 自带的 cublas/cuDNN，
所以在加载前把 torch\\lib 加进 DLL 搜索路径。
"""
from __future__ import annotations

import gc
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Callable, Optional

from .common import PUNCT_DIR, SENSE_DIR, VIBE_DIR, WHISPER_DIR, log
from .model_scan import sense_paths, vibe_paths, whisper_model_path

# transformers 5.x 加载模型时会从 Hub 自动拉 liger-kernels 等加速内核，这些内核第一行就是
# import triton；triton 只有 Linux 的 wheel，Windows 装不上，会在加载 VibeVoice 时直接抛
# ModuleNotFoundError: No module named 'triton'。这些内核只对训练里的 fused 算子有意义，
# 推理用不到，关掉既不影响速度也不需要联网下载内核。
os.environ.setdefault("USE_HUB_KERNELS", "NO")



MODELS = [
    ("tiny", "极速", "约 75 MB，适合先看效果"),
    ("base", "快速", "约 145 MB"),
    ("small", "均衡", "约 484 MB，日常口播够用"),
    ("medium", "高精度", "约 1.5 GB，中文更准（推荐交付）"),
    ("large-v3", "最高精度", "约 3.1 GB，最慢"),
]

LANGS = [
    ("auto", "自动识别"),
    ("zh", "中文"),
    ("en", "英文"),
    ("ja", "日语"),
    ("ko", "韩语"),
    ("ru", "俄语"),
    ("fr", "法语"),
    ("de", "德语"),
    ("es", "西班牙语"),
]


def _add_torch_dlls():
    """ctranslate2 在 Windows 上找不到 cublas64_12 / cudnn64_9，用 torch 自带的。"""
    try:
        import torch

        lib = Path(torch.__file__).resolve().parent / "lib"
        if lib.exists():
            os.environ["PATH"] = str(lib) + os.pathsep + os.environ.get("PATH", "")
            try:
                os.add_dll_directory(str(lib))
            except Exception:
                pass
    except Exception:
        pass


class AsrEngine:
    """单例式封装：同一时间只留一个模型，换尺寸先卸载。"""

    _model = None
    _size: Optional[str] = None
    _device: str = ""
    _compute: str = ""

    @classmethod
    def loaded_size(cls) -> Optional[str]:
        return cls._size

    @classmethod
    def device_text(cls) -> str:
        if not cls._size:
            return ""
        return f"{cls._size} · {cls._device} · {cls._compute}"

    @classmethod
    def unload(cls):
        cls._model = None
        cls._size = None
        cls._device = ""
        cls._compute = ""
        try:
            import gc

            import torch

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    @classmethod
    def load(cls, size: str = "small", note: Optional[Callable[[str], None]] = None):
        if cls._model is not None and cls._size == size:
            return cls._model
        if cls._model is not None:
            cls.unload()
        _add_torch_dlls()
        from faster_whisper import WhisperModel

        WHISPER_DIR.mkdir(parents=True, exist_ok=True)
        local = whisper_model_path(size)
        if local is None:
            raise RuntimeError(
                f"Whisper「{size}」模型还没有下载。\n\n"
                f"请点右上角「模型」按钮在线下载，或手动把模型文件放到：\n{WHISPER_DIR / size}")
        t0 = time.time()
        err = None
        # 先试 GPU：显存够就用 float16，不够或驱动缺失就退回 CPU int8
        try:
            import torch

            if torch.cuda.is_available():
                cls._model = WhisperModel(str(local), device="cuda", compute_type="float16")
                cls._device, cls._compute = "GPU", "float16"
        except Exception as e:
            err = e
        if cls._model is None:
            cls._model = WhisperModel(str(local), device="cpu", compute_type="int8")
            cls._device, cls._compute = "CPU", "int8"
            if note:
                note(f"GPU 不可用（{str(err)[:60] if err else '显存不足'}），已切到 CPU 模式，速度会慢一些")
        cls._size = size
        if note:
            note(f"语音模型 {size} 就绪（{cls._device}）· 用时 {time.time() - t0:.1f}s")
        return cls._model

    @classmethod
    def transcribe(cls, path: str, language: str = "auto", size: str = "small",
                   progress: Optional[Callable[[str], None]] = None,
                   should_stop: Optional[Callable[[], bool]] = None,
                   start: float = 0.0, end: Optional[float] = None,
                   hotwords: str = "") -> dict:
        model = cls.load(size, note=progress)
        kwargs = dict(beam_size=5, vad_filter=True, word_timestamps=False,
                      condition_on_previous_text=False,
                      temperature=[0.0, 0.2, 0.4, 0.6],
                      compression_ratio_threshold=2.4,
                      log_prob_threshold=-1.0,
                      no_speech_threshold=0.6,
                      no_repeat_ngram_size=3,
                      vad_parameters=dict(min_silence_duration_ms=500, speech_pad_ms=300))
        if language and language != "auto":
            kwargs["language"] = language
        # 不再放“请转写”这类指令句，避免模型在静音/片头把提示词原样回显
        words = "、".join([w.strip() for w in (hotwords or "").replace("，", ",").split(",") if w.strip()])
        if words and language in ("zh", "en"):
            prefix = "术语：" if language == "zh" else "Glossary: "
            kwargs["initial_prompt"] = prefix + words + "。"
        if words:
            kwargs["hotwords"] = words

        t0 = time.time()
        start = max(0.0, float(start or 0))
        clip_len = None
        if end is not None and float(end) > start + 0.3:
            kwargs["clip_timestamps"] = f"{start:.2f},{float(end):.2f}"
            clip_len = float(end) - start
        try:
            segments, info = model.transcribe(str(path), **kwargs)
        except TypeError:
            kwargs.pop("hotwords", None)
            segments, info = model.transcribe(str(path), **kwargs)
        duration = float(getattr(info, "duration", 0) or 0)
        rows = []
        for s in segments:
            if should_stop and should_stop():
                raise RuntimeError("已取消")
            text = s.text.strip()
            if text:
                rows.append({"start": float(s.start), "end": float(s.end), "text": text,
                             "conf": float(getattr(s, "avg_logprob", 0) or 0)})
            if progress and (clip_len or duration) > 0:
                total = clip_len or duration
                done = max(0.0, float(s.end) - (start if clip_len else 0.0))
                progress(f"转写中 {min(99, int(done / total * 100))}%"
                         f" · 已出 {len(rows)} 句")
        text_all = _t2s("\n".join(r["text"] for r in rows)) if info.language in ("zh", "yue") else \
            "\n".join(r["text"] for r in rows)
        # 需要简体时逐句也转一遍
        use_s2t = info.language in ("zh", "yue")
        if use_s2t:
            for r in rows:
                r["text"] = _t2s(r["text"])
        return {
            "segments": rows,
            "language": getattr(info, "language", language),
            "lang_prob": float(getattr(info, "language_probability", 0) or 0),
            "duration": duration,
            "clip_start": start,
            "clip_end": float(end) if clip_len else None,
            "seconds": time.time() - t0,
            "text": text_all,
            "path": str(path),
            "engine": "whisper",
        }


def waveform(path: str, buckets: int = 900, max_seconds: float = 600.0):
    """解码成 16 kHz 单声道后压成峰值数组，供界面画波形（音视频都走 PyAV）。"""
    try:
        from faster_whisper.audio import decode_audio

        audio = decode_audio(str(path), sampling_rate=16000)
    except Exception:
        return None
    if audio is None or len(audio) == 0:
        return None
    if max_seconds and len(audio) > int(max_seconds * 16000):
        audio = audio[: int(max_seconds * 16000)]
    import numpy as np

    n = min(buckets, max(24, len(audio)))
    step = max(1, len(audio) // n)
    usable = step * n
    chunks = np.abs(audio[:usable]).reshape(n, step).max(axis=1)
    peak = float(chunks.max()) or 1.0
    return (chunks / peak).astype("float32")


def poster_frame(path: str, sec: float = 0.8):
    """抽视频封面帧，返回 (rgb 字节, 宽, 高)；失败返回 None。界面线程再转 QImage。"""
    try:
        import av

        with av.open(str(path)) as c:
            vs = c.streams.video[0]
            vs.thread_type = "AUTO"
            try:
                tb = float(vs.time_base or 0) or 1.0 / 1000.0
                c.seek(int(max(0.0, sec) / tb), stream=vs, any_frame=False, backward=True)
            except Exception:
                pass
            for frame in c.decode(vs):
                img = frame.to_ndarray(format="rgb24")
                h, w = img.shape[:2]
                return img.tobytes(), w, h
    except Exception:
        return None
    return None


def _t2s(text: str) -> str:
    try:
        from opencc import OpenCC

        return OpenCC("t2s").convert(text)
    except Exception:
        return text


def _ts(sec: float, sep: str = ",") -> str:
    sec = max(0.0, float(sec))
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    ms = int(round((sec - int(sec)) * 1000))
    if ms == 1000:
        ms, s = 0, s + 1
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def to_txt(result: dict) -> str:
    lines = [r["text"] for r in result.get("segments", [])]
    return "\n".join(lines).strip() + "\n"


def _multi(result: dict) -> bool:
    """是否多人结果：引擎给了标记就按标记，历史记录按段落里的 speaker 现算。"""
    flag = result.get("multi_speaker")
    if flag is not None:
        return bool(flag)
    spk = {r.get("speaker") for r in result.get("segments", []) if r.get("speaker")}
    return len(spk) > 1


def display_name(spk: str, alias: dict | None = None) -> str:
    """人物展示名：别名表里有就用别名，否则回退原始标签（界面显示「人物N」）。"""
    if not spk:
        return ""
    alias = alias or {}
    if alias.get(spk):
        return str(alias[spk])
    return str(spk).replace("说话人", "人物")


def _spoken(result: dict, r: dict, with_speaker: bool = True,
             alias: dict | None = None) -> str:
    text = str(r.get("text", ""))
    spk = r.get("speaker")
    if with_speaker and spk and _multi(result):
        return f"{display_name(spk, alias)}：{text}"
    return text


def to_srt(result: dict, with_speaker: bool = True,
           alias: dict | None = None) -> str:
    out = []
    for i, r in enumerate(result.get("segments", []), 1):
        out.append(str(i))
        out.append(f"{_ts(r['start'])} --> {_ts(r['end'])}")
        out.append(_spoken(result, r, with_speaker, alias))
        out.append("")
    return "\n".join(out).strip() + "\n"


def save_txt(result: dict, path: str) -> str:
    Path(path).write_text(to_txt(result), encoding="utf-8")
    return path


def save_srt(result: dict, path: str, with_speaker: bool = True,
             alias: dict | None = None) -> str:
    Path(path).write_text(to_srt(result, with_speaker, alias), encoding="utf-8")
    return path


def _ass_ts(sec: float) -> str:
    sec = max(0.0, float(sec))
    cs = int(round(sec * 100))
    h, rem = divmod(cs, 360000)
    m, rem = divmod(rem, 6000)
    s, cs = divmod(rem, 100)
    return f"{h:d}:{m:02d}:{s:02d}.{cs:02d}"


def to_ass(result: dict, with_speaker: bool = True,
           alias: dict | None = None) -> str:
    """带样式的 ASS：白字、黑边、底部居中，兼容剪映 / PR / 达芬奇。"""
    head = """[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
WrapStyle: 0
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Microsoft YaHei,56,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,0,0,0,0,100,100,0,0,1,2.5,0,2,40,40,64,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = []
    for r in result.get("segments", []):
        text = str(_spoken(result, r, with_speaker, alias)).replace("{", "").replace("}", "")
        text = text.replace("\r", "").replace("\n", "\\N")
        lines.append(
            f"Dialogue: 0,{_ass_ts(r.get('start', 0))},{_ass_ts(r.get('end', 0))},"
            f"Default,,0,0,0,,{text}")
    return head + "\n".join(lines).strip() + "\n"


def to_vtt(result: dict, with_speaker: bool = True,
           alias: dict | None = None) -> str:
    out = ["WEBVTT", ""]
    for r in result.get("segments", []):
        start = _ts(r.get("start", 0), ".")
        end = _ts(r.get("end", 0), ".")
        out.append(f"{start} --> {end}")
        out.append(_spoken(result, r, with_speaker, alias))
        out.append("")
    return "\n".join(out).strip() + "\n"


def to_json(result: dict) -> str:
    import json
    data = {
        "engine": result.get("engine", "whisper"),
        "language": result.get("language", ""),
        "duration": float(result.get("duration", 0) or 0),
        "segments": [
            {
                "start": round(float(r.get("start", 0) or 0), 3),
                "end": round(float(r.get("end", 0) or 0), 3),
                "text": str(r.get("text", "")),
                "conf": round(float(r.get("conf", 0) or 0), 4),
                **({"speaker": str(r["speaker"])} if r.get("speaker") else {}),
            }
            for r in result.get("segments", [])
        ],
        "text": result.get("text", ""),
    }
    return json.dumps(data, ensure_ascii=False, indent=2) + "\n"


def save_ass(result: dict, path: str, with_speaker: bool = True,
             alias: dict | None = None) -> str:
    Path(path).write_text(to_ass(result, with_speaker, alias), encoding="utf-8")
    return path


def save_vtt(result: dict, path: str, with_speaker: bool = True,
             alias: dict | None = None) -> str:
    Path(path).write_text(to_vtt(result, with_speaker, alias), encoding="utf-8")
    return path


def save_json(result: dict, path: str) -> str:
    Path(path).write_text(to_json(result), encoding="utf-8")
    return path


# ----------------------------------------------------------------------------
# SenseVoice 中文增强（sherpa-onnx，CPU）
# ----------------------------------------------------------------------------
import re

_SV_TAG = re.compile(r"<\|[^|]*\|>")


def whisper_installed(size: str) -> bool:
    return whisper_model_path(size) is not None


def sense_installed() -> bool:
    return sense_paths() is not None


def _decode_16k(path: str):
    from faster_whisper.audio import decode_audio
    audio = decode_audio(str(path), sampling_rate=16000)
    if audio is None or len(audio) == 0:
        raise RuntimeError("这个文件里没有可识别的音轨")
    return audio


def _chunks(audio, min_sec: float = 4.0, max_sec: float = 10.0, sil_sec: float = 0.25):
    """按能量静音切块：每块 4~10 秒，尽量落在停顿处，块级时间戳即字幕时间轴。"""
    import numpy as np
    sr = 16000
    fr = int(sr * 0.02)
    n = max(1, len(audio) // fr)
    e = np.abs(audio[: n * fr]).reshape(n, fr).mean(axis=1)
    thr = max(1e-4, 0.10 * float(np.percentile(e, 95)))
    silent = e < thr
    cuts, run = [], 0
    for i, s in enumerate(silent):
        if s:
            run += 1
        else:
            if run >= int(sil_sec / 0.02):
                cuts.append((i - run / 2) * 0.02)
            run = 0
    if run >= int(sil_sec / 0.02):
        cuts.append((n - run / 2) * 0.02)
    total = len(audio) / sr
    out, start = [], 0.0
    while total - start > max_sec:
        cand = [c for c in cuts if start + min_sec <= c <= start + max_sec]
        end = max(cand) if cand else start + max_sec
        out.append((start, end))
        start = end
    out.append((start, total))
    return out


class SenseEngine:
    """SenseVoice-Small：中文/英文/日文/韩文/粤语，标点与 ITN 更好，适合中文口播。"""

    _rec = None

    @classmethod
    def load(cls, note=None, threads: int = 4):
        if cls._rec is not None:
            return cls._rec
        paths = sense_paths()
        if paths is None:
            raise RuntimeError(
                "SenseVoice 模型还没有下载。\n\n请点右上角「模型」按钮在线下载，"
                f"或手动把 model.onnx / tokens.txt 放到：\n{SENSE_DIR}")
        import sherpa_onnx
        t0 = time.time()
        cls._rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(paths[0]),
            tokens=str(paths[1]),
            num_threads=max(1, int(threads)),
            use_itn=True,
            debug=False,
            provider="cpu",
        )
        if note:
            note(f"SenseVoice 就绪（CPU）· 用时 {time.time() - t0:.1f}s")
        return cls._rec

    @classmethod
    def unload(cls):
        cls._rec = None

    @classmethod
    def transcribe(cls, path: str, progress=None, should_stop=None,
                   start: float = 0.0, end: Optional[float] = None,
                   hotwords: str = "") -> dict:
        rec = cls.load(note=progress)
        audio = _decode_16k(path)
        i0 = int(max(0.0, start) * 16000)
        i1 = int(end * 16000) if (end and end > start + 0.3) else len(audio)
        clip = audio[i0:i1]
        total = len(clip) / 16000
        t0 = time.time()
        rows = []
        parts = _chunks(clip)
        for idx, (a, b) in enumerate(parts):
            if should_stop and should_stop():
                raise RuntimeError("已取消")
            seg = clip[int(a * 16000): int(b * 16000)]
            if len(seg) < 1600:
                continue
            stream = rec.create_stream()
            stream.accept_waveform(16000, seg)
            rec.decode_stream(stream)
            text = _SV_TAG.sub("", stream.result.text or "").strip()
            pieces = _split_text(text)
            if pieces:
                total_chars = sum(len(p) for p in pieces) or 1
                t = a
                for p in pieces:
                    span = (b - a) * len(p) / total_chars
                    rows.append({"start": start + t, "end": start + t + span,
                                 "text": p, "conf": 0.0})
                    t += span
            if progress:
                progress(f"转写中 {min(99, int((idx + 1) / len(parts) * 100))}%"
                         f" · 已出 {len(rows)} 句")
        text_all = "\n".join(r["text"] for r in rows)
        return {
            "segments": rows,
            "language": "auto",
            "lang_prob": 0.0,
            "duration": total,
            "clip_start": start,
            "clip_end": float(end) if (end and end > start + 0.3) else None,
            "seconds": time.time() - t0,
            "text": text_all,
            "path": str(path),
            "engine": "sense",
        }

_SENT_END = "。！？!?；;\n"


def _split_text(text: str, max_len: int = 22):
    """把一段识别文字切成适合做字幕的短句：先按句末标点，过长再按逗号切。"""
    text = (text or "").strip()
    if not text:
        return []
    parts, buf = [], ""
    for idx, ch in enumerate(text):
        buf += ch
        # 英文句点只在后面是空格/结尾时算句末，避免把 3.14 拆开
        sent_end = ch in _SENT_END or (
            ch == "." and (idx + 1 == len(text) or text[idx + 1].isspace()))
        if sent_end:
            if buf.strip():
                parts.append(buf.strip())
            buf = ""
    if buf.strip():
        parts.append(buf.strip())
    out = []
    for p in parts:
        if len(p) <= max_len:
            out.append(p)
            continue
        cur = ""
        for seg in re.split(r"([，,、])", p):
            cur += seg
            if seg in ("，", ",", "、") and len(cur) >= max_len * 0.6:
                out.append(cur.strip())
                cur = ""
        if cur.strip():
            out.append(cur.strip())
    return out


def refine_segments(result: dict, max_len: int = 22) -> dict:
    """显示前统一再切一遍：一句话一行，长句再按逗号断开，时间按字数分配。"""
    rows = result.get("segments") or []
    out = []
    for r in rows:
        text = str(r.get("text", "")).strip()
        if not text:
            continue
        parts = _split_text(text, max_len)
        if len(parts) <= 1:
            out.append(r)
            continue
        start = float(r.get("start", 0) or 0)
        end = float(r.get("end", start) or start)
        span = max(0.0, end - start)
        total = sum(len(p) for p in parts) or 1
        t = start
        for i, part in enumerate(parts):
            if i == len(parts) - 1:
                e = end
            else:
                e = t + span * len(part) / total
            out.append({**r, "start": round(t, 3), "end": round(e, 3), "text": part})
            t = e
    result["segments"] = out
    result["text"] = "\n".join(str(r.get("text", "")) for r in out)
    return result


_PUNCT = None
_PUNCT_TRIED = False


def _punct_model():
    global _PUNCT, _PUNCT_TRIED
    if _PUNCT is not None:
        return _PUNCT
    if _PUNCT_TRIED:
        return None
    _PUNCT_TRIED = True
    path = PUNCT_DIR / "model.int8.onnx"
    if not path.is_file():
        path = PUNCT_DIR / "model.onnx"
    if not path.is_file():
        log("标点模型未安装，跳过自动补标点")
        return None
    try:
        import sherpa_onnx

        cfg = sherpa_onnx.OfflinePunctuationConfig(
            model=sherpa_onnx.OfflinePunctuationModelConfig(
                ct_transformer=str(path), num_threads=2, provider="cpu"))
        _PUNCT = sherpa_onnx.OfflinePunctuation(cfg)
        log(f"标点模型加载完成：{path.name}")
    except Exception:
        log("标点模型加载失败：\n" + traceback.format_exc())
        _PUNCT = None
    return _PUNCT


def _needs_punct(text: str) -> bool:
    t = (text or "").rstrip().rstrip("\"'”’）)]}")
    if not t:
        return False
    # 只在含中文的文本上补标点：中英标点模型给纯英文会输出中文全角标点
    if not any("\u4e00" <= ch <= "\u9fff" for ch in t):
        return False
    # 已有句末或停顿标点就不再动，避免把“半句，”补成“半句，。”
    return not t.endswith(("。", "！", "？", "!", "?", "；", ";", ".", ",", "，", "、", ":", "："))


def add_punctuation(text: str) -> str:
    """给 Whisper 这种可能没有句末标点的文本补标点；模型缺失时原样返回。"""
    text = (text or "").strip()
    if not text or not _needs_punct(text):
        return text
    model = _punct_model()
    if model is None:
        return text
    # 引号/右括号先摘下来，补完句号再放回去，避免出现 “”。 这种怪顺序
    tail = ""
    core = text
    while core and core[-1] in "\"'”’）)]}":
        tail = core[-1] + tail
        core = core[:-1].rstrip()
    if not core:
        return text
    try:
        fixed = model.add_punctuation(core).strip()
        return (fixed or core) + tail
    except Exception:
        log("自动补标点失败：\n" + traceback.format_exc())
        return text


def punctuate_result(result: dict) -> dict:
    """只处理 Whisper 的原始分段；SenseVoice 已经带标点且已切句，避免把半句补成句号。"""
    if result.get("engine") in ("sense", "vibevoice"):
        return result
    for r in result.get("segments") or []:
        text = str(r.get("text", "")).strip()
        if _needs_punct(text):
            r["text"] = add_punctuation(text)
    result["text"] = "\n".join(str(r.get("text", "")) for r in result.get("segments") or [])
    return result


# ------------------------------------------------------------ VibeVoice-ASR
VIBE_DEPS = ("torch", "transformers", "bitsandbytes")
VIBE_PRECISIONS = ("4bit", "8bit", "bf16")
VIBE_DEFAULT_PRECISION = "4bit"
VIBE_TIP = (
    "VibeVoice-ASR 是微软开源的大模型，需要 NVIDIA 显卡 + GPU 组件。\n\n"
    "请先到「设置 → 语音模型运行组件」装好 PyTorch 和 VibeVoice 组件，"
    "回到「模型库」下载模型（15.5 GB）。\n\n"
    "没有 NVIDIA 显卡时，用 SenseVoice 或 Whisper 即可，功能不受影响。"
)


def vibe_installed() -> bool:
    return vibe_paths() is not None


def vibe_missing_deps() -> list:
    """返回缺失的 Python 组件名；空列表代表可以跑。"""
    import importlib.util

    miss = []
    for mod in VIBE_DEPS:
        try:
            if importlib.util.find_spec(mod) is None:
                miss.append(mod)
        except Exception:
            miss.append(mod)
    return miss


def _is_oom(err: BaseException) -> bool:
    """判断是不是显存不足（CUDA OOM）。"""
    try:
        import torch

        if isinstance(err, torch.cuda.OutOfMemoryError):
            return True
    except Exception:
        pass
    text = str(err or "").lower()
    return "out of memory" in text or "cuda oom" in text


def _vibe_prompt(hotwords: str) -> Optional[str]:
    words = [w.strip() for w in re.split(r"[,，、;；]", hotwords or "") if w.strip()]
    if not words:
        return None
    return "这是一段中文录音，可能出现的词：" + "、".join(words[:20]) + "。"


def _vibe_windows(audio, max_sec: float = 1800.0):
    """长音频切段：单段不超过 max_sec，切点尽量落在能量最低处（安静的地方）。"""
    sr = 16000
    total = len(audio) / sr
    if total <= max_sec:
        return [(0.0, total)]
    import numpy as np

    fr = int(sr * 0.02)
    n = max(1, len(audio) // fr)
    energy = np.abs(np.asarray(audio[: n * fr])).reshape(n, fr).mean(axis=1)
    out, start = [], 0.0
    while total - start > max_sec:
        lo = int((start + max_sec * 0.75) / 0.02)
        hi = int(min(total, start + max_sec) / 0.02)
        if hi <= lo:
            cut = start + max_sec
        else:
            idx = lo + int(np.argmin(energy[lo:hi]))
            cut = idx * 0.02
        out.append((start, cut))
        start = cut
    out.append((start, total))
    return out


class VibeEngine:
    """微软 VibeVoice-ASR：8B 级大模型，中文准确率高，自带说话人分离与段时间戳。

    精度由「设置 → 语音模型运行组件」里的 VibeVoice 精度决定（默认 4bit）：
    4bit 约 4.9 GB 显存，8bit 约 8.6 GB，bf16 约 16 GB。显存不够时自动退回 4bit 重跑一次。
    """

    _model = None
    _proc = None
    _dir = ""
    _fallback = ""      # 本次运行因显存不足临时降到的精度

    @classmethod
    def precision(cls) -> str:
        try:
            from .common import Config

            val = str(Config().get("vibe_precision", VIBE_DEFAULT_PRECISION)
                      or VIBE_DEFAULT_PRECISION)
        except Exception:
            val = VIBE_DEFAULT_PRECISION
        return val if val in VIBE_PRECISIONS else VIBE_DEFAULT_PRECISION

    @classmethod
    def reset(cls):
        """精度改了：丢掉已加载的模型，下次按新精度重载。"""
        cls._fallback = ""
        cls.unload()

    @classmethod
    def loaded(cls) -> bool:
        """模型此刻是否真的在内存/显存里。"""
        return cls._model is not None or cls._proc is not None

    @classmethod
    def unload(cls):
        had = cls.loaded()
        cls._model = None
        cls._proc = None
        cls._dir = ""
        if not had:
            # 本来就没加载：没有显存要回收。这里千万别碰 torch——
            # 首次 import torch 要读 6.9 GB 的 runtime\gpu，能把界面卡十几秒，
            # 而 cuda.empty_cache() 还会顺带初始化 CUDA 上下文。
            return
        gc.collect()
        # 只有确实用过 CUDA 才可能已有 torch；用 sys.modules 判断，避免隐式导入
        torch = sys.modules.get("torch")
        if torch is None:
            return
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass

    @classmethod
    def load(cls, note: Optional[Callable[[str], None]] = None):
        if cls._model is not None:
            return cls._model, cls._proc
        miss = vibe_missing_deps()
        if miss:
            raise RuntimeError("缺少运行组件：" + "、".join(miss) + "。\n\n" + VIBE_TIP)
        folder = vibe_paths(force=True)
        if folder is None:
            raise RuntimeError(
                "VibeVoice 模型还没有下载。\n\n请点右上角「模型库」，在 VibeVoice 卡片上点「下载」，"
                f"或手动把权重放到：\n{VIBE_DIR}")
        try:
            import torch
            from transformers import (AutoProcessor, BitsAndBytesConfig,
                                      VibeVoiceAsrForConditionalGeneration)
        except Exception:
            log("VibeVoice 组件导入失败：\n" + traceback.format_exc())
            raise RuntimeError("VibeVoice 组件导入失败，请重新安装运行组件。\n\n" + VIBE_TIP)
        if not torch.cuda.is_available():
            raise RuntimeError(
                "VibeVoice 只能在 NVIDIA 显卡上跑，当前 CUDA 不可用。\n\n" + VIBE_TIP)
        prec = cls._fallback or cls.precision()
        if note:
            tip = "，显存不足自动改 4bit 重跑中" if cls._fallback else ""
            note(f"正在加载 VibeVoice（8B · {prec}{tip}），首次约 3–4 分钟…")
        t0 = time.time()
        skip = ["audio_tokenizer", "acoustic_tokenizer", "semantic_tokenizer"]
        kw = dict(device_map="cuda:0", torch_dtype=torch.bfloat16,
                  low_cpu_mem_usage=True)
        if prec == "4bit":
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
                llm_int8_skip_modules=skip,
            )
        elif prec == "8bit":
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_8bit=True,
                llm_int8_skip_modules=skip,
            )
        cls._proc = AutoProcessor.from_pretrained(str(folder))
        cls._model = VibeVoiceAsrForConditionalGeneration.from_pretrained(
            str(folder), **kw)
        cls._model.eval()
        cls._dir = str(folder)
        log(f"VibeVoice 加载完成 {time.time() - t0:.1f}s  显存 "
            f"{torch.cuda.memory_allocated() / 1024 ** 3:.2f} GB")
        return cls._model, cls._proc

    @staticmethod
    def _write_wav(clip, path: Path):
        import wave

        import numpy as np

        data = np.clip(np.asarray(clip, dtype="float32"), -1.0, 1.0)
        pcm = (data * 32767.0).astype("<i2")
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(pcm.tobytes())

    @classmethod
    def _run_window(cls, clip, prompt, progress, should_stop) -> list:
        import torch

        import tempfile

        tmp = Path(tempfile.gettempdir()) / f"vibe_{time.time_ns()}.wav"
        cls._write_wav(clip, tmp)
        dur = len(clip) / 16000
        done = {"v": False}
        try:
            inputs = cls._proc.apply_transcription_request(audio=str(tmp), prompt=prompt)
            inputs = inputs.to(cls._model.device, cls._model.dtype)
            max_new = int(min(16000, max(4096, dur * 20)))
            kw = dict(max_new_tokens=max_new, do_sample=False, num_beams=1)

            import threading

            t0 = time.time()

            def beat():
                while not done["v"]:
                    if should_stop and should_stop():
                        done["v"] = True
                        break
                    if progress:
                        progress(f"识别中 · 已用 {time.time() - t0:.0f}s")
                    time.sleep(3.0)

            th = threading.Thread(target=beat, daemon=True)
            th.start()
            try:
                with torch.inference_mode():
                    out = cls._model.generate(**inputs, **kw)
            finally:
                done["v"] = True
            gen = out[:, inputs["input_ids"].shape[1]:]
            try:
                parsed = cls._proc.decode(gen, return_format="parsed")[0]
            except Exception:
                log("VibeVoice 结果解析失败：\n" + traceback.format_exc())
                parsed = []
            return list(parsed or [])
        finally:
            try:
                tmp.unlink()
            except OSError:
                pass

    @classmethod
    def transcribe(cls, path: str, progress: Optional[Callable[[str], None]] = None,
                   should_stop: Optional[Callable[[], bool]] = None,
                   start: float = 0.0, end: Optional[float] = None,
                   hotwords: str = "") -> dict:
        """显存不够时（选了 8bit / bf16）自动退回 4bit 重跑一次。"""
        args = (path, progress, should_stop, start, end, hotwords)
        try:
            return cls._transcribe(*args)
        except Exception as e:
            if not _is_oom(e) or (cls._fallback or cls.precision()) == "4bit":
                raise
            log("VibeVoice 显存不足，自动改 4bit 重跑：\n" + traceback.format_exc())
            cls.unload()
            cls._fallback = "4bit"
            if progress:
                progress("显存不足，已自动改用 4bit 重跑…")
            return cls._transcribe(*args)

    @classmethod
    def _transcribe(cls, path: str, progress: Optional[Callable[[str], None]] = None,
                    should_stop: Optional[Callable[[], bool]] = None,
                    start: float = 0.0, end: Optional[float] = None,
                    hotwords: str = "") -> dict:
        model, _proc = cls.load(note=progress)
        audio = _decode_16k(path)
        start = max(0.0, float(start or 0))
        i0 = int(start * 16000)
        i1 = int(float(end) * 16000) if (end and float(end) > start + 0.3) else len(audio)
        clip = audio[i0:i1]
        if len(clip) < 1600:
            raise RuntimeError("选中的片段太短，请多选几秒再转写")
        total = len(clip) / 16000
        prompt = _vibe_prompt(hotwords)
        t0 = time.time()
        windows = _vibe_windows(clip)
        rows, mapping = [], {}
        for wi, (a, b) in enumerate(windows):
            if should_stop and should_stop():
                raise RuntimeError("已取消")
            if progress:
                tip = f"第 {wi + 1}/{len(windows)} 段" if len(windows) > 1 else ""
                progress(f"识别中{(' ' + tip) if tip else ''} · 已出 {len(rows)} 句")
            seg = clip[int(a * 16000): int(b * 16000)]
            if len(seg) < 1600:
                continue
            for item in cls._run_window(seg, prompt, progress, should_stop):
                text = str(item.get("Content", "") or "").strip()
                if not text:
                    continue
                s = max(0.0, float(item.get("Start", 0) or 0))
                e = max(s, float(item.get("End", s) or s))
                loc = int(item.get("Speaker", 0) or 0)
                if len(windows) > 1:
                    key = (wi, loc)
                    if key not in mapping:
                        mapping[key] = len(set(mapping.values())) + 1
                    sid = mapping[key]
                else:
                    sid = loc + 1
                rows.append({"start": round(start + a + s, 3),
                             "end": round(start + a + e, 3),
                             "text": text, "conf": 0.0,
                             "speaker": f"说话人{sid}"})
        rows.sort(key=lambda r: r["start"])
        speakers = {r["speaker"] for r in rows}
        return {
            "segments": rows,
            "language": "auto",
            "lang_prob": 0.0,
            "duration": total,
            "clip_start": start,
            "clip_end": float(end) if (end and float(end) > start + 0.3) else None,
            "seconds": time.time() - t0,
            "text": "\n".join(r["text"] for r in rows),
            "path": str(path),
            "engine": "vibevoice",
            "multi_speaker": len(speakers) > 1,
            "speaker_count": len(speakers),
        }
