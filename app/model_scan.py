# -*- coding: utf-8 -*-
"""模型智能定位：不依赖目录名，按文件内容与大小识别 Whisper / SenseVoice。"""
from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .common import MODELS_DIR, SENSE_DIR, VIBE_DIR, WHISPER_DIR, log

RUNTIME_DIR = MODELS_DIR / ".runtime"
_MIN_WHISPER = 40 * 1024 * 1024
_MAX_WHISPER = 6 * 1024 * 1024 * 1024
# 按 model.bin 实际体积分档，改名后也能认出来
_TIER_MAX_MB = (("tiny", 110), ("base", 300), ("small", 900),
                ("medium", 2200), ("large-v3", 10 ** 6))

_CACHE = None
_CACHE_T = 0.0


def invalidate():
    """目录被改名/删除后，界面点刷新时强制重新扫描。"""
    global _CACHE, _CACHE_T
    _CACHE = None
    _CACHE_T = 0.0


@dataclass
class WhisperFind:
    size: str
    folder: Path
    model_file: Path
    config: Path
    tokenizer: Optional[Path]
    vocab: Optional[Path]
    preproc: Optional[Path]
    direct: bool


@dataclass
class SenseFind:
    folder: Path
    model_file: Path
    tokens: Path
    direct: bool


def _iter_dirs(root: Path, depth: int = 0):
    """遍历 models 下的目录，跳过缓存和运行时别名。"""
    if depth > 4 or not root.is_dir():
        return
    yield root
    try:
        children = list(root.iterdir())
    except OSError:
        return
    for child in children:
        if not child.is_dir():
            continue
        if child.name.lower() in (".cache", ".runtime", "__pycache__"):
            continue
        yield from _iter_dirs(child, depth + 1)


def _files(folder: Path) -> list[Path]:
    try:
        return [p for p in folder.iterdir() if p.is_file()]
    except OSError:
        return []


def _json(p: Path):
    try:
        if p.stat().st_size > 4 * 1024 * 1024:
            return None
        return json.loads(p.read_text("utf-8"))
    except Exception:
        return None


def _tier_by_size(num: int) -> str:
    mb = num / 1024 / 1024
    for name, limit in _TIER_MAX_MB:
        if mb < limit:
            return name
    return "large-v3"


def _whisper_candidate(folder: Path) -> Optional[dict]:
    files = _files(folder)
    if not files:
        return None
    big = None
    for f in files:
        try:
            size = f.stat().st_size
        except OSError:
            continue
        if _MIN_WHISPER < size < _MAX_WHISPER and (big is None or size > big[0]):
            big = (size, f)
    if big is None:
        return None
    config = tokenizer = vocab = preproc = None
    for f in files:
        low = f.name.lower()
        if f.suffix.lower() == ".json":
            data = _json(f)
            if isinstance(data, dict):
                if "alignment_heads" in data and "lang_ids" in data:
                    config = config or f
                elif "model" in data and ("added_tokens" in data or "pre_tokenizer" in data):
                    tokenizer = tokenizer or f
                elif data.get("feature_extractor_type") == "WhisperFeatureExtractor":
                    preproc = preproc or f
            if "tokenizer" in low:
                tokenizer = tokenizer or f
            if "vocab" in low:
                vocab = vocab or f
        elif f.suffix.lower() == ".txt" and "vocab" in low:
            vocab = vocab or f
    if config is None:
        return None
    # tokenizer 缺了无法离线加载；可用同目录的 tokenizer.json 兜底
    if tokenizer is None:
        for f in files:
            if f.name.lower() == "tokenizer.json":
                tokenizer = f
                break
    if tokenizer is None:
        return None
    if vocab is None:
        return None
    return {"size": _tier_by_size(big[0]), "folder": folder, "model_file": big[1],
            "config": config, "tokenizer": tokenizer, "vocab": vocab, "preproc": preproc}


def _is_canonical_whisper(size: str, folder: Path) -> bool:
    return ((folder / "model.bin").exists() and (folder / "config.json").exists()
            and _vocab_name(folder) is not None)


def _vocab_name(folder: Path) -> Optional[str]:
    for name in ("vocabulary.txt", "vocabulary.json"):
        if (folder / name).exists():
            return name
    return None


def _sense_candidate(folder: Path) -> Optional[SenseFind]:
    files = _files(folder)
    onnx = None
    tokens = None
    for f in files:
        try:
            size = f.stat().st_size
        except OSError:
            continue
        if size > 500 * 1024 * 1024 and (onnx is None or size > onnx[0]):
            onnx = (size, f)
        if _tokens_ok(f):
            tokens = f
    if onnx and tokens:
        return SenseFind(folder, onnx[1], tokens, False)
    return None


def _scan_all():
    """一次遍历同时收集 Whisper 和 SenseVoice，结果缓存 1 秒。"""
    global _CACHE, _CACHE_T
    import time
    now = time.monotonic()
    if _CACHE is not None and now - _CACHE_T < 1.0:
        return _CACHE
    whisper: dict[str, list] = {}
    sense: list[SenseFind] = []
    for folder in _iter_dirs(MODELS_DIR):
        cand = _whisper_candidate(folder)
        if cand:
            whisper.setdefault(cand["size"], []).append(cand)
            continue
        sf = _sense_candidate(folder)
        if sf:
            sense.append(sf)
    _CACHE = (whisper, sense)
    _CACHE_T = now
    return _CACHE


def find_whisper(size: str, force: bool = False) -> Optional[WhisperFind]:
    """优先标准路径；找不到再递归扫描。返回可直接 load 的目录（必要时建别名）。"""
    if force:
        invalidate()
    canon = WHISPER_DIR / size
    if _is_canonical_whisper(size, canon):
        vname = _vocab_name(canon)
        return WhisperFind(size, canon, canon / "model.bin", canon / "config.json",
                           canon / "tokenizer.json", (canon / vname) if vname else None,
                           None, True)
    whisper, _sense = _scan_all()
    found = list(whisper.get(size, []))
    if not found:
        return None
    # 标准目录优先，其次路径短（更接近 models 根）
    found.sort(key=lambda c: (0 if c["folder"] == canon else 1,
                              len(str(c["folder"]))))
    cand = found[0]
    direct = all((cand["folder"] / n).exists() for n in ("model.bin", "config.json"))
    direct = direct and _vocab_name(cand["folder"]) is not None
    wf = WhisperFind(size, cand["folder"], cand["model_file"], cand["config"],
                     cand["tokenizer"], cand["vocab"], cand["preproc"], direct)
    if direct:
        return wf
    alias = _make_whisper_alias(wf)
    if alias is None:
        return None
    wf.folder = alias
    wf.direct = False
    return wf


def _link(src: Path, dst: Path):
    if dst.exists():
        try:
            dst.unlink()
        except OSError:
            return False
    try:
        os.link(src, dst)
        return True
    except OSError:
        pass
    try:
        os.symlink(src, dst)
        return True
    except OSError:
        pass
    try:
        shutil.copy2(src, dst)
        return True
    except OSError:
        return False


def _make_whisper_alias(wf: WhisperFind) -> Optional[Path]:
    """为改名的文件建标准名硬链接，不动原始目录。"""
    alias = RUNTIME_DIR / f"whisper-{wf.size}"
    try:
        alias.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None
    try:
        sizes_ok = (alias / "model.bin").exists() and \
            (alias / "model.bin").stat().st_size == wf.model_file.stat().st_size
        if sizes_ok and wf.vocab:
            vname = "vocabulary.json" if wf.vocab.suffix.lower() == ".json" else "vocabulary.txt"
            sizes_ok = (alias / vname).exists()
        if sizes_ok:
            return alias
    except OSError:
        pass
    for p in list(alias.glob("*")):
        try:
            p.unlink()
        except OSError:
            pass
    pairs = [("model.bin", wf.model_file), ("config.json", wf.config),
             ("tokenizer.json", wf.tokenizer)]
    if wf.vocab:
        pairs.append(("vocabulary.json" if wf.vocab.suffix.lower() == ".json"
                      else "vocabulary.txt", wf.vocab))
    if wf.preproc:
        pairs.append(("preprocessor_config.json", wf.preproc))
    ok = True
    for name, src in pairs:
        if src is None:
            continue
        if not _link(src, alias / name):
            ok = False
            break
    if not ok:
        log(f"模型别名创建失败：{wf.folder}")
        return None
    return alias


def _tokens_ok(p: Path) -> bool:
    try:
        if not (10 * 1024 < p.stat().st_size < 3 * 1024 * 1024):
            return False
        with p.open("r", encoding="utf-8", errors="ignore") as fh:
            head = "".join(fh.readline() for _ in range(3))
        return "<unk>" in head and ("▁" in head or "<s>" in head)
    except OSError:
        return False


def find_sense(force: bool = False) -> Optional[SenseFind]:
    """优先标准路径；否则找大 onnx + tokens 特征文件。"""
    if force:
        invalidate()
    canonical = (SENSE_DIR / "model.onnx").exists() and (SENSE_DIR / "tokens.txt").exists()
    if canonical:
        return SenseFind(SENSE_DIR, SENSE_DIR / "model.onnx", SENSE_DIR / "tokens.txt", True)
    _whisper, sense = _scan_all()
    if not sense:
        return None
    sense.sort(key=lambda c: (0 if c.folder == SENSE_DIR else 1,
                              len(str(c.folder))))
    return sense[0]


def sense_paths() -> Optional[tuple[Path, Path]]:
    f = find_sense()
    return (f.model_file, f.tokens) if f else None


def whisper_model_path(size: str) -> Optional[Path]:
    f = find_whisper(size)
    return f.folder if f else None


# --------------------------------------------------------------- VibeVoice
_VIBE_MIN_TOTAL = 5 * 1024 ** 3      # 权重合计至少 5 GB 才算完整


def _vibe_folder(folder: Path) -> bool:
    """config.json + 分片权重（index 或单个 safetensors）齐了才算可用。"""
    try:
        if not (folder / "config.json").is_file():
            return False
        if not (folder / "tokenizer.json").is_file():
            return False
        total = 0
        for f in folder.iterdir():
            if f.suffix.lower() == ".safetensors" and f.is_file():
                total += f.stat().st_size
        return total >= _VIBE_MIN_TOTAL
    except OSError:
        return False


def vibe_paths(force: bool = False) -> Optional[Path]:
    """VibeVoice-ASR 权重目录：优先 models\\vibevoice，其次 models 下任意同名特征目录。"""
    if force:
        invalidate()
    if _vibe_folder(VIBE_DIR):
        return VIBE_DIR
    best = None
    for folder in _iter_dirs(MODELS_DIR):
        if folder == VIBE_DIR:
            continue
        if _vibe_folder(folder):
            if best is None or len(str(folder)) < len(str(best)):
                best = folder
    return best
