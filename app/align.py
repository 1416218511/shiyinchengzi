# -*- coding: utf-8 -*-
"""拾音成字 · 对轴（文稿 → 时间轴）

两条路线，互不依赖：

1. ``estimate_cues``  只有文稿，按正常语速估时间轴（纯算法，不需要模型）
2. ``align_cues``     音频 + 校对稿，用语音识别只当「时间源」，文字一律取文稿

对轴的产物统一成 SRT 语料的 dict（``cues_to_result``），这样导出直接复用
``asr.to_srt / to_ass / to_vtt / to_txt / save_*``，不必另写一套。
"""
from __future__ import annotations

import re
import time
from difflib import SequenceMatcher
from pathlib import Path
from typing import Callable, Optional

# ---------------------------------------------------------------- 标点与断句
SENT_END = "。！？!?；;…"
CLAUSE_END = "，,、：:"
TAIL_CHARS = "”’\")）】》』〉]"

# 对齐时丢掉这些字符（识别结果和文稿的标点本来就不一致）
DROP = set(" \t\r\n，,、：:；;。！？!?…—－-～~·\"'“”‘’()（）《》〈〉【】[]{}|/\\")
CJK = re.compile(r"[\u3400-\u9fff\u3040-\u30ff\uac00-\ud7af]")


def normalize(text: str) -> str:
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n").replace("\u3000", " ")
    lines = []
    for ln in text.split("\n"):
        ln = re.sub(r"[ \t]+", " ", ln).strip()
        if ln:
            lines.append(ln)
    return "\n".join(lines)


PUNCT_ALL = "。！？!?；;，,、：:"
CONT_HEAD = "的了着过但而并且或如果因为所以就是还也都很更最没不把被给对从在"

# 每百字标点数低于这个值，就认为稿子「缺标点」，先补标点再断句。
# 正常中文稿大约 8~12（十个字一个逗号）；转写结果或手打的一整段通常只有 1~3，
# 只认标点的断句在这种稿子上必然退化成按字数机械切。
PUNCT_MIN_DENSITY = 5.0


def punct_density(text: str) -> float:
    """每百字有多少个标点。"""
    n = sum(1 for ch in text if ch in PUNCT_ALL)
    return n * 100.0 / max(len(text), 1)


def repunct(text: str, limit: int = 120) -> str:
    """给没标点的稿子补标点。

    断句的第一依据是标点。用户从别处粘进来的识别结果往往一个标点都没有，
    纯按字数切必然切出「求|学」「老爷|子」这种。这里直接复用软件自带的
    models/punctuation 模型（sherpa-onnx CT-Transformer）补一遍标点；
    模型没装或调用失败时原样返回，退回「停顿 + 虚词」规则断句。
    """
    if not text.strip() or punct_density(text) >= PUNCT_MIN_DENSITY:
        return text
    try:
        from .asr import add_punctuation
    except Exception:  # 以脚本方式直接跑 align.py 时没有包上下文
        try:
            from asr import add_punctuation  # type: ignore
        except Exception:
            return text

    out_lines = []
    for ln in text.split("\n"):
        ln = ln.strip()
        if not ln:
            continue
        chunks, buf = [], ""
        for ch in ln:
            buf += ch
            if len(buf) >= limit and ch in PUNCT_ALL:
                chunks.append(buf)
                buf = ""
        if buf:
            chunks.append(buf)
        # 整段没标点的长稿：按 limit 硬切，模型对超长输入不友好
        pieces = []
        for c in chunks:
            while len(c) > limit * 2:
                pieces.append(c[:limit])
                c = c[limit:]
            pieces.append(c)
        parts = []
        for c in pieces:
            got = add_punctuation(c)
            if parts and parts[-1].endswith("。") and got[:1] in CONT_HEAD:
                parts[-1] = parts[-1][:-1]  # 硬切接缝上别硬塞句号
            parts.append(got)
        merged = _collapse_punct("".join(parts)).strip()
        if merged:
            out_lines.append(merged)
    out = "\n".join(out_lines)
    return out if out.strip() else text


def _collapse_punct(s: str) -> str:
    """「。，」「，，」这类连在一块的标点收成一个（补标点模型常和原标点撞车）。"""
    order = "。！？!?；;，,、：:"
    out, i = [], 0
    while i < len(s):
        ch = s[i]
        if ch in order:
            best, j = ch, i
            while j < len(s) and s[j] in order:
                if order.index(s[j]) < order.index(best):
                    best = s[j]
                j += 1
            out.append(best)
            i = j
        else:
            out.append(ch)
            i += 1
    return "".join(out)


LEAD_DROP = "，,、：:；;。！？!?…— \t"


def tidy_line(s: str) -> str:
    """字幕行不以标点开头（切行接缝上容易漏出一个逗号）。"""
    t = (s or "").strip()
    core = t.lstrip(LEAD_DROP)
    return core or t


_JIEBA = None
_JIEBA_TRIED = False


def _jieba():
    """懒加载 jieba；装不上就返回 None，断句退回标点 + 虚词规则。"""
    global _JIEBA, _JIEBA_TRIED
    if _JIEBA is not None or _JIEBA_TRIED:
        return _JIEBA
    _JIEBA_TRIED = True
    try:
        import logging
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")      # py3.12 会对 jieba 的正则发 SyntaxWarning
            import jieba
        try:
            jieba.setLogLevel(logging.ERROR)     # 别往日志里刷「Building prefix dict」
        except Exception:
            pass
        # 词表缓存放到 models 目录，避免每次冷启动都重建（约 0.4s）
        try:
            from .common import MODELS_DIR

            if MODELS_DIR.is_dir():
                jieba.dt.tmp_dir = str(MODELS_DIR)
                jieba.dt.cache_file = "jieba.cache"
        except Exception:
            pass
        _JIEBA = jieba
    except Exception:
        _JIEBA = None
    return _JIEBA


def word_bounds(text: str) -> set:
    """jieba 断词，返回「词尾位置」集合（下标 = 该词最后一个字之后）。

    断句时这些位置才算合规落点，能彻底挡住「求|学」「老爷|子」这类词内切。
    jieba 不可用时返回空集合，调用方自动退回旧规则。
    """
    jb = _jieba()
    if jb is None or not text:
        return set()
    out, pos = set(), 0
    try:
        for w in jb.cut(text):
            if not w:
                continue
            pos += len(w)
            out.add(pos)
    except Exception:
        return set()
    return out


def char_weight(s: str) -> float:
    """折算成「等效汉字数」：汉字 1，字母/数字 0.55，标点少量。"""
    w = 0.0
    for ch in s:
        if "\u2e80" <= ch <= "\u9fff":
            w += 1.0
        elif ch.isdigit() or ch.isalpha():
            w += 0.55
        elif ch in "，,、：:；;":
            w += 0.6
        else:
            w += 0.15
    return max(w, 0.5)


def split_sentences(text: str) -> list:
    out, buf = [], ""
    for ch in text:
        buf += ch
        if ch in SENT_END:
            out.append(buf)
            buf = ""
        elif ch == "\n":
            if buf.strip():
                out.append(buf)
            buf = ""
    if buf.strip():
        out.append(buf)

    fixed = []
    for s in out:
        s = s.strip()
        if not s:
            continue
        if fixed and s[0] in TAIL_CHARS:
            fixed[-1] += s[0]
            s = s[1:].strip()
            if not s:
                continue
        fixed.append(s)
    return fixed


def _is_ascii_word(s: str, i: int) -> bool:
    if i <= 0 or i >= len(s):
        return False
    a, b = s[i - 1], s[i]
    return a.isascii() and a.isalnum() and b.isascii() and b.isalnum()


# 断句用的字表。没有标点的稿子只能靠这些兜住语义。
NO_START = "的了着过吗呢吧啊呀嘛么地得们"          # 不该出现在行首
NO_END = "不没很太更更最都也还就才又而但或者与及和把被给对从向往比让叫使是在想要会能应敢肯愿该第"
GOOD_END = "的了着过地得们吗呢吧啊呀嘛后时里中上下来去"   # 出现在断点前，是天然收尾
GOOD_START = "但而可因所如虽既就都也还又才更最已正刚将要没别再常由于对从被把这那其另然"
UNITS = "个年月日号点分秒岁元块毛斤米里克次人位天周层楼部集章页条段倍度张只件套台本辆架间门所"
NUM_CH = "第零〇一二三四五六七八九十百千万亿两几半"
SENT_END_S = "。！？!?；;…"
CLAUSE_END_S = "，,、：:"


def _cut_score(s: str, i: int, ideal: float, silence=None, L: int = 16,
               boundary=None) -> float:
    """给「在第 i 个字前断行」打分，分越高越该断。"""
    if i <= 0 or i >= len(s):
        return -99.0
    prev, nxt = s[i - 1], s[i]
    sc = 0.0

    punct = prev in SENT_END_S or prev in CLAUSE_END_S or prev == " "

    # 1) 标点最硬：有标点的地方就该断，别的信号不许抢
    if prev in SENT_END_S:
        sc += 4.2
    elif prev in CLAUSE_END_S:
        sc += 3.4
    elif prev == " ":
        sc += 1.0

    # 2) 音频里的真实停顿：说话的气口就是最好的断点
    if silence is not None:
        g = silence(i)
        if g:
            sc += min(float(g), 1.0) * 3.0

    # 3) 词边界：别从词中间劈开（"余|桂荣"）。jieba 分的词最可靠，
    #    拿不到 jieba 时退回 whisper 的词边界（中文基本是逐字，等于不限制）
    if boundary is not None and not punct:
        sc += 1.2 if boundary(i) else -1.8

    # 4) 虚词规则：有些字不该打头，有些字不该收尾（比停顿更硬）
    if nxt in NO_START:
        sc -= 3.2
    if prev in NO_END:
        sc -= 3.2
    if prev in GOOD_END:
        sc += 1.1
    if nxt in GOOD_START:
        sc += 1.0

    # 5) 数字和量词不许拆（75 个 / 三年 / 十六号）
    if (prev.isdigit() or prev in NUM_CH) and (nxt in UNITS or nxt in NUM_CH):
        sc -= 3.2
    if prev in UNITS and (nxt.isdigit() or nxt in NUM_CH):
        sc -= 1.2

    # 6) 别把英文单词、叠词劈开
    if _is_ascii_word(s, i):
        sc -= 3.0
    if i >= 2 and i + 2 <= len(s) and s[i - 2:i] == s[i:i + 2]:
        sc -= 0.8

    # 7) 长度：不越过「每行字数」，也别短得离谱
    if i > L:
        sc -= (i - L) * 0.9
    if i < ideal * 0.72:
        sc -= (ideal * 0.72 - i) * 1.0
    return sc


def _pick_cut(s: str, lo: int, hi: int, ideal: float, silence=None, L: int = 16,
              boundary=None) -> int:
    if hi <= lo:
        return max(1, min(len(s) - 1, int(round(ideal))))
    return max(range(lo, hi + 1),
               key=lambda i: _cut_score(s, i, ideal, silence, L, boundary))


def split_line(s: str, max_chars: int = 16, silence=None, boundary=None) -> list:
    """一句话 → 若干字幕行。

    优先级：标点 > 音频停顿 > 词边界 > 虚词与数字规则 > 长度。没有标点的
    稿子（转写结果就是没有标点）不会再被机械按字数劈开。

    ``silence(pos)``：音频里的停顿，pos 是这一行里的下标。
    ``boundary(pos)``：该位置是不是识别出来的词边界。
    """
    s = (s or "").strip()
    if not s:
        return []
    L = max(6, int(max_chars))
    soft = L          # 超过「每行字数」就找断点；找不到好断点会由下面的合并退回去
    min_len = max(5, int(L * 0.45))
    if len(s) <= soft:
        return [s]

    parts, rest, off = [], s, 0
    while len(rest) > soft:
        k = max(2, (len(rest) + L - 1) // L)
        ideal = len(rest) / k
        lo = max(3, int(ideal * 0.45))
        hi = min(int(L * 1.5), len(rest) - min_len)
        sil = (lambda i, base=off: silence(base + i)) if silence else None
        bnd = (lambda i, base=off: boundary(base + i)) if boundary else None
        cut = _pick_cut(rest, lo, hi, ideal, sil, L, bnd)
        parts.append(rest[:cut])
        rest = rest[cut:]
        off += cut
    if rest:
        parts.append(rest)

    parts = [p.strip() for p in parts if p.strip()]
    # 太短的碎行并回上一行
    merged = []
    for p in parts:
        if merged and (len(merged[-1]) < min_len or len(p) < min_len) \
                and len(merged[-1]) + len(p) <= int(L * 1.35):
            merged[-1] += p
        else:
            merged.append(p)
    return [p for p in merged if p]


def split_text(text: str, max_chars: int = 16) -> list:
    text = normalize(text)
    bounds = word_bounds(text)          # 文稿模式没有音频，词边界全靠 jieba
    lines = []
    for sent, s0, _s1 in sentence_spans(text):
        bnd = (lambda i, base=s0: (base + i) in bounds) if bounds else None
        lines.extend(split_line(sent, max_chars, boundary=bnd))
    return lines


# ---------------------------------------------------------------- 路线一：估算
def line_duration(s: str, rate: float, min_dur: float, max_dur: float) -> float:
    dur = char_weight(s) / max(rate, 0.5)
    if s and s[-1] in SENT_END:
        dur += 0.10
    return max(min_dur, min(max_dur, dur))


def trailing_gap(s: str, gap: float) -> float:
    if s and s[-1] in SENT_END:
        return gap
    if s and s[-1] in CLAUSE_END:
        return gap * 0.5
    return gap * 0.2


def build_timeline(lines: list, rate: float = 4.3, min_dur: float = 1.2,
                   max_dur: float = 6.0, gap: float = 0.30) -> list:
    cues, t = [], 0.0
    for s in lines:
        dur = line_duration(s, rate, min_dur, max_dur)
        cues.append((t, t + dur, s))
        t += dur + trailing_gap(s, gap)
    return cues


def estimate_cues(text: str, rate: float = 4.3, max_chars: int = 16,
                  min_dur: float = 1.2, max_dur: float = 6.0, gap: float = 0.30,
                  progress: Optional[Callable[[str], None]] = None) -> list:
    """只有文稿：按语速估时间轴，返回 [(start, end, text)]。"""
    text = normalize(text)
    if progress and punct_density(text) < PUNCT_MIN_DENSITY:
        progress("稿子没有标点，正在补标点…")
    text = repunct(text)
    lines = split_text(text, max_chars)
    if not lines:
        return []
    cues = build_timeline(lines, rate, min_dur, max_dur, gap)
    last = cues[-1][1]
    if last < min_dur:
        cues[-1] = (cues[-1][0], cues[-1][0] + min_dur, cues[-1][2])
    return cues


# ---------------------------------------------------------------- 文稿切行（带位置）
def sentence_spans(text: str):
    spans, start = [], 0
    for sent in split_sentences(text):
        i = text.find(sent, start)
        if i < 0:
            i = start
        spans.append((sent, i, i + len(sent)))
        start = i + len(sent)
    return spans


def build_lines(text: str, max_chars: int = 16, silence=None, boundary=None):
    """返回 [(行文本, 起点, 终点)]，下标对应 normalize 后的文稿。

    ``silence(pos)`` / ``boundary(pos)``：音频模式传进来，pos 是文稿里的绝对下标。
    """
    out = []
    for sent, s0, _s1 in sentence_spans(text):
        cursor = 0
        sil = (lambda i, base=s0: silence(base + i)) if silence else None
        bnd = (lambda i, base=s0: boundary(base + i)) if boundary else None
        for piece in split_line(sent, max_chars, silence=sil, boundary=bnd):
            i = sent.find(piece, cursor)
            if i < 0:
                i = cursor
            cursor = i + len(piece)
            out.append((piece, s0 + i, s0 + i + len(piece)))
    return out


# ---------------------------------------------------------------- 路线二：对齐
def keep_char(ch: str) -> bool:
    return ch not in DROP and (ch.isalnum() or bool(CJK.match(ch)))


def probe_duration(path: str) -> float:
    try:
        import av
        with av.open(str(path)) as c:
            if c.duration:
                return c.duration / 1_000_000
    except Exception:
        pass
    try:
        import soundfile as sf
        info = sf.info(str(path))
        return info.frames / info.samplerate
    except Exception:
        return 0.0


def align_char_times(ref: str, asr: str, asr_times: list, total: float):
    """文稿的每个保留字符 → (start, end)。

    返回 (times, 匹配率, 反查表)；反查表是「文稿字第 k 个字对应识别的第几个字」。
    """
    n_r = len(ref)
    out = [None] * n_r
    back = [-1] * n_r
    if n_r == 0:
        return out, 0.0, back
    if not asr:
        step = (total or n_r * 0.25) / n_r
        return [(i * step, (i + 1) * step) for i in range(n_r)], 0.0, back

    sm = SequenceMatcher(None, ref, asr, autojunk=False)
    matched = 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                out[i1 + k] = asr_times[j1 + k]
                back[i1 + k] = j1 + k
            matched += i2 - i1
        elif tag == "replace":
            blk_r, blk_a = i2 - i1, j2 - j1
            if blk_a == 0:
                continue
            a0 = asr_times[j1][0]
            a1 = asr_times[j2 - 1][1]
            span = max(a1 - a0, 0.001)
            for k in range(blk_r):
                out[i1 + k] = (a0 + span * k / blk_r, a0 + span * (k + 1) / blk_r)
            matched += min(blk_r, blk_a)

    # 缺失段：在前后已知时间之间按字数均分
    i = 0
    while i < n_r:
        if out[i] is not None:
            i += 1
            continue
        j = i
        while j < n_r and out[j] is None:
            j += 1
        prev_end = out[i - 1][1] if i > 0 else 0.0
        next_start = out[j][0] if j < n_r else (total or prev_end + 0.4 * (j - i))
        if next_start <= prev_end:
            next_start = prev_end + 0.2 * (j - i)
        cnt = j - i
        step = (next_start - prev_end) / cnt
        for k in range(cnt):
            out[i + k] = (prev_end + step * k, prev_end + step * (k + 1))
        i = j

    last = 0.0
    for k in range(n_r):
        s, e = out[k]
        s = max(s, last)
        e = max(e, s + 0.01)
        out[k] = (s, e)
        last = e
    return out, (matched / n_r if n_r else 0.0), back


def make_cues(lines: list, char_times: dict, min_dur: float = 0.8,
              max_dur: float = 8.0, hold: float = 0.12, total: float = 0.0) -> list:
    cues = []
    for line, a, b in lines:
        ts = [char_times[i] for i in range(a, b) if i in char_times]
        if not ts:
            continue
        start, end = ts[0][0], ts[-1][1]
        if end - start < min_dur:
            end = start + min_dur
        if end - start > max_dur:
            end = start + max_dur
        cues.append([start, end, line])

    for k in range(len(cues) - 1):
        nxt = cues[k + 1][0]
        if cues[k][1] > nxt - 0.02:
            cues[k][1] = max(cues[k][0] + 0.3, nxt - 0.02)
        elif hold > 0:
            gap = nxt - cues[k][1]
            if gap <= 0.8:
                cues[k][1] = nxt - min(hold, gap * 0.6)

    if cues and total > 0 and cues[-1][1] > total:
        cues[-1][1] = total
    return [tuple(c) for c in cues]


# ---------------------------------------------------------------- 时间源
def whisper_char_times(path: str, size: str = "medium", language: str = "auto",
                       progress: Optional[Callable[[str], None]] = None,
                       should_stop: Optional[Callable[[], bool]] = None,
                       hotwords: str = ""):
    """用本机 faster-whisper 出字级时间戳。返回 (字串, 时间列表, 音频时长)。"""
    from .asr import AsrEngine

    model = AsrEngine.load(size, note=progress)
    kwargs = dict(beam_size=5, word_timestamps=True, vad_filter=True,
                  condition_on_previous_text=False,
                  temperature=[0.0, 0.2, 0.4, 0.6],
                  compression_ratio_threshold=2.4,
                  log_prob_threshold=-1.0,
                  no_speech_threshold=0.6,
                  no_repeat_ngram_size=3,
                  vad_parameters=dict(min_silence_duration_ms=500, speech_pad_ms=300))
    if language and language != "auto":
        kwargs["language"] = language
    words = "、".join([w.strip() for w in (hotwords or "").replace("，", ",").split(",") if w.strip()])
    if words and language in ("zh", "en"):
        kwargs["initial_prompt"] = ("术语：" if language == "zh" else "Glossary: ") + words + "。"

    t0 = time.time()
    segments, info = model.transcribe(str(path), **kwargs)
    duration = float(getattr(info, "duration", 0) or 0)
    chars, times, ends = [], [], set()
    for seg in segments:
        if should_stop and should_stop():
            raise RuntimeError("已取消")
        for w in (getattr(seg, "words", None) or []):
            raw = "".join(ch for ch in (w.word or "") if keep_char(ch))
            if not raw:
                continue
            step = max((w.end - w.start) / len(raw), 0.001)
            for i, ch in enumerate(raw):
                chars.append(ch)
                times.append((float(w.start + i * step), float(w.start + (i + 1) * step)))
            ends.add(len(chars))          # 这个词结束的位置 = 可以断行的位置
        if progress and duration > 0:
            progress(f"对轴中 {min(99, int(float(seg.end) / duration * 100))}%"
                     f" · 已识别 {len(chars)} 字")
    if progress:
        progress(f"时间戳就绪 · {len(chars)} 字 · 用时 {time.time() - t0:.1f}s")
    return "".join(chars), times, duration, ends


def paraformer_char_times(path: str, model_dir: str,
                          progress: Optional[Callable[[str], None]] = None):
    """Paraformer 时间源（预留，未接入界面）。

    现状（2026-12 查证）：``funasr_onnx.Paraformer`` 的返回是 ``List[str]``，
    只给文字、不给字级时间戳；要拿 Paraformer 的 CIF 时间戳必须走 PyTorch 版
    funasr（额外 2 GB 级依赖），对一个 ONNX 轻量客户端不划算。所以对轴默认、
    目前也只走 faster-whisper。等哪天决定背 torch，再把这条接上。
    """
    try:
        from funasr_onnx import Paraformer  # type: ignore
    except Exception as e:
        raise RuntimeError(
            "Paraformer 运行时还没装。\n"
            "需要 funasr_onnx（pip install funasr_onnx），当前缺失：" + str(e)[:80])
    if not Path(model_dir).exists():
        raise RuntimeError(f"Paraformer 模型没找到：{model_dir}")
    if progress:
        progress("Paraformer 载入中…")
    model = Paraformer(model_dir, quantize=True, batch_size=1)
    res = model(audio_in=str(path))
    item = (res or [{}])[0] if isinstance(res, list) else (res or {})
    text = str(item.get("text", "") or "")
    stamps = item.get("timestamp") or []
    if not text or not stamps:
        raise RuntimeError("Paraformer 没有返回字级时间戳")
    chars, times = [], []
    for ch, span in zip(text, stamps):
        if not keep_char(ch):
            continue
        try:
            a, b = float(span[0]) / 1000.0, float(span[1]) / 1000.0
        except Exception:
            continue
        chars.append(ch)
        times.append((a, b))
    return "".join(chars), times, probe_duration(path)


def align_cues(audio: str, script: str, engine: str = "whisper", size: str = "medium",
               language: str = "auto", max_chars: int = 16, min_dur: float = 0.8,
               max_dur: float = 8.0, hold: float = 0.12, hotwords: str = "",
               model_dir: str = "",
               progress: Optional[Callable[[str], None]] = None,
               should_stop: Optional[Callable[[], bool]] = None):
    """音频 + 校对稿 → (cues, 匹配率, 音频时长)。"""
    text = normalize(script)
    if not text.strip():
        raise RuntimeError("文稿是空的")
    if punct_density(text) < PUNCT_MIN_DENSITY:
        if progress:
            progress("稿子没有标点，正在补标点…")
        text = repunct(text)

    total = probe_duration(audio)
    word_ends = set()
    if engine == "paraformer":
        asr_s, asr_t, dur = paraformer_char_times(audio, model_dir, progress=progress)
    else:
        asr_s, asr_t, dur, word_ends = whisper_char_times(
            audio, size, language, progress=progress,
            should_stop=should_stop, hotwords=hotwords)
    total = total or dur

    ref_chars, ref_pos = [], []
    for i, ch in enumerate(text):
        if keep_char(ch):
            ref_chars.append(ch)
            ref_pos.append(i)
    ref = "".join(ref_chars)
    if not ref:
        raise RuntimeError("文稿里没有可对齐的文字（全是标点？）")

    times, ratio, back = align_char_times(ref, asr_s, asr_t, total)
    char_times = {ref_pos[k]: times[k] for k in range(len(ref_pos))}
    cut_ok = {ref_pos[k] for k in range(len(ref_pos)) if back[k] in word_ends}
    jbounds = word_bounds(text)          # jieba 词边界优先，识别词边界兜底

    def silence(pos: int) -> float:
        """第 pos 个字之前的停顿（秒）。"""
        a = char_times.get(pos - 1)
        b = char_times.get(pos)
        if not a or not b:
            return 0.0
        return max(0.0, b[0] - a[1])

    def boundary(pos: int) -> bool:
        """第 pos 个字前面能不能断。"""
        if jbounds:
            return pos in jbounds
        return (not word_ends) or (pos in cut_ok)

    lines = build_lines(text, max_chars, silence=silence, boundary=boundary)
    lines = _split_overlong(lines, char_times, max_dur, max_chars, silence, boundary)
    cues = make_cues(lines, char_times, min_dur, max_dur, hold, total)
    if not cues:
        raise RuntimeError("没能生成字幕行")
    return cues, ratio, total


def _line_span(a: int, b: int, char_times: dict) -> float:
    ts = [char_times[i] for i in range(a, b) if i in char_times]
    if not ts:
        return 0.0
    return ts[-1][1] - ts[0][0]


def _split_overlong(lines: list, char_times: dict, max_dur: float,
                    max_chars: int, silence, boundary=None) -> list:
    """一条字幕超过上限时长时，在它内部的停顿处再拆一刀，而不是截断尾巴。"""
    out = []
    stack = list(reversed(lines))
    guard = 0
    while stack and guard < 4000:
        guard += 1
        piece, a, b = stack.pop()
        span = _line_span(a, b, char_times)
        if span <= max_dur or len(piece) <= 6:
            out.append((piece, a, b))
            continue
        ideal = len(piece) / 2.0
        lo = max(3, int(ideal * 0.5))
        hi = min(len(piece) - 3, int(ideal * 1.5))
        sil = (lambda i, base=a: silence(base + i))
        bnd = (lambda i, base=a: boundary(base + i)) if boundary else None
        cut = _pick_cut(piece, lo, hi, ideal, sil, max_chars, bnd)
        stack.append((piece[cut:], a + cut, b))
        stack.append((piece[:cut], a, a + cut))
    out.extend(reversed(stack))
    out.sort(key=lambda x: x[1])
    return out


# ---------------------------------------------------------------- 输出适配
def cues_to_result(cues: list, path: str = "", engine: str = "align",
                   extra: Optional[dict] = None) -> dict:
    """转成 asr.py 认的 result 结构，导出直接复用 to_srt / to_ass / to_vtt / to_txt。"""
    rows = [{"start": float(a), "end": float(b), "text": tidy_line(s), "conf": 0.0}
            for a, b, s in cues]
    res = {
        "segments": rows,
        "language": "zh",
        "lang_prob": 0.0,
        "duration": float(cues[-1][1]) if cues else 0.0,
        "clip_start": 0.0,
        "clip_end": None,
        "seconds": 0.0,
        "text": "\n".join(r["text"] for r in rows),
        "path": path,
        "engine": engine,
    }
    if extra:
        res.update(extra)
    return res


# ---------------------------------------------------------------- 命令行自测
def _main(argv=None) -> int:
    import argparse
    import sys

    p = argparse.ArgumentParser(description="对轴：文稿估时间轴，或音频+文稿对时间轴")
    p.add_argument("script", help="校对好的 txt 文稿")
    p.add_argument("--audio", help="给了音频就走对齐，不给就按语速估算")
    p.add_argument("-o", "--out", help="输出 srt 路径")
    p.add_argument("--size", default="medium", help="faster-whisper 档位")
    p.add_argument("--rate", type=float, default=4.3)
    p.add_argument("--max-chars", type=int, default=16)
    p.add_argument("--min-dur", type=float, default=0.0)
    a = p.parse_args(argv)

    from . import asr as _asr

    src = Path(a.script)
    if not src.exists():
        print(f"找不到文件：{src}", file=sys.stderr)
        return 2
    body = src.read_text(encoding="utf-8-sig", errors="ignore")

    if a.audio:
        cues, ratio, total = align_cues(
            a.audio, body, size=a.size, max_chars=a.max_chars,
            min_dur=a.min_dur or 0.8, progress=print)
        print(f"\n匹配率 {ratio * 100:.1f}% · {len(cues)} 条 · 音频 {total:.1f}s")
        res = cues_to_result(cues, a.audio, "whisper", {"align_ratio": ratio})
    else:
        cues = estimate_cues(body, rate=a.rate, max_chars=a.max_chars,
                             min_dur=a.min_dur or 1.2)
        print(f"\n{len(cues)} 条 · 总长 {_asr._ts(cues[-1][1])}")
        res = cues_to_result(cues, a.script, "estimate")

    out = Path(a.out) if a.out else src.with_suffix(".srt")
    _asr.save_srt(res, str(out))
    print(f"已写入：{out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())