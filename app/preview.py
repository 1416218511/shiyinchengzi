# -*- coding: utf-8 -*-
"""拾音成字 · 源文件预览（波形 / 视频抽帧 / 播放 / 范围截取）。

从 Qwen3-TTS Studio 的转字幕页抽出，只保留预览与截取相关控件。
"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QEvent, QPointF, Qt, QRectF, QThread, Signal, QUrl
from PySide6.QtGui import (QColor, QFont, QImage, QPainter, QPainterPath, QPen,
                           QPixmap)
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtMultimediaWidgets import QVideoWidget
from PySide6.QtWidgets import (QFileDialog, QFrame, QHBoxLayout, QLabel, QLineEdit,
                               QPushButton, QSlider, QStackedWidget, QStyle,
                               QVBoxLayout, QWidget)

from . import asr
from .common import (AUDIO_EXTS, ASR_EXTS, VIDEO_EXTS, fmt_hms, fmt_ms, parse_time,
                     probe_duration)
from .theme import C, THEME_SIGNAL
from .widgets import Card, glyph_icon, icon_button, label


class PeakWorker(QThread):
    """后台算波形峰值，避免大文件卡界面。"""
    ready = Signal(str, object)

    def __init__(self, path: str, parent=None):
        super().__init__(parent)
        self.path = path

    def run(self):
        try:
            self.ready.emit(self.path, asr.waveform(self.path))
        except Exception:
            self.ready.emit(self.path, None)


class RangeBar(QWidget):
    """转写范围条：双滑块 + 当前播放位置竖线。"""
    changed = Signal(float, float)
    scrubbed = Signal(float)   # 拖动手柄时实时回传该手柄的时间，用于画面/播放头跟随
    released = Signal()        # 松手：此时才真正 seek 播放器，避免拖拽期间堆积 seek

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(26)
        self.setMinimumWidth(200)
        self.setCursor(Qt.PointingHandCursor)
        self.total = 0.0
        self.a = 0.0
        self.b = 0.0
        self.pos = 0.0
        self._drag = None

    def set_total(self, sec: float):
        self.total = max(0.0, float(sec or 0))
        self.a = 0.0
        self.b = self.total
        self.update()

    def set_range(self, a: float, b: float):
        self.a = max(0.0, min(float(a), self.total))
        self.b = max(self.a + 1.0, min(float(b), self.total))
        self.update()

    def set_pos(self, sec: float):
        self.pos = max(0.0, min(float(sec or 0), self.total))
        self.update()

    def _x(self, sec: float) -> float:
        w = max(1, self.width() - 14)
        return 7 + (sec / self.total * w if self.total else 0)

    def _sec(self, x: float) -> float:
        w = max(1, self.width() - 14)
        return max(0.0, min(self.total, (x - 7) / w * self.total))

    def mousePressEvent(self, e):
        if not self.total:
            return
        x = e.position().x()
        da = abs(x - self._x(self.a))
        db = abs(x - self._x(self.b))
        self._drag = 'a' if da <= db else 'b'
        self._move_to(x)

    def mouseMoveEvent(self, e):
        if self._drag:
            self._move_to(e.position().x())

    def mouseReleaseEvent(self, e):
        had = self._drag
        self._drag = None
        if had:
            self.released.emit()

    def _move_to(self, x: float):
        v = self._sec(x)
        if self._drag == 'a':
            self.a = min(v, self.b - 1.0)
        elif self._drag == 'b':
            self.b = max(v, self.a + 1.0)
        self.a = max(0.0, self.a)
        self.b = min(self.total, self.b)
        self.update()
        self.changed.emit(self.a, self.b)
        if self._drag:
            self.scrubbed.emit(self.a if self._drag == 'a' else self.b)

    def paintEvent(self, ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        mid = self.height() / 2
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(C["panel2"]))
        p.drawRoundedRect(QRectF(7, mid - 3, self.width() - 14, 6), 3, 3)
        if self.total and self.b > self.a:
            p.setBrush(QColor(C["accent"]))
            x1, x2 = self._x(self.a), self._x(self.b)
            p.drawRoundedRect(QRectF(x1, mid - 3, max(2.0, x2 - x1), 6), 3, 3)
            p.setBrush(QColor(C["accent"]))
            p.drawEllipse(QPointF(x1, mid), 5.5, 5.5)
            p.drawEllipse(QPointF(x2, mid), 5.5, 5.5)
        if self.total:
            pen = QPen(QColor(C["text"]), 1)
            p.setPen(pen)
            p.drawLine(QPointF(self._x(self.pos), 2), QPointF(self._x(self.pos), self.height() - 2))
        p.end()


class ScrubFrameWorker(QThread):
    """拖动时按最新时间点抽帧；请求自动合并，保证只渲染最后一帧。"""
    ready = Signal(object)          # QImage 或 None

    def __init__(self, path: str, parent=None):
        super().__init__(parent)
        self.path = path
        self._cond = threading.Condition()
        self._req: Optional[float] = None
        self._halt = False

    def request(self, sec: float):
        with self._cond:
            self._req = max(0.0, float(sec))
            self._cond.notify()

    def halt(self):
        with self._cond:
            self._halt = True
            self._req = None
            self._cond.notify()

    def run(self):
        while True:
            with self._cond:
                while self._req is None and not self._halt:
                    self._cond.wait(0.3)
                if self._halt:
                    return
                sec = self._req
                self._req = None
            try:
                data = asr.poster_frame(self.path, sec)
            except Exception:
                data = None
            img = None
            if data:
                raw, w, h = data
                img = QImage(raw, w, h, w * 3, QImage.Format_RGB888).copy()
            self.ready.emit(img)


class PosterWorker(QThread):
    """后台抽视频封面帧。"""
    ready = Signal(str, object)

    def __init__(self, path: str, parent=None):
        super().__init__(parent)
        self.path = path

    def run(self):
        try:
            self.ready.emit(self.path, asr.poster_frame(self.path))
        except Exception:
            self.ready.emit(self.path, None)


class PeakView(QWidget):
    """音频预览：圆角底 + 对称柱状波形 + 可点击的播放头（Audition 那种竖线）。"""

    scrubbed = Signal(float)      # 在波形上点/拖到某一秒

    def __init__(self, parent=None, height: int = 180):
        super().__init__(parent)
        self.setFixedHeight(int(height))
        self.setMinimumWidth(220)
        self.setMouseTracking(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip("在波形上点一下即可定位，按住可以拖")
        self._peaks = None
        self._hint = "音频波形"
        self._head = 0.0          # 播放头位置（秒）
        self._total = 0.0         # 总时长（秒）
        self._drag = False
        self._cache = None        # 波形底图缓存：播放时只重画播放头，不重排柱子

    # ---- 数据
    def set_peaks(self, peaks):
        self._peaks = peaks
        self._cache = None
        self.update()

    def set_hint(self, text: str):
        self._hint = text
        self._cache = None
        self.update()

    def set_total(self, sec: float):
        self._total = max(0.0, float(sec or 0))
        if self._head > self._total:
            self._head = self._total
        self.update()

    def resizeEvent(self, e):
        # 尺寸一变底图就作废：只比宽度会漏掉高度和 DPI 的变化
        self._cache = None
        super().resizeEvent(e)

    def retheme(self):
        """主题切换后底色和柱子颜色都换了，缓存的波形底图必须重画。

        paintEvent 只在宽度变化时重建缓存，换主题不改宽度，
        所以这里要手动把缓存丢掉，否则会留着上一套主题的白色底。
        """
        self._cache = None
        self.update()

    def set_head(self, sec: float):
        head = max(0.0, min(float(sec or 0), self._total))
        if not self._drag and abs(head - self._head) < 0.008:
            return
        self._head = head
        self.update()

    # ---- 几何 / 交互
    def _inner(self) -> QRectF:
        return QRectF(self.rect()).adjusted(1, 1, -1, -1).adjusted(14, 10, -14, -10)

    def _x_to_sec(self, x: float) -> float:
        inner = self._inner()
        if self._total <= 0 or inner.width() <= 0:
            return 0.0
        r = (float(x) - inner.left()) / inner.width()
        return max(0.0, min(1.0, r)) * self._total

    def _emit_at(self, x: float):
        sec = self._x_to_sec(x)
        self._head = sec
        self.update()
        self.scrubbed.emit(sec)

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton and self._total > 0:
            self._drag = True
            self._emit_at(e.position().x())
            return
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e):
        if self._drag:
            self._emit_at(e.position().x())
            return
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e):
        if self._drag and e.button() == Qt.LeftButton:
            self._drag = False
            self._emit_at(e.position().x())
            return
        super().mouseReleaseEvent(e)

    # ---- 绘制
    def _build_cache(self):
        dpr = float(self.devicePixelRatioF() or 1.0)
        pm = QPixmap(max(1, int(self.width() * dpr)), max(1, int(self.height() * dpr)))
        pm.setDevicePixelRatio(dpr)
        pm.fill(Qt.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.Antialiasing)
        rect = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        p.setBrush(QColor(C["wave_bg"]))
        p.setPen(QPen(QColor(C["line2"]), 1))
        p.drawRoundedRect(rect, 10, 10)
        inner = self._inner()
        if self._peaks is None or len(self._peaks) == 0:
            p.setPen(QColor(C["sub2"]))
            p.drawText(inner, Qt.AlignCenter, self._hint)
            p.end()
            self._cache = pm
            return
        n = len(self._peaks)
        # 窄栏（对轴左列只有 480）时把峰值合到像素列，避免柱子互相盖成一块
        cols = max(24, int(inner.width() / 2.2))
        peaks = self._peaks
        if n > cols:
            step = n / float(cols)
            peaks = [float(max(peaks[int(i * step):max(int(i * step) + 1, int((i + 1) * step))]))
                     for i in range(cols)]
            n = len(peaks)
        cw = inner.width() / float(n)
        mid = inner.center().y()
        half = inner.height() / 2.0 - 2
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(C["accent"]))
        for i, v in enumerate(peaks):
            h = max(2.0, float(v) * half)
            x = inner.left() + i * cw
            w = max(1.2, cw - 1.0)
            p.drawRoundedRect(QRectF(x, mid - h, w, h * 2), 1.2, 1.2)
        p.end()
        self._cache = pm

    @staticmethod
    def _fmt_head(sec: float) -> str:
        sec = max(0.0, float(sec or 0))
        if sec >= 3600:
            return f"{int(sec // 3600)}:{int(sec % 3600 // 60):02d}:{int(sec % 60):02d}"
        return f"{int(sec // 60):02d}:{sec % 60:04.1f}"

    def paintEvent(self, ev):
        dpr = float(self.devicePixelRatioF() or 1.0)
        if self._cache is None or self._cache.width() != max(1, int(self.width() * dpr)):
            self._build_cache()
        p = QPainter(self)
        p.drawPixmap(0, 0, self._cache)
        if self._peaks is None or len(self._peaks) == 0 or self._total <= 0:
            p.end()
            return
        inner = self._inner()
        x = inner.left() + (self._head / self._total) * inner.width()
        p.setRenderHint(QPainter.Antialiasing)
        edge = QColor(C["bg"])
        head = QColor(C["text"])
        # 深色衬边 → 波形再密也看得清
        p.setPen(Qt.NoPen)
        p.setBrush(edge)
        p.drawRect(QRectF(x - 2.6, inner.top(), 5.2, inner.height()))
        p.setPen(QPen(head, 2.0))
        p.drawLine(QPointF(x, inner.top() + 1), QPointF(x, inner.bottom() - 1))
        tri = QPainterPath()
        tri.moveTo(x - 6.0, inner.top() + 1)
        tri.lineTo(x + 6.0, inner.top() + 1)
        tri.lineTo(x, inner.top() + 9)
        tri.closeSubpath()
        p.setPen(QPen(edge, 1.0))
        p.setBrush(head)
        p.drawPath(tri)
        # 时间气泡
        f = QFont(self.font())
        f.setPointSize(max(7, f.pointSize() - 2))
        f.setBold(True)
        p.setFont(f)
        txt = self._fmt_head(self._head)
        tw = p.fontMetrics().horizontalAdvance(txt) + 14
        bh = 19.0
        bx = min(max(inner.left() + 1, x - tw / 2.0), inner.right() - tw - 1)
        r = QRectF(bx, inner.top() + 13, tw, bh)
        p.setPen(QPen(QColor(C["badge_line"]), 1))
        p.setBrush(QColor(C["badge_bg"]))
        p.drawRoundedRect(r, 5, 5)
        p.setPen(QColor(C["accent"]))
        p.drawText(r, Qt.AlignCenter, txt)
        p.end()


class AsrSourceCard(Card):
    """源文件：预览（视频框 / 音频波形）+ 播放 / 暂停 + 时间轴拖动。"""
    picked = Signal(str)

    def __init__(self, parent=None, title: str = "源文件", note: str = "",
                 show_range: bool = True, wave_for_video: bool = False,
                 wave_h: int = 180, preview_mode: str = "wave",
                 fit_video: bool = False):
        super().__init__(parent, margins=(16, 12, 16, 12), spacing=8)
        self.path: Optional[str] = None
        self.is_video = False
        self.show_range = bool(show_range)
        # 视频也画波形（对轴只看声音，不需要画面占一大块）
        self.wave_for_video = bool(wave_for_video)
        # 视频默认给「画面」还是「波形」，看得到画面时卡片头会给一个切换
        self.preview_mode = preview_mode if preview_mode in ("wave", "video") else "wave"
        # 画面按 16:9 撑满卡片宽度（只在专门的预览卡上开）
        self.fit_video = bool(fit_video)
        self._wave_h = int(wave_h)
        self.view_mode = "wave"
        self._dragging = False
        self._peak_worker = None
        self.a = 0.0
        self.b = 0.0
        self._range_total = 0.0
        self._frame_mode = False      # 暂停时是否仍显示视频画面（拖范围/拖进度后为 True）
        self._scrub_pending = 0.0
        self._frame_worker = None
        self._frame_img = None
        self._pending_seek = None     # 播放器还没加载好时暂存的 seek 目标
        self.setAcceptDrops(True)

        head = QHBoxLayout()
        head.setSpacing(8)
        head.addWidget(label(title, "label"))
        self.lb_type = QLabel("未选择")
        self.lb_type.setObjectName("pillAccent")
        self.lb_type.hide()
        head.addWidget(self.lb_type)
        self.lb_name = label("", "tiny")
        head.addWidget(self.lb_name, 1)
        self.lb_info = label("", "tiny")
        head.addWidget(self.lb_info)
        if note:
            head.addWidget(label(note, "hint"))
        self.box.addLayout(head)

        # 预览区：空 / 波形 / 视频
        self.stack = QStackedWidget()
        self.stack.setFixedHeight(int(wave_h))
        self.empty = QFrame()
        self.empty.setObjectName("drop")
        el = QVBoxLayout(self.empty)
        el.setContentsMargins(14, 14, 14, 14)
        el.setSpacing(4)
        t1 = QLabel("把音频或视频拖进来")
        t1.setAlignment(Qt.AlignCenter)
        el.addStretch(1)
        el.addWidget(t1)
        t2 = QLabel("支持 wav / mp3 / flac / m4a，视频 mp4 / mov / mkv 也能读")
        t2.setAlignment(Qt.AlignCenter)
        t2.setWordWrap(True)
        el.addWidget(t2)
        el.addStretch(1)
        self._empty_t1, self._empty_t2 = t1, t2
        self.wave = PeakView(height=wave_h)
        self.wave.scrubbed.connect(self._on_wave_scrub)   # 波形上点一下就能定位
        self.video_view = QVideoWidget()
        self.video_view.setMinimumHeight(int(wave_h))
        self.poster_lb = QLabel()
        self.poster_lb.setAlignment(Qt.AlignCenter)
        self.poster_lb.setStyleSheet("background: #000; border-radius: 10px; color: #7A8797;")
        self.stack.addWidget(self.empty)
        self.stack.addWidget(self.wave)
        self.stack.addWidget(self.poster_lb)
        self.stack.addWidget(self.video_view)
        self._poster = None
        self.box.addWidget(self.stack)

        # 播放控制（没选文件时整行隐藏）
        self.ctrl = QWidget()
        tr_row = QHBoxLayout(self.ctrl)
        tr_row.setContentsMargins(0, 0, 0, 0)
        tr_row.setSpacing(8)
        self.btn_play = icon_button("play", C["accent"], 18, "播放")
        self.btn_play.setEnabled(False)
        self.btn_play.setFixedSize(34, 30)
        self.btn_play.clicked.connect(self._toggle)
        tr_row.addWidget(self.btn_play)
        self.lb_time = label("00:00 / 00:00", "tiny")
        self.lb_time.setFixedWidth(96)
        self.lb_time.setAlignment(Qt.AlignCenter)
        tr_row.addWidget(self.lb_time)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 0)
        self.slider.setEnabled(False)
        self.slider.sliderPressed.connect(self._seek_start)
        self.slider.sliderMoved.connect(self._seek_move)
        self.slider.sliderReleased.connect(self._seek_end)
        self.slider.installEventFilter(self)
        tr_row.addWidget(self.slider, 1)

        # 视频：画面 / 波形 切换（只对带画面的视频卡显示）
        self.seg_view = QWidget()
        sv = QHBoxLayout(self.seg_view)
        sv.setContentsMargins(0, 0, 0, 0)
        sv.setSpacing(2)
        self.btn_view_pic = QPushButton("画面")
        self.btn_view_wave = QPushButton("波形")
        for b in (self.btn_view_pic, self.btn_view_wave):
            b.setObjectName("segMini")
            b.setCheckable(True)
            b.setCursor(Qt.PointingHandCursor)
            b.setFixedHeight(24)
            b.setFixedWidth(46)
            sv.addWidget(b)
        self.btn_view_pic.setChecked(True)
        self.btn_view_pic.clicked.connect(lambda: self._set_view("video"))
        self.btn_view_wave.clicked.connect(lambda: self._set_view("wave"))
        self.seg_view.hide()
        tr_row.addWidget(self.seg_view)

        self.box.addWidget(self.ctrl)
        self.ctrl.hide()

        # 转写范围：手动输入 + 双滑块，两者同步
        self.range_box = QWidget()
        rv = QVBoxLayout(self.range_box)
        rv.setContentsMargins(0, 2, 0, 0)
        rv.setSpacing(2)
        rrow = QHBoxLayout()
        rrow.setSpacing(6)
        rrow.addWidget(label("转写范围", "label"))
        self.ed_a = QLineEdit()
        self.ed_a.setFixedWidth(78)
        self.ed_a.setAlignment(Qt.AlignCenter)
        self.ed_a.setPlaceholderText("00:00")
        self.ed_b = QLineEdit()
        self.ed_b.setFixedWidth(78)
        self.ed_b.setAlignment(Qt.AlignCenter)
        self.ed_b.setPlaceholderText("00:00")
        self.btn_all = QPushButton("全片")
        self.btn_all.setObjectName("link")
        self.btn_all.setCursor(Qt.PointingHandCursor)
        rrow.addWidget(self.ed_a)
        rrow.addWidget(label("→", "tiny"))
        rrow.addWidget(self.ed_b)
        rrow.addWidget(self.btn_all)
        self.lb_range = label("", "tiny")
        rrow.addWidget(self.lb_range, 1)
        rv.addLayout(rrow)
        self.bar = RangeBar()
        self.bar.changed.connect(self._on_bar)
        self.bar.scrubbed.connect(self._on_scrub)
        self.bar.released.connect(self._on_range_release)
        rv.addWidget(self.bar)
        self.box.addWidget(self.range_box)
        self.range_box.hide()

        self.ed_a.editingFinished.connect(self._on_edit)
        self.ed_b.editingFinished.connect(self._on_edit)
        self.btn_all.clicked.connect(self._all)

        # 文件按钮
        row = QHBoxLayout()
        row.setSpacing(8)
        self.btn_pick = QPushButton("选择文件")
        self.btn_pick.setObjectName("ghost")
        self.btn_pick.setCursor(Qt.PointingHandCursor)
        self.btn_pick.clicked.connect(self._pick)
        row.addWidget(self.btn_pick)
        self.lb_hint = label("也可直接拖到上面的方框里", "tiny")
        row.addWidget(self.lb_hint, 1)
        self.btn_clear = QPushButton("取消选择")
        self.btn_clear.setObjectName("link")
        self.btn_clear.setCursor(Qt.PointingHandCursor)
        self.btn_clear.clicked.connect(self.clear_file)
        self.btn_clear.hide()
        row.addWidget(self.btn_clear)
        self.box.addLayout(row)

        # 播放器
        self.player = QMediaPlayer(self)
        self.audio_out = QAudioOutput(self)
        self.audio_out.setVolume(1.0)
        self.player.setAudioOutput(self.audio_out)
        self.player.setVideoOutput(self.video_view)
        self.player.positionChanged.connect(self._on_pos)
        self.player.durationChanged.connect(self._on_dur)
        self.player.playbackStateChanged.connect(self._on_state)
        self.player.mediaStatusChanged.connect(self._on_status)
        self.player.errorOccurred.connect(self._on_err)

        THEME_SIGNAL.changed.connect(lambda _m: self._style())
        self._style()

    # ---- 外观
    def _style(self):
        self.empty.setStyleSheet(
            f"QFrame#drop {{ background: {C['wave_bg']}; border: 1px dashed {C['line2']};"
            f" border-radius: 10px; }}")
        self._empty_t1.setStyleSheet(f"color: {C['text']}; font-size: 12.5px; background: transparent; border: none;")
        self._empty_t2.setStyleSheet(f"color: {C['sub2']}; font-size: 11px; background: transparent; border: none;")
        self.wave.retheme()

    # ---- 选文件
    def _pick(self):
        out, _ = QFileDialog.getOpenFileName(self, "选择音频或视频", "",
                                             f"音视频文件 ({ASR_EXTS});;所有文件 (*)")
        if out:
            self.set_file(out)

    def _kind(self, path: str):
        ext = Path(path).suffix.lower().lstrip(".")
        if ext in VIDEO_EXTS:
            return True, ext.upper()
        return False, ext.upper()

    def pick_file(self):
        """外部按钮/快捷键也能调起选择框。"""
        self._pick()

    def _apply_type_style(self, is_video: bool):
        """音频用青色胶囊(pillAccent)，视频用紫色胶囊(pillAccent2)。

        QSS 已按 objectName 应用，改完名字必须 unpolish/polish 才会重新匹配，
        否则同一个标签从音频换成视频时颜色不会变。
        """
        name = "pillAccent2" if is_video else "pillAccent"
        if self.lb_type.objectName() == name:
            return
        self.lb_type.setObjectName(name)
        st = self.lb_type.style()
        st.unpolish(self.lb_type)
        st.polish(self.lb_type)
        self.lb_type.update()

    def set_file(self, path: str):
        self.stop()
        self._frame_img = None
        self._pending_seek = None
        self.path = str(path)
        self.is_video, tag = self._kind(path)
        self._apply_type_style(self.is_video)
        self.lb_type.setText(("视频 · " if self.is_video else "音频 · ") + tag)
        self.lb_type.show()
        self.lb_name.setText(Path(path).name)
        self.lb_name.setToolTip(str(path))
        dur = probe_duration(path)
        size_mb = Path(path).stat().st_size / 1024 / 1024 if Path(path).exists() else 0
        bits = [f"{dur:.1f} 秒" if dur else "", f"{size_mb:.1f} MB"]
        self.lb_info.setText(" · ".join([b for b in bits if b]))

        self.player.setSource(QUrl.fromLocalFile(str(path)))
        self.btn_play.setEnabled(True)
        self.slider.setEnabled(True)
        self.lb_time.setText(f"00:00 / {fmt_ms(int(dur * 1000)) if dur else '00:00'}")
        self.btn_clear.show()
        self.lb_hint.setText("点 ▶ 播放试听；波形上点一下即可定位")
        # 播放头：总长给到波形，位置归零
        self.wave.set_total(float(dur or 0))
        self.wave.set_head(0.0)

        self.ctrl.show()
        self.range_box.setVisible(self.show_range)
        self._range_total = max(0.0, float(dur or 0))
        self.bar.set_total(self._range_total)
        self.bar.set_pos(0)
        self.a, self.b = 0.0, self._range_total
        self.bar.set_range(self.a, self.b)
        self._sync_range_texts()

        # 有画面的视频卡：默认停在「画面」，同时后台把波形也算好，切过去即用
        can_show_pic = self.is_video and self.preview_mode == "video"
        self.view_mode = "video" if can_show_pic else "wave"
        self.seg_view.setVisible(can_show_pic)
        self.btn_view_pic.setChecked(can_show_pic)
        self.btn_view_wave.setChecked(not can_show_pic)
        if can_show_pic:
            self._fit_video_height()
        else:
            self.stack.setFixedHeight(int(self._wave_h))

        if self.is_video and not self.wave_for_video:
            self._poster = None
            self.poster_lb.clear()
            self.poster_lb.setText("正在抽取画面…")
            self.stack.setCurrentWidget(self.poster_lb)
            self._poster_worker = PosterWorker(str(path), parent=self)
            self._poster_worker.ready.connect(self._on_poster)
            self._poster_worker.start()
        elif self.is_video:
            self.wave.set_peaks(None)
            self.wave.set_hint("正在生成波形…")
            self._peak_worker = PeakWorker(str(path), parent=self)
            self._peak_worker.ready.connect(self._on_peaks)
            self._peak_worker.start()
            if can_show_pic:
                self._frame_img = None
                self.poster_lb.setPixmap(QPixmap())
                self.poster_lb.setText("正在读取画面…")
                self.stack.setCurrentWidget(self.poster_lb)
                self._show_frame(0.0)
        else:
            self.stack.setCurrentWidget(self.wave)
            self.wave.set_peaks(None)
            self.wave.set_hint("正在生成波形…")
            self._peak_worker = PeakWorker(str(path), parent=self)
            self._peak_worker.ready.connect(self._on_peaks)
            self._peak_worker.start()
        self.picked.emit(str(path))

    def _on_poster(self, path: str, data):
        if path != self.path or not self.is_video:
            return
        if not data:
            self.poster_lb.setText("这个视频抽不出画面，声音仍可播放/转写")
            return
        raw, w, h = data
        img = QImage(raw, w, h, w * 3, QImage.Format_RGB888).copy()
        ph = self.stack.height()
        pw = max(1, self.stack.width())
        pix = QPixmap.fromImage(img).scaled(pw, ph, Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation)
        self._poster = pix
        self.poster_lb.setPixmap(pix)
        self.poster_lb.setText("")

    def _on_peaks(self, path: str, peaks):
        if path != self.path or (self.is_video and not self.wave_for_video):
            return
        self.wave.set_peaks(peaks)
        if peaks is None or len(peaks) == 0:
            self.wave.set_hint("这个文件解码不出波形，仍可转写")

    def clear_file(self):
        self.stop()
        if self._frame_worker is not None:
            self._frame_worker.halt()
            self._frame_worker = None
        self._frame_img = None
        self.path = None
        self.is_video = False
        self.view_mode = "wave"
        self.wave.set_total(0.0)
        self.wave.set_head(0.0)
        self.seg_view.hide()
        self.player.setSource(QUrl())
        self.lb_type.hide()
        self.lb_name.setText("")
        self.lb_info.setText("")
        self.lb_time.setText("00:00 / 00:00")
        self.btn_play.setEnabled(False)
        self.slider.setEnabled(False)
        self.slider.setRange(0, 0)
        self.btn_clear.hide()
        self.ctrl.hide()
        self.range_box.hide()
        self._poster = None
        self.lb_hint.setText("也可直接拖到上面的方框里")
        self.stack.setCurrentWidget(self.empty)

    # ---- 转写范围
    def _sync_range_texts(self):
        hour = self._range_total >= 3600
        self.ed_a.setText(fmt_hms(self.a, hour))
        self.ed_b.setText(fmt_hms(self.b, hour))
        span = max(0.0, self.b - self.a)
        self.lb_range.setText(f"共 {fmt_hms(span, hour)}")

    def _on_bar(self, a: float, b: float):
        self.a, self.b = a, b
        self._sync_range_texts()

    def _on_wave_scrub(self, sec: float):
        """直接在波形上点/拖：播放头、进度条、画面一起跟到该时间。"""
        if not self.path:
            return
        sec = max(0.0, min(float(sec or 0), self._range_total or float(sec or 0)))
        ms = int(sec * 1000)
        self._seek_to(ms)          # 正在播放时，setPosition 之后会从新位置接着放
        self.slider.setValue(ms)
        self.bar.set_pos(sec)
        self.lb_time.setText(f"{fmt_ms(ms)} / {fmt_ms(self.player.duration())}")
        self.wave.set_head(sec)
        if (self.is_video and self.view_mode == "video"
                and self.player.playbackState() != QMediaPlayer.PlayingState):
            self._show_frame(sec)

    def _on_scrub(self, sec: float):
        """拖范围手柄：播放头、时间、画面一起跟到该时间（剪映式联动）。"""
        loop = self.player.playbackState() == QMediaPlayer.PlayingState
        if not self.path:
            return
        self._scrub_pending = max(0.0, min(sec, self._range_total))
        if loop:
            self.player.pause()
        self.bar.set_pos(self._scrub_pending)
        ms = int(self._scrub_pending * 1000)
        self.lb_time.setText(f"{fmt_ms(ms)} / {fmt_ms(self.player.duration())}")
        self.slider.setValue(ms)
        self.wave.set_head(self._scrub_pending)
        if self.is_video:
            self._show_frame(self._scrub_pending)

    def _on_range_release(self):
        if not self.path:
            return
        self._seek_to(int(self._scrub_pending * 1000))

    # ---- 视频画面跟随（暂停/拖动时抽帧显示）
    def _ensure_frame_worker(self):
        if self._frame_worker is None or self._frame_worker.path != self.path:
            if self._frame_worker is not None:
                self._frame_worker.halt()
                self._frame_worker.wait(600)
            self._frame_worker = ScrubFrameWorker(self.path, parent=self)
            self._frame_worker.ready.connect(self._on_frame)
            self._frame_worker.start()

    def _fit_video_height(self):
        """视频画面按 16:9 撑满卡片宽度，别留左右黑边。"""
        if not (self.fit_video and self.is_video and self.preview_mode == "video"):
            return
        w = max(1, self.width() - 34)
        h = max(180, min(230, int(w * 9 / 16)))
        if abs(self.stack.height() - h) > 2:
            self.stack.setFixedHeight(h)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._fit_video_height()

    def showEvent(self, e):
        super().showEvent(e)
        self._fit_video_height()

    def _set_view(self, mode: str):
        """切「画面 / 波形」：画面跟着播放头和拖动实时变，波形切回去即用。"""
        if not self.path or not self.is_video:
            return
        self.view_mode = "video" if mode == "video" else "wave"
        self.btn_view_pic.setChecked(self.view_mode == "video")
        self.btn_view_wave.setChecked(self.view_mode == "wave")
        if self.view_mode == "wave":
            self.stack.setCurrentWidget(self.wave)
            return
        if self.player.playbackState() == QMediaPlayer.PlayingState:
            self.stack.setCurrentWidget(self.video_view)
        else:
            self._show_frame(self.player.position() / 1000.0)

    def _show_frame(self, sec: float):
        if not self.path or not self.is_video or self.view_mode != "video":
            return
        self._ensure_frame_worker()
        self._frame_mode = True
        self._frame_worker.request(sec)
        if self.player.playbackState() != QMediaPlayer.PlayingState:
            if self._frame_img is not None:
                self._apply_frame_pixmap()
            else:
                self.stack.setCurrentWidget(self.poster_lb)

    def _apply_frame_pixmap(self):
        if self._frame_img is None:
            return
        ph = self.stack.height()
        pw = max(1, self.stack.width())
        pix = QPixmap.fromImage(self._frame_img).scaled(
            pw, ph, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.poster_lb.setPixmap(pix)
        self.poster_lb.setText("")

    def _on_frame(self, img):
        if img is None or not self.is_video or self.view_mode != "video":
            return
        self._frame_img = img
        if self.player.playbackState() == QMediaPlayer.PlayingState:
            return
        self._apply_frame_pixmap()
        self.stack.setCurrentWidget(self.poster_lb)

    def _seek_to(self, ms: int):
        """seek 到指定毫秒；媒体还没加载好时先记下来，加载完成后再补上。"""
        ms = max(0, int(ms))
        self._pending_seek = ms
        if self.player.mediaStatus() in (QMediaPlayer.LoadedMedia, QMediaPlayer.BufferedMedia):
            self.player.setPosition(ms)
            self._pending_seek = None

    def _on_status(self, st):
        if self._pending_seek is not None and st in (QMediaPlayer.LoadedMedia, QMediaPlayer.BufferedMedia):
            ms = self._pending_seek
            self._pending_seek = None
            self.player.setPosition(ms)

    def _on_edit(self):
        a = parse_time(self.ed_a.text())
        b = parse_time(self.ed_b.text())
        if a is None:
            a = self.a
        if b is None:
            b = self.b
        a = max(0.0, min(a, self._range_total))
        b = max(0.0, min(b, self._range_total))
        if b - a < 1.0:
            if a >= self._range_total - 1.0:
                a = max(0.0, self._range_total - 1.0)
            b = min(self._range_total, a + 1.0)
        self.a, self.b = a, b
        self.bar.set_range(a, b)
        self._sync_range_texts()
        self.player.pause()
        if self.is_video:
            self._show_frame(a)
        self._seek_to(int(a * 1000))
        self.slider.setValue(int(a * 1000))
        self.lb_time.setText(f"{fmt_ms(int(a * 1000))} / {fmt_ms(self.player.duration())}")

    def _all(self):
        self.a, self.b = 0.0, self._range_total
        self.bar.set_range(0.0, self._range_total)
        self._sync_range_texts()

    def range_sec(self):
        return float(self.a), float(self.b)

    # ---- 播放
    def stop(self):
        try:
            self.player.stop()
        except Exception:
            pass
        self._frame_mode = False
        self._set_icon("play")

    def _set_icon(self, kind: str):
        self.btn_play.setIcon(glyph_icon(kind, C["accent"], 18))

    def _toggle(self):
        if not self.path:
            return
        state = self.player.playbackState()
        if state == QMediaPlayer.PlayingState:
            self.player.pause()
            if self.is_video:
                self._show_frame(self.player.position() / 1000.0)
            return
        dur = self.player.duration()
        pos = self.player.position()
        a_ms, b_ms = int(self.a * 1000), int(self.b * 1000)
        if b_ms - a_ms >= 1000 and not (a_ms - 100 <= pos < b_ms - 150):
            # 播放位置不在所选区间内（含刚拖到开头之前/结尾之后）→ 从区间起点开始预览
            self._seek_to(a_ms)
        elif dur > 0 and pos >= dur - 150:
            self._seek_to(a_ms if b_ms - a_ms >= 1000 else 0)
        self._frame_mode = False
        self.player.play()

    def _on_state(self, state):
        playing = state == QMediaPlayer.PlayingState
        self._set_icon("pause" if playing else "play")
        if not self.is_video:
            return
        if self.view_mode == "wave":
            self.stack.setCurrentWidget(self.wave)
        elif playing:
            self.stack.setCurrentWidget(self.video_view)
        else:
            self.stack.setCurrentWidget(self.poster_lb)

    def _on_pos(self, ms: int):
        if self._pending_seek is not None and abs(ms - self._pending_seek) < 250:
            self._pending_seek = None
        if not self._dragging:
            self.slider.setValue(int(ms))
        self.wave.set_head(ms / 1000.0)      # 播放时播放头自己在波形上走
        dur = max(self.player.duration(), 0)
        self.lb_time.setText(f"{fmt_ms(ms)} / {fmt_ms(dur)}")
        self.bar.set_pos(ms / 1000.0)
        if ms >= self.b * 1000 and self.player.playbackState() == QMediaPlayer.PlayingState:
            self.player.pause()
            self._seek_to(int(self.a * 1000))
            if self.is_video:
                self._show_frame(self.a)

    def _on_dur(self, ms: int):
        self.slider.setRange(0, max(1, int(ms)))
        self.lb_time.setText(f"{fmt_ms(self.player.position())} / {fmt_ms(ms)}")
        if ms and not self._range_total:
            self._range_total = ms / 1000.0
            self.a, self.b = 0.0, self._range_total
            self.bar.set_total(self._range_total)
            self.bar.set_range(self.a, self.b)
            self._sync_range_texts()

    def _on_err(self, err, msg: str):
        if err == QMediaPlayer.NoError:
            return
        self.lb_hint.setText(f"预览不可用：{msg or '解码失败'}")

    def _seek_start(self):
        self._dragging = True

    def _seek_move(self, v: int):
        self.lb_time.setText(f"{fmt_ms(v)} / {fmt_ms(self.player.duration())}")
        self.bar.set_pos(v / 1000.0)
        if self.is_video:
            self._show_frame(v / 1000.0)
        self.player.setPosition(int(v))

    def _seek_end(self):
        self._dragging = False
        if self.is_video:
            self._show_frame(self.slider.value() / 1000.0)
        self._seek_to(self.slider.value())

    # ---- 点轨道也能跳（QSlider 点槽不走 sliderPressed）
    def eventFilter(self, obj, ev):
        if obj is self.slider:
            if ev.type() == QEvent.MouseButtonPress:
                self._dragging = True
                v = QStyle.sliderValueFromPosition(self.slider.minimum(), self.slider.maximum(),
                                                   int(ev.position().x()), max(1, self.slider.width()))
                self.slider.setValue(v)
                if self.is_video:
                    self._show_frame(v / 1000.0)
                self.player.setPosition(int(v))
            elif ev.type() == QEvent.MouseButtonRelease:
                self._seek_to(int(self.slider.value()))
                self._dragging = False
        return super().eventFilter(obj, ev)

    # ---- 拖拽
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        for u in e.mimeData().urls():
            p = u.toLocalFile()
            if p:
                ext = Path(p).suffix.lower().lstrip(".")
                if ext in VIDEO_EXTS or ext in AUDIO_EXTS:
                    self.set_file(p)
                    break

