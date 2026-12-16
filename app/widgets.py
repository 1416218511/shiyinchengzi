# -*- coding: utf-8 -*-
"""拾音成字 · 基础控件（取自 Qwen3-TTS Studio，去掉与本软件无关的播放器/录音）。"""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt, QPointF, QRectF, QSize, QTimer, Signal
from PySide6.QtGui import (QBrush, QColor, QFont, QIcon, QPainter, QPainterPath, QPen,
                           QPixmap)
from PySide6.QtWidgets import (QComboBox, QFrame, QHBoxLayout, QLabel, QListView,
                               QPushButton, QSizePolicy, QStyle, QStyledItemDelegate,
                               QVBoxLayout, QWidget)

from .theme import C, THEME_SIGNAL


def _poly(points):
    path = QPainterPath()
    path.moveTo(QPointF(*points[0]))
    for p in points[1:]:
        path.lineTo(QPointF(*p))
    return path


def draw_glyph(p: QPainter, kind: str, rect: QRectF, color: QColor):
    """在 24x24 坐标系内绘制线性图标。"""
    p.save()
    p.setRenderHint(QPainter.Antialiasing, True)
    p.translate(rect.x(), rect.y())
    s = rect.width() / 24.0
    p.scale(s, s)
    p.setPen(QPen(color, 1.8, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    p.setBrush(Qt.NoBrush)

    if kind == "play":
        tri = _poly([(7, 5), (19, 12), (7, 19)])
        p.setBrush(QBrush(color))
        p.drawPath(tri)
    elif kind == "pause":
        p.setBrush(QBrush(color))
        p.drawRoundedRect(QRectF(7, 5, 3.4, 14), 1.4, 1.4)
        p.drawRoundedRect(QRectF(13.6, 5, 3.4, 14), 1.4, 1.4)
    elif kind == "stop":
        p.setBrush(QBrush(color))
        p.drawRoundedRect(QRectF(7, 7, 10, 10), 2, 2)
    elif kind == "mic":
        p.drawRoundedRect(QRectF(9, 3, 6, 11), 3, 3)
        path = QPainterPath()
        path.moveTo(QPointF(5.8, 11.2))
        path.lineTo(QPointF(5.8, 11.6))
        path.arcTo(QRectF(5.8, 6.4, 12.4, 12.4), 180, 180)
        path.lineTo(QPointF(18.2, 11.2))
        p.drawPath(path)
        p.drawLine(QPointF(12, 18.8), QPointF(12, 21.2))
        p.drawLine(QPointF(8.6, 21.2), QPointF(15.4, 21.2))
    elif kind == "folder":
        path = QPainterPath()
        path.moveTo(QPointF(3.5, 7.5))
        path.lineTo(QPointF(9.0, 7.5))
        path.lineTo(QPointF(11.0, 9.8))
        path.lineTo(QPointF(20.5, 9.8))
        path.lineTo(QPointF(20.5, 18.5))
        path.lineTo(QPointF(3.5, 18.5))
        path.closeSubpath()
        p.drawPath(path)
        p.drawLine(QPointF(3.5, 7.5), QPointF(3.5, 5.6))
        p.drawLine(QPointF(3.5, 5.6), QPointF(9.0, 5.6))
    elif kind == "save":
        p.drawRoundedRect(QRectF(4.5, 4.5, 15, 15), 2.5, 2.5)
        p.drawLine(QPointF(8, 12.5), QPointF(12, 16.5))
        p.drawLine(QPointF(16, 12.5), QPointF(12, 16.5))
    elif kind == "download":
        p.drawLine(QPointF(12, 4.5), QPointF(12, 15.5))
        p.drawLine(QPointF(7.5, 11), QPointF(12, 15.5))
        p.drawLine(QPointF(16.5, 11), QPointF(12, 15.5))
        p.drawLine(QPointF(4.5, 20), QPointF(19.5, 20))
    elif kind == "trash":
        p.drawRoundedRect(QRectF(5.5, 7.5, 13, 12.5), 2.5, 2.5)
        p.drawLine(QPointF(3.8, 7.5), QPointF(20.2, 7.5))
        p.drawLine(QPointF(9.5, 4.6), QPointF(14.5, 4.6))
        p.drawLine(QPointF(9.8, 11), QPointF(9.8, 16.6))
        p.drawLine(QPointF(14.2, 11), QPointF(14.2, 16.6))
    elif kind == "refresh":
        path = QPainterPath()
        path.arcMoveTo(QRectF(4, 4, 16, 16), 40)
        path.arcTo(QRectF(4, 4, 16, 16), 40, 280)
        p.drawPath(path)
        p.setBrush(QBrush(color))
        p.drawPolygon(_poly([(16.6, 3.2), (19.6, 7.6), (14.9, 8.4)]))
    elif kind == "sparkle":
        p.setBrush(QBrush(color))
        p.setPen(Qt.NoPen)
        star = QPainterPath()
        cx, cy, r, r2 = 12, 11, 7.2, 2.4
        star.moveTo(cx, cy - r)
        star.quadTo(cx + r2 * 0.4, cy - r2 * 0.4, cx + r, cy)
        star.quadTo(cx + r2 * 0.4, cy + r2 * 0.4, cx, cy + r)
        star.quadTo(cx - r2 * 0.4, cy + r2 * 0.4, cx - r, cy)
        star.quadTo(cx - r2 * 0.4, cy - r2 * 0.4, cx, cy - r)
        p.drawPath(star)
        small = QPainterPath()
        small.moveTo(19.4, 15.4)
        small.quadTo(19.8, 17.4, 21.2, 18.2)
        small.quadTo(19.8, 19.0, 19.4, 21.0)
        small.quadTo(19.0, 19.0, 17.6, 18.2)
        small.quadTo(19.0, 17.4, 19.4, 15.4)
        p.drawPath(small)
    elif kind == "info":
        p.drawEllipse(QRectF(4.5, 4.5, 15, 15))
        p.setBrush(QBrush(color))
        p.setPen(Qt.NoPen)
        p.drawEllipse(QRectF(10.9, 7.2, 2.2, 2.2))
        p.setPen(QPen(color, 1.8))
        p.drawLine(QPointF(12, 11.6), QPointF(12, 16.8))
    elif kind == "wave":
        p.setBrush(QBrush(color))
        p.setPen(Qt.NoPen)
        for x, h in ((5, 6), (9, 12), (13, 16), (17, 9)):
            p.drawRoundedRect(QRectF(x, 12 - h / 2, 2.4, h), 1.2, 1.2)
    elif kind == "gear":
        p.drawEllipse(QRectF(8.5, 8.5, 7, 7))
        for i in range(8):
            a = i * math.pi / 4
            p.drawLine(QPointF(12 + 6.4 * math.cos(a), 12 + 6.4 * math.sin(a)),
                       QPointF(12 + 9.2 * math.cos(a), 12 + 9.2 * math.sin(a)))
    elif kind == "cube":
        p.drawPath(_poly([(12, 3.6), (19.4, 7.6), (19.4, 15.6), (12, 19.6),
                             (4.6, 15.6), (4.6, 7.6)]))
        p.drawLine(QPointF(12, 3.6), QPointF(12, 11.6))
        p.drawLine(QPointF(12, 11.6), QPointF(19.4, 7.6))
        p.drawLine(QPointF(12, 11.6), QPointF(4.6, 7.6))
    elif kind == "wand":
        p.drawLine(QPointF(4.6, 19.4), QPointF(13.4, 10.6))
        p.setBrush(QBrush(color))
        p.setPen(Qt.NoPen)
        p.drawPath(_poly([(17.4, 4.2), (18.4, 7.0), (21.2, 8.0), (18.4, 9.0),
                             (17.4, 11.8), (16.4, 9.0), (13.6, 8.0), (16.4, 7.0)]))
    elif kind == "checkCircle":
        p.drawEllipse(QRectF(3.6, 3.6, 16.8, 16.8))
        p.drawLine(QPointF(7.6, 12.2), QPointF(10.8, 15.4))
        p.drawLine(QPointF(10.8, 15.4), QPointF(16.6, 8.6))
    elif kind == "edit":
        p.drawLine(QPointF(4.4, 18.6), QPointF(6.0, 13.9))
        p.drawLine(QPointF(6.0, 13.9), QPointF(14.4, 5.5))
        p.drawLine(QPointF(14.4, 5.5), QPointF(18.5, 9.6))
        p.drawLine(QPointF(18.5, 9.6), QPointF(10.1, 18.0))
        p.drawLine(QPointF(10.1, 18.0), QPointF(4.4, 18.6))
    elif kind == "plus":
        p.drawLine(QPointF(12, 5.2), QPointF(12, 18.8))
        p.drawLine(QPointF(5.2, 12), QPointF(18.8, 12))
    elif kind == "search":
        p.drawEllipse(QRectF(5.2, 5.2, 11.2, 11.2))
        p.drawLine(QPointF(16.0, 16.0), QPointF(19.8, 19.8))
    elif kind == "caption":
        p.drawRoundedRect(QRectF(3.6, 6.2, 16.8, 11.6), 2.4, 2.4)
        p.drawLine(QPointF(6.6, 10.0), QPointF(15.2, 10.0))
        p.drawLine(QPointF(6.6, 13.4), QPointF(12.6, 13.4))
    elif kind == "align":          # 时间轴：一条轴 + 三个刻度
        p.drawLine(QPointF(3.8, 12.0), QPointF(20.2, 12.0))
        p.drawLine(QPointF(7.2, 8.6), QPointF(7.2, 15.4))
        p.drawLine(QPointF(12.0, 6.2), QPointF(12.0, 17.8))
        p.drawLine(QPointF(16.8, 8.6), QPointF(16.8, 15.4))
    p.restore()


def glyph_icon(kind: str, color: str = "#E8EDF4", size: int = 18) -> QIcon:
    dpr = 2
    pm = QPixmap(size * dpr, size * dpr)
    pm.fill(Qt.transparent)
    painter = QPainter(pm)
    draw_glyph(painter, kind, QRectF(0, 0, size * dpr, size * dpr), QColor(color))
    painter.end()
    pm.setDevicePixelRatio(dpr)
    return QIcon(pm)


ASSETS_DIR = Path(__file__).resolve().parent / "assets"
_LOGO_CACHE: dict = {}
_LOGO_MASK = None



class Card(QFrame):
    def __init__(self, parent=None, margins=(18, 16, 18, 16), spacing=12):
        super().__init__(parent)
        self.setObjectName("card")
        self.box = QVBoxLayout(self)
        self.box.setContentsMargins(*margins)
        self.box.setSpacing(spacing)


class Panel(QFrame):
    def __init__(self, parent=None, margins=(14, 12, 14, 12), spacing=10):
        super().__init__(parent)
        self.setObjectName("panel")
        self.box = QVBoxLayout(self)
        self.box.setContentsMargins(*margins)
        self.box.setSpacing(spacing)


def label(text: str, kind: str = "label", parent=None) -> QLabel:
    lb = QLabel(text, parent)
    lb.setObjectName(kind)
    return lb


def icon_button(kind: str, color: str = C["text"], size: int = 18, tip: str = "") -> QPushButton:
    b = QPushButton()
    b.setObjectName("iconBtn")
    b.setIcon(glyph_icon(kind, color, size))
    b.setIconSize(QSize(size, size))
    b.setFixedSize(38, 38)
    b.setCursor(Qt.PointingHandCursor)
    if tip:
        b.setToolTip(tip)
    return b


class Chip(QPushButton):
    def __init__(self, text: str, parent=None):
        super().__init__(text, parent)
        self.setObjectName("chip")
        self.setCursor(Qt.PointingHandCursor)


class ComboDelegate(QStyledItemDelegate):
    """下拉菜单项自绘：统一行高、左右留白、圆角选中块，去掉系统默认的方框描边。"""

    ROW_H = 34

    def sizeHint(self, option, index):
        return QSize(super().sizeHint(option, index).width(), self.ROW_H)

    def paint(self, painter, option, index):
        text = str(index.data(Qt.DisplayRole) or "")
        rect = option.rect.adjusted(6, 2, -6, -2)
        selected = bool(option.state & QStyle.State_Selected)
        hover = bool(option.state & QStyle.State_MouseOver)
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing, True)
        if selected or hover:
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(C["select_bg"] if selected else C["chip_hover"]))
            painter.drawRoundedRect(QRectF(rect), 6, 6)
        color = C["text"] if (selected or hover) else C["sub"]
        painter.setPen(QColor(color))
        painter.setFont(QFont(option.font))
        inner = rect.adjusted(12, 0, -8, 0)
        elided = painter.fontMetrics().elidedText(text, Qt.ElideRight, inner.width())
        painter.drawText(inner, Qt.AlignLeft | Qt.AlignVCenter, elided)
        painter.restore()


class Combo(QComboBox):
    """统一下拉框：弹层走自绘列表，避免白色外框、贴边文字与选中方框。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        view = QListView(self)
        view.setObjectName("comboList")
        view.setFrameShape(QFrame.NoFrame)
        view.setUniformItemSizes(True)
        view.setSpacing(0)
        view.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        view.setItemDelegate(ComboDelegate(view))
        self.setView(view)
        self.setMaxVisibleItems(9)
        self.setCursor(Qt.PointingHandCursor)

    def showPopup(self):
        super().showPopup()
        host = self.view().window()
        if host is not self:
            host.setFrameShape(QFrame.NoFrame)
            host.setAutoFillBackground(False)



class Toast(QFrame):
    """窗口内的轻提示。"""
    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.setObjectName("toast")
        self._apply_style()
        THEME_SIGNAL.changed.connect(lambda _m: self._apply_style())
        self.lay = QHBoxLayout(self)
        self.lay.setContentsMargins(14, 9, 14, 9)
        self.lb = QLabel("")
        self.lay.addWidget(self.lb)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.hide)
        self.hide()

    def _apply_style(self):
        self.setStyleSheet(f"""
            QFrame#toast {{
                background: {C['card']}; border: 1px solid {C['line2']};
                border-radius: 10px;
            }}
            QLabel {{ color: {C['text']}; font-size: 12.5px; background: transparent; }}
        """)

    def show_text(self, text: str, ms: int = 2600):
        p = self.parentWidget()
        if p is None:
            return
        self.lb.setText(text)
        self.adjustSize()
        x = int((p.width() - self.width()) / 2)
        y = int(p.height() - self.height() - 56)
        self.move(x, y)
        self.show()
        self.raise_()
        self._timer.start(ms)


# ------------------------------------------------------------------ 音频卡片

