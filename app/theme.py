# -*- coding: utf-8 -*-
"""Qwen3-TTS Studio 视觉主题：深色 / 明亮双主题，低饱和底色 + 青蓝强调色。"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, Signal

ASSETS = Path(__file__).resolve().parent / "assets"

DARK = {
    "bg": "#0A0D11",
    "sidebar": "#0E1216",
    "card": "#141A21",
    "panel": "#11161C",
    "panel2": "#1A212A",
    "line": "#232B36",
    "line2": "#2E3846",
    # ---- 边界分层（浅色用来补"白卡看不出边"的问题；深色保持原样）
    "card_line": "#232B36",      # 一级卡描边
    "sub_bg": "#11161C",         # 卡内子卡底（深色下与 panel 相同）
    "sub_line": "#232B36",       # 子卡描边
    "head_rule": "#232B36",      # 卡头条分隔线
    "card_shadow": None,         # (模糊, Y偏移, 颜色, 透明度)；深色不投影，否则发灰
    "text": "#E8EDF4",
    "sub": "#8D97A6",
    "sub2": "#66707F",
    "accent": "#2ED3B7",
    "accent2": "#34B7F1",
    "accent_dim": "#123F3A",
    "on_accent": "#04120F",
    "warn": "#F5A524",
    "danger": "#F2605C",
    "nav_hover": "#151B22",
    "nav_active": "#17202A",
    "chip": "#1A222B",
    "chip_hover": "#1E2830",
    "wave_bg": "#0E1319",
    "wave_base": "#33404F",
    "icon": "#E8EDF4",
    "icon_sub": "#8D97A6",
    "input_bg": "#11161C",
    "focus": "#2E7D6F",
    "select_bg": "#1E5B52",
    "grad1": "#3BE3C4",
    "grad2": "#21AFE0",
    "grad1_hover": "#57EDD2",
    "grad2_hover": "#3FBEEA",
    "grad1_down": "#2FCDB0",
    "grad2_down": "#1997C4",
    "disabled_bg": "#1B2A2C",
    "disabled_fg": "#5E6D71",
    "disabled_line": "#233A3B",
    "scroll_handle": "#2A3340",
    "scroll_handle_hover": "#3A4757",
    "warn_bg": "#2A1E22",
    "warn_line": "#4A2A30",
    "warn_fg": "#FF9AA0",
    "rec_active_bg": "#4A2129",
    "rec_active_line": "#8A3742",
    "badge_bg": "#0E2A26",
    "badge_line": "#1E5B52",
    # 视频类型标签专用（紫），与音频的青做色相区分
    "badge2_bg": "#241E3D",
    "badge2_line": "#4A3F78",
    "badge2_fg": "#A18BFF",
}

LIGHT = {
    "bg": "#EDF1F7",
    "sidebar": "#FFFFFF",
    "card": "#FFFFFF",
    "panel": "#F2F5FA",
    "panel2": "#E9EEF6",
    "line": "#E1E6EF",
    "line2": "#D2D9E5",
    # ---- 边界分层：白卡在 #EDF1F7 的页底上才浮得起来，
    #      卡内子卡改用浅灰，避免"白套白"糊成一片
    "card_line": "#D8E0EC",
    "sub_bg": "#F5F8FC",
    "sub_line": "#E0E6F1",
    "head_rule": "#E2E8F2",
    # 投影实测不可用：QGraphicsDropShadowEffect 会把卡片子树先渲染成位图，
    # 卡内每行文字都会出现错位重影（深浅两套都糊）。边界感改由底色分层 + 描边承担。
    "card_shadow": None,
    "text": "#1B2430",
    "sub": "#5D6A7A",
    "sub2": "#8D97A6",
    "accent": "#0FA98F",
    "accent2": "#1C8FD6",
    "accent_dim": "#DDF3ED",
    "on_accent": "#FFFFFF",
    "warn": "#B8720A",
    "danger": "#D8433F",
    "nav_hover": "#F1F5FA",
    "nav_active": "#EAF6F2",
    "chip": "#EEF2F8",
    "chip_hover": "#E3EAF4",
    "wave_bg": "#EFF3F9",
    "wave_base": "#C4CEDC",
    "icon": "#1B2430",
    "icon_sub": "#5D6A7A",
    "input_bg": "#FFFFFF",
    "focus": "#7FD8C6",
    "select_bg": "#BFEDE4",
    "grad1": "#16B79E",
    "grad2": "#1B8FD2",
    "grad1_hover": "#25C9AF",
    "grad2_hover": "#2EA1E2",
    "grad1_down": "#0F9C87",
    "grad2_down": "#157FBA",
    "disabled_bg": "#EDF1F7",
    "disabled_fg": "#A7B1BF",
    "disabled_line": "#DDE4EE",
    "scroll_handle": "#C9D2DE",
    "scroll_handle_hover": "#B3BFCF",
    "warn_bg": "#FFF4E6",
    "warn_line": "#F0CFA0",
    "warn_fg": "#A35C06",
    "rec_active_bg": "#FDE7E8",
    "rec_active_line": "#E9AEB2",
    "badge_bg": "#E7F7F3",
    "badge_line": "#A9DFD4",
    # 视频类型标签专用（紫），与音频的青做色相区分
    "badge2_bg": "#EEEBFB",
    "badge2_line": "#CFC7F0",
    "badge2_fg": "#5B4BC4",
}

C = dict(DARK)
MODE = "dark"


class _ThemeSignal(QObject):
    changed = Signal(str)


THEME_SIGNAL = _ThemeSignal()


def is_light() -> bool:
    return MODE == "light"


def set_mode(mode: str):
    """切换调色板并通知所有已存在控件重绘。"""
    global MODE
    MODE = "light" if mode == "light" else "dark"
    C.clear()
    C.update(LIGHT if MODE == "light" else DARK)
    THEME_SIGNAL.changed.emit(MODE)


def _a(name: str) -> str:
    return (ASSETS / name).as_posix()


def build_qss() -> str:
    """按当前调色板生成样式表。"""
    from .i18n import font_family
    family = font_family()
    return f"""
* {{
    font-family: "{family}", "Microsoft YaHei UI", "Segoe UI";
    font-size: 13px;
    color: {C['text']};
    outline: none;
}}

QWidget#root {{ background: {C['bg']}; }}
QWidget#sidebar {{ background: {C['sidebar']}; border-right: 1px solid {C['line']}; }}
QWidget#mainArea {{ background: {C['bg']}; }}

QFrame#card {{
    background: {C['card']};
    border: 1px solid {C['card_line']};
    border-radius: 14px;
}}
QFrame#panel {{
    background: {C['panel']};
    border: 1px solid {C['line']};
    border-radius: 11px;
}}
QFrame#divider {{ background: {C['line']}; border: none; max-height: 1px; min-height: 1px; }}
QFrame#segbar {{
    background: {C['panel']}; border: 1px solid {C['line']}; border-radius: 11px;
}}

QLabel#brandTitle {{ font-size: 18px; font-weight: 700; }}
QLabel#brandSub {{ font-size: 12px; color: {C['sub2']}; }}
QLabel#h1 {{ font-size: 23px; font-weight: 700; }}
QLabel#hint {{ color: {C['sub']}; font-size: 12px; }}
QLabel#label {{ color: {C['sub']}; font-size: 12px; }}
QLabel#tiny {{ color: {C['sub2']}; font-size: 11px; }}
QLabel#sub {{ color: {C['sub']}; font-size: 12px; }}
QLabel#strong {{ font-size: 14px; font-weight: 700; }}
QLabel#statValue {{ font-size: 19px; font-weight: 700; color: {C['text']}; }}
QLabel#pill {{
    background: {C['panel2']}; color: {C['sub']};
    border: 1px solid {C['line']};
    border-radius: 9px; padding: 3px 9px; font-size: 11px;
}}
QLabel#pillAccent {{
    background: {C['badge_bg']}; color: {C['accent']};
    border: 1px solid {C['badge_line']}; border-radius: 9px; padding: 3px 9px; font-size: 11px;
}}
QLabel#pillAccent2 {{
    background: {C['badge2_bg']}; color: {C['badge2_fg']};
    border: 1px solid {C['badge2_line']}; border-radius: 9px; padding: 3px 9px; font-size: 11px;
}}
QLabel#recTitle {{ font-size: 12.5px; font-weight: 600; }}
QLabel#recMeta {{ color: {C['sub2']}; font-size: 10.5px; }}
QLabel#recTag {{
    color: {C['sub']}; border: 1px solid {C['line2']};
    border-radius: 8px; padding: 2px 7px; font-size: 10px;
}}
QPlainTextEdit#recordText {{
    background: {C['panel2']}; border: 1px solid {C['line']};
    border-radius: 8px; padding: 8px; color: {C['text']}; font-size: 12px;
}}
QLabel#aboutName {{ font-size: 20px; font-weight: 700; }}
QLabel#aboutSub {{ color: {C['sub']}; font-size: 11.5px; }}
QLabel#bodyText {{ color: {C['sub']}; font-size: 12.5px; }}
QLabel#kvValue {{ font-size: 13px; }}
QLabel#kvKey {{ color: {C['sub2']}; font-size: 12px; }}
QLabel#aboutNote {{ color: {C['sub2']}; font-size: 11px; }}
QLabel#modelTitle {{ font-size: 13px; font-weight: 700; }}
QLabel#modelDesc {{ color: {C['sub']}; font-size: 11.5px; }}
QLabel#modelMeta {{ color: {C['sub2']}; font-size: 10.5px; }}
QLabel#statusDot {{ font-size: 13px; }}
QLabel#statusText {{ color: {C['sub']}; font-size: 12px; }}
QLabel#gpuName {{ color: {C['sub']}; font-size: 11px; }}
QLabel#voiceName {{ font-size: 14px; font-weight: 700; color: {C['text']}; }}
QLabel#voiceDesc {{ font-size: 11.5px; color: {C['sub2']}; }}
QLabel#voiceTag {{
    background: {C['chip']}; color: {C['sub']};
    border-radius: 8px; padding: 2px 8px; font-size: 10.5px;
}}

QPushButton#primary {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                stop:0 {C['grad1']}, stop:1 {C['grad2']});
    color: {C['on_accent']};
    border: none;
    border-radius: 10px;
    padding: 11px 22px;
    font-size: 14px;
    font-weight: 700;
}}
QPushButton#primary:hover {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                stop:0 {C['grad1_hover']}, stop:1 {C['grad2_hover']});
}}
QPushButton#primary:pressed {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                stop:0 {C['grad1_down']}, stop:1 {C['grad2_down']});
}}
QPushButton#primary:disabled {{
    background: {C['disabled_bg']}; color: {C['disabled_fg']};
    border: 1px solid {C['disabled_line']};
}}

QPushButton#ghost {{
    background: {C['panel2']};
    border: 1px solid {C['line2']};
    border-radius: 9px;
    padding: 8px 14px;
    color: {C['text']};
}}
QPushButton#ghost:hover {{ background: {C['chip_hover']}; border-color: {C['line2']}; }}
QPushButton#ghost:disabled {{ color: {C['sub2']}; border-color: {C['line']}; background: {C['panel']}; }}

QPushButton#ghostFlat {{
    background: {C['panel2']};
    border: 1px solid {C['line2']};
    border-radius: 8px;
    padding: 3px 12px;
    color: {C['text']};
    font-size: 12.5px;
}}
QPushButton#ghostFlat:hover {{ background: {C['chip_hover']}; border-color: {C['line2']}; }}
QPushButton#ghostFlat:disabled {{ color: {C['sub2']}; border-color: {C['line']}; background: {C['panel']}; }}

QPushButton#chip {{
    background: {C['chip']};
    border: 1px solid {C['line']};
    border-radius: 13px;
    padding: 5px 12px;
    font-size: 12px;
    color: {C['sub']};
}}
QPushButton#chip:hover {{ color: {C['text']}; border-color: {C['line2']}; background: {C['chip_hover']}; }}
QPushButton#chip:pressed {{ background: {C['accent_dim']}; color: {C['accent']}; }}

QPushButton#seg {{
    background: transparent; border: 1px solid transparent;
    border-radius: 8px; padding: 7px 18px;
    color: {C['sub']}; font-size: 12.5px;
}}
QPushButton#seg:hover {{ color: {C['text']}; }}
QPushButton#seg:checked {{
    background: {C['card']}; color: {C['accent']};
    border: 1px solid {C['line2']}; font-weight: 600;
}}

QPushButton#segMini {{
    background: transparent; border: 1px solid {C['line']};
    border-radius: 6px; padding: 2px 6px;
    color: {C['sub2']}; font-size: 11px;
}}
QPushButton#segMini:hover {{ color: {C['text']}; border-color: {C['line2']}; }}
QPushButton#segMini:checked {{
    background: {C['select_bg']}; color: {C['accent']};
    border: 1px solid {C['accent_dim']}; font-weight: 600;
}}

QPushButton#nav {{
    background: transparent;
    border: none;
    border-left: 3px solid transparent;
    border-radius: 8px;
    text-align: left;
    padding: 9px 12px;
    color: {C['sub']};
    font-size: 14px;
    font-weight: 500;
}}
QPushButton#nav:hover {{ background: {C['nav_hover']}; color: {C['text']}; }}
QPushButton#nav:checked {{
    background: {C['nav_active']};
    color: {C['text']};
    border-left: 3px solid {C['accent']};
    font-weight: 600;
}}

QPushButton#link {{
    background: transparent; border: none; color: {C['accent']};
    font-size: 12px; padding: 2px 4px;
}}
QPushButton#link:hover {{ color: {C['accent2']}; }}

QPushButton#iconBtn {{
    background: {C['panel2']};
    border: 1px solid {C['line']};
    border-radius: 18px;
    min-width: 36px; max-width: 36px;
    min-height: 36px; max-height: 36px;
}}
QPushButton#iconBtn:hover {{ background: {C['chip_hover']}; border-color: {C['line2']}; }}

QPushButton#record {{
    background: {C['warn_bg']};
    border: 1px solid {C['warn_line']};
    border-radius: 9px;
    padding: 8px 14px;
    color: {C['warn_fg']};
}}
QPushButton#record:hover {{ background: {C['warn_bg']}; }}
QPushButton#record:checked {{
    background: {C['rec_active_bg']}; border-color: {C['rec_active_line']}; color: {C['danger']};
}}

QPushButton#iconMini {{
    background: transparent; border: 1px solid transparent; border-radius: 6px;
    min-width: 22px; max-width: 22px; min-height: 22px; max-height: 22px;
}}
QPushButton#iconMini:hover {{ background: {C['chip_hover']}; border-color: {C['line2']}; }}

QPushButton#ghostDashed {{
    background: transparent; border: 1px dashed {C['line2']}; border-radius: 10px;
    color: {C['sub']}; font-size: 12.5px;
}}
QPushButton#ghostDashed:hover {{ color: {C['accent']}; border-color: {C['accent']};
    background: {C['accent_dim']}; }}

QPlainTextEdit#text, QTextEdit#text {{
    background: {C['input_bg']};
    border: 1px solid {C['line']};
    border-radius: 10px;
    padding: 8px;
    selection-background-color: {C['select_bg']};
    font-size: 13.5px;
}}
QPlainTextEdit#text:focus, QTextEdit#text:focus {{ border: 1px solid {C['focus']}; }}

QPlainTextEdit#textArea {{
    background: {C['input_bg']};
    border: 1px solid {C['line']};
    border-radius: 10px;
    padding: 8px 10px;
    selection-background-color: {C['select_bg']};
    font-size: 13.5px;
}}
QPlainTextEdit#textArea:focus {{ border: 1px solid {C['focus']}; }}

QLineEdit {{
    background: {C['input_bg']};
    border: 1px solid {C['line']};
    border-radius: 9px;
    padding: 9px 12px;
    selection-background-color: {C['select_bg']};
}}
QLineEdit:focus {{ border: 1px solid {C['focus']}; }}
QLineEdit#entry {{ padding: 6px 10px; font-size: 12px; }}

QComboBox {{
    background: {C['input_bg']};
    border: 1px solid {C['line']};
    border-radius: 9px;
    padding: 8px 12px;
    min-height: 20px;
}}
QComboBox:hover {{ border-color: {C['line2']}; }}
QComboBox:focus {{ border: 1px solid {C['focus']}; }}
QComboBox:disabled {{
    color: {C['sub2']};
    background: {C['panel']};
    border-color: {C['line']};
}}
QComboBox:disabled::down-arrow {{ image: none; width: 0px; height: 0px; }}
QComboBox:disabled::drop-down {{ width: 0px; }}
QLabel#readonlyField {{
    background: {C['panel']};
    color: {C['sub']};
    border: 1px solid {C['line']};
    border-radius: 9px;
    padding: 8px 12px;
    font-size: 12px;
}}
QComboBox::drop-down {{ border: none; width: 26px; }}
QComboBox::down-arrow {{
    image: url({_a('chevron.svg')});
    width: 11px; height: 11px;
}}
QComboBox QAbstractItemView {{
    background: {C['card']};
    border: 1px solid {C['line2']};
    border-radius: 8px;
    padding: 4px;
    outline: 0;
}}
QListView#comboList {{
    background: {C['card']};
    border: 1px solid {C['line2']};
    border-radius: 8px;
    padding: 0px;
    margin: 0px;
    outline: 0;
}}

QCheckBox {{ color: {C['sub']}; font-size: 12.5px; spacing: 8px; }}
QCheckBox::indicator {{
    width: 17px; height: 17px; border-radius: 5px;
    background: {C['panel2']}; border: 1px solid {C['line2']};
}}
QCheckBox::indicator:checked {{
    background: {C['accent']}; border: 1px solid {C['accent']};
    image: url({_a('check.svg')});
}}

QSlider::groove:horizontal {{
    height: 4px; background: {C['panel2']}; border-radius: 2px;
}}
QSlider::sub-page:horizontal {{ background: {C['accent']}; border-radius: 2px; }}
QSlider::handle:horizontal {{
    width: 14px; height: 14px; margin: -6px 0;
    border-radius: 7px; background: {C['text']};
}}
QSlider::handle:horizontal:hover {{ background: {C['text']}; }}

QProgressBar {{
    background: {C['panel2']}; border: none; border-radius: 3px;
    max-height: 6px; min-height: 6px;
    text-align: center; color: transparent;
}}
QProgressBar::chunk {{
    border-radius: 3px;
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {C['accent']}, stop:1 {C['accent2']});
}}

QScrollArea {{ background: transparent; border: none; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {C['scroll_handle']}; border-radius: 4px; min-height: 30px; }}
QScrollBar::handle:vertical:hover {{ background: {C['scroll_handle_hover']}; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: transparent; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; }}
QScrollBar::handle:horizontal {{ background: {C['scroll_handle']}; border-radius: 4px; min-width: 30px; }}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0; }}

QToolTip {{
    background: {C['card']}; color: {C['text']};
    border: 1px solid {C['line2']}; border-radius: 6px; padding: 5px 8px;
}}

QMessageBox {{ background: {C['card']}; }}
QMessageBox QLabel {{ color: {C['text']}; font-size: 13px; }}
QMessageBox QPushButton {{
    background: {C['panel2']}; color: {C['text']};
    border: 1px solid {C['line2']}; border-radius: 9px;
    padding: 7px 20px; min-width: 68px;
}}
QMessageBox QPushButton:hover {{ background: {C['chip_hover']}; }}
QMessageBox QPushButton:default {{
    background: {C['accent']}; color: {C['on_accent']}; border: 1px solid {C['accent']};
    font-weight: 600;
}}
"""


def build_palette():
    """按当前主题生成调色板，供未被 QSS 覆盖的原生部件（下拉弹层、菜单、窗口框）使用。"""
    from PySide6.QtGui import QColor, QPalette

    p = QPalette()
    p.setColor(QPalette.Window, QColor(C["bg"]))
    p.setColor(QPalette.WindowText, QColor(C["text"]))
    p.setColor(QPalette.Base, QColor(C["input_bg"]))
    p.setColor(QPalette.AlternateBase, QColor(C["card"]))
    p.setColor(QPalette.Text, QColor(C["text"]))
    p.setColor(QPalette.Button, QColor(C["panel2"]))
    p.setColor(QPalette.ButtonText, QColor(C["text"]))
    p.setColor(QPalette.Highlight, QColor(C["select_bg"]))
    p.setColor(QPalette.HighlightedText, QColor(C["text"]))
    p.setColor(QPalette.BrightText, QColor(C["accent"]))
    p.setColor(QPalette.ToolTipBase, QColor(C["card"]))
    p.setColor(QPalette.ToolTipText, QColor(C["text"]))
    p.setColor(QPalette.PlaceholderText, QColor(C["sub2"]))
    p.setColor(QPalette.Mid, QColor(C["line2"]))
    p.setColor(QPalette.Midlight, QColor(C["line2"]))
    p.setColor(QPalette.Light, QColor(C["card"]))
    p.setColor(QPalette.Dark, QColor(C["line"]))
    p.setColor(QPalette.Shadow, QColor(C["bg"]))
    return p


def apply_theme(app):
    from PySide6.QtGui import QFont
    app.setStyle("Fusion")
    app.setFont(QFont("Microsoft YaHei UI", 10))
    app.setPalette(build_palette())
    app.setStyleSheet(build_qss())


def reapply(app):
    app.setPalette(build_palette())
    app.setStyleSheet(build_qss())
    THEME_SIGNAL.changed.emit(MODE)

