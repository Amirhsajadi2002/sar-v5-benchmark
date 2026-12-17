"""
theme_qss.py -- Commercial-grade Dark Slate & Crisp Light QSS themes
for SAR Navigation Studio Pro (PySide6 / Qt 6).
"""
from __future__ import annotations

PALETTES = {
    "dark": {
        "bg": "#0B1120",
        "surface": "#111827",
        "surface2": "#1E293B",
        "surface3": "#273549",
        "border": "#2D3B52",
        "border_hi": "#475569",
        "fg": "#F1F5F9",
        "fg_soft": "#CBD5E1",
        "muted": "#94A3B8",
        "accent": "#38BDF8",
        "accent_bg": "#0C4A6E",
        "accent_hover": "#0EA5E9",
        "ok": "#10B981",
        "ok_bg": "#064E3B",
        "warn": "#F59E0B",
        "danger": "#F43F5E",
        "danger_bg": "#4C0519",
        "purple": "#A855F7",
        "teal": "#14B8A6",
        "blue": "#3B82F6",
        "card_bg": "#151F32",
        "guide_bg": "#132238",
        "guide_border": "#1D4ED8",
        "plot_card_bg": "#FFFFFF",
        "input_bg": "#0F172A",
        "sel_bg": "#1D4ED8",
        "sel_fg": "#FFFFFF",
    },
    "light": {
        "bg": "#F1F5F9",
        "surface": "#FFFFFF",
        "surface2": "#F8FAFC",
        "surface3": "#E2E8F0",
        "border": "#CBD5E1",
        "border_hi": "#94A3B8",
        "fg": "#0F172A",
        "fg_soft": "#334155",
        "muted": "#64748B",
        "accent": "#0284C7",
        "accent_bg": "#E0F2FE",
        "accent_hover": "#0369A1",
        "ok": "#059669",
        "ok_bg": "#D1FAE5",
        "warn": "#D97706",
        "danger": "#E11D48",
        "danger_bg": "#FFE4E6",
        "purple": "#7C3AED",
        "teal": "#0D9488",
        "blue": "#2563EB",
        "card_bg": "#FFFFFF",
        "guide_bg": "#EFF6FF",
        "guide_border": "#93C5FD",
        "plot_card_bg": "#FFFFFF",
        "input_bg": "#FFFFFF",
        "sel_bg": "#0284C7",
        "sel_fg": "#FFFFFF",
    },
}


def build_qss(theme: str = "dark", lang: str = "en") -> str:
    """Build complete Qt Style Sheet for the requested theme and language."""
    p = PALETTES[theme]
    # Native crisp font stack: Vazirmatn / Segoe UI / Tahoma on Windows, Noto Sans Arabic on Linux
    if lang == "fa":
        font_family = '"Vazirmatn", "Noto Sans Arabic", "Segoe UI", "Tahoma", sans-serif'
        base_pt = 10
    else:
        font_family = '"Segoe UI", "Inter", "Noto Sans", "DejaVu Sans", sans-serif'
        base_pt = 9

    return f"""
/* ==================== GLOBAL ==================== */
QMainWindow, QWidget {{
    background-color: {p['bg']};
    color: {p['fg']};
    font-family: {font_family};
    font-size: {base_pt}pt;
}}

QLabel {{
    background: transparent;
    color: {p['fg']};
}}

QLabel[role="muted"] {{
    color: {p['muted']};
    font-size: {base_pt - 1}pt;
}}

QLabel[role="section"] {{
    color: {p['muted']};
    font-size: 8pt;
    font-weight: 700;
    letter-spacing: 0.6px;
    padding: 8px 10px 3px 10px;
}}

/* ==================== TOP COMMAND BAR ==================== */
QFrame#TopBar {{
    background-color: {p['surface']};
    border-bottom: 1px solid {p['border']};
}}

/* ==================== SIDEBAR ==================== */
QFrame#Sidebar {{
    background-color: {p['surface']};
    border-right: 1px solid {p['border']};
}}

QPushButton[role="nav"] {{
    background-color: transparent;
    color: {p['fg_soft']};
    border: 1px solid transparent;
    border-radius: 7px;
    padding: 6px 10px;
    text-align: {"right" if lang == "fa" else "left"};
    font-weight: 500;
}}

QPushButton[role="nav"]:hover {{
    background-color: {p['surface2']};
    color: {p['fg']};
}}

QPushButton[role="nav"][active="true"] {{
    background-color: {p['accent_bg']};
    color: {p['fg']};
    border: 1px solid {p['accent']};
    font-weight: 700;
}}

/* ==================== KPI STRIP ==================== */
QFrame#KpiStrip {{
    background-color: {p['bg']};
}}

QFrame[role="kpi_card"] {{
    background-color: {p['card_bg']};
    border: 1px solid {p['border']};
    border-radius: 8px;
}}

/* ==================== GUIDE BANNER ==================== */
QFrame#GuideCard {{
    background-color: {p['guide_bg']};
    border: 1px solid {p['guide_border']};
    border-radius: 8px;
}}

/* ==================== PLOT CARD & VIEW TOOLBAR ==================== */
QFrame#PlotCard {{
    background-color: {p['plot_card_bg']};
    border: 1px solid {p['border']};
    border-radius: 10px;
}}

QFrame[role="view_bar"] {{
    background-color: {p['surface2']};
    border-bottom: 1px solid {p['border']};
    border-top-left-radius: 9px;
    border-top-right-radius: 9px;
}}

/* ==================== INSPECTOR PANEL ==================== */
QFrame#Inspector {{
    background-color: {p['surface']};
    border-left: 1px solid {p['border']};
}}

QFrame[role="card"] {{
    background-color: {p['card_bg']};
    border: 1px solid {p['border']};
    border-radius: 8px;
}}

QFrame#ParamGuideCard {{
    background-color: {p['guide_bg']};
    border: 1px solid {p['guide_border']};
    border-radius: 8px;
}}

/* ==================== BUTTONS ==================== */
QPushButton {{
    background-color: {p['surface2']};
    color: {p['fg']};
    border: 1px solid {p['border']};
    border-radius: 6px;
    padding: 5px 11px;
    font-weight: 600;
}}

QPushButton:hover {{
    background-color: {p['surface3']};
    border-color: {p['border_hi']};
}}

QPushButton:pressed {{
    background-color: {p['accent_bg']};
}}

QPushButton:disabled {{
    color: {p['muted']};
    background-color: {p['surface']};
    border-color: {p['border']};
}}

QPushButton[role="primary"] {{
    background-color: {p['accent']};
    color: #0B1120;
    border: 1px solid {p['accent']};
    font-weight: 700;
}}

QPushButton[role="primary"]:hover {{
    background-color: {p['accent_hover']};
}}

QPushButton[role="danger"] {{
    background-color: {p['danger']};
    color: #FFFFFF;
    border: 1px solid {p['danger']};
    font-weight: 700;
}}

QPushButton[role="eskf_on"] {{
    background-color: {p['ok']};
    color: #06281E;
    border: 1px solid {p['ok']};
    font-weight: 700;
    border-radius: 6px;
    padding: 5px 12px;
}}

QPushButton[role="ekf_on"] {{
    background-color: {p['accent']};
    color: #0B1120;
    border: 1px solid {p['accent']};
    font-weight: 700;
    border-radius: 6px;
    padding: 5px 12px;
}}

QPushButton[role="seg"] {{
    background-color: {p['surface2']};
    color: {p['fg_soft']};
    border: 1px solid {p['border']};
    border-radius: 6px;
    padding: 5px 10px;
    font-weight: 600;
}}

QPushButton[role="seg"][active="true"] {{
    background-color: {p['accent']};
    color: #0B1120;
    border: 1px solid {p['accent']};
    font-weight: 700;
}}

QPushButton[role="cat_pill"] {{
    background-color: {p['surface2']};
    color: {p['fg_soft']};
    border: 1px solid {p['border']};
    border-radius: 5px;
    padding: 4px 6px;
    font-size: 8.5pt;
    font-weight: 600;
}}

QPushButton[role="cat_pill"]:checked {{
    background-color: {p['accent']};
    color: #0B1120;
    border-color: {p['accent']};
    font-weight: 700;
}}

/* ==================== COMBOBOX (EXPLICIT CONTRAST - NEVER WHITE-ON-WHITE) ==================== */
QComboBox {{
    background-color: {p['input_bg']};
    color: {p['fg']};
    border: 1px solid {p['border_hi']};
    border-radius: 6px;
    padding: 4px 24px 4px 9px;
    min-height: 24px;
    font-weight: 600;
}}

QComboBox:hover {{
    border-color: {p['accent']};
}}

QComboBox::drop-down {{
    subcontrol-origin: padding;
    subcontrol-position: top right;
    width: 22px;
    border-left: 1px solid {p['border']};
    border-top-right-radius: 6px;
    border-bottom-right-radius: 6px;
    background-color: {p['surface2']};
}}

QComboBox::down-arrow {{
    width: 6px;
    height: 6px;
    background-color: {p['accent']};
    border-radius: 3px;
}}

QComboBox QAbstractItemView {{
    background-color: {p['surface']};
    color: {p['fg']};
    border: 1px solid {p['accent']};
    selection-background-color: {p['sel_bg']};
    selection-color: {p['sel_fg']};
    outline: 0;
    padding: 3px;
}}

/* ==================== INPUTS & SPINBOX ==================== */
QLineEdit, QSpinBox, QDoubleSpinBox {{
    background-color: {p['input_bg']};
    color: {p['fg']};
    border: 1px solid {p['border_hi']};
    border-radius: 5px;
    padding: 3px 7px;
    min-height: 22px;
    selection-background-color: {p['sel_bg']};
    selection-color: {p['sel_fg']};
}}

QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
    border-color: {p['accent']};
}}

/* ==================== SLIDERS ==================== */
QSlider::groove:horizontal {{
    border: none;
    height: 5px;
    background: {p['surface3']};
    border-radius: 2px;
}}

QSlider::sub-page:horizontal {{
    background: {p['accent']};
    border-radius: 2px;
}}

QSlider::handle:horizontal {{
    background: {p['fg']};
    border: 2px solid {p['accent']};
    width: 13px;
    height: 13px;
    margin: -5px 0;
    border-radius: 7px;
}}

QSlider::handle:horizontal:hover {{
    background: {p['accent']};
}}

/* ==================== CHECKBOX & RADIO ==================== */
QCheckBox, QRadioButton {{
    background: transparent;
    color: {p['fg']};
    spacing: 7px;
    padding: 2px 0;
}}

QCheckBox::indicator {{
    width: 15px;
    height: 15px;
    border-radius: 4px;
    border: 1px solid {p['border_hi']};
    background-color: {p['input_bg']};
}}

QCheckBox::indicator:checked {{
    background-color: {p['accent']};
    border-color: {p['accent']};
}}

QRadioButton::indicator {{
    width: 14px;
    height: 14px;
    border-radius: 7px;
    border: 1px solid {p['border_hi']};
    background-color: {p['input_bg']};
}}

QRadioButton::indicator:checked {{
    background-color: {p['accent']};
    border: 3px solid {p['input_bg']};
}}

/* ==================== SCROLLBAR ==================== */
QScrollArea {{
    border: none;
    background: transparent;
}}

QScrollBar:vertical {{
    background: transparent;
    width: 8px;
    margin: 2px;
}}

QScrollBar::handle:vertical {{
    background: {p['border_hi']};
    border-radius: 4px;
    min-height: 28px;
}}

QScrollBar::handle:vertical:hover {{
    background: {p['accent']};
}}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0px;
}}

/* ==================== TABLE & PROGRESS (EXPERIMENTS) ==================== */
QTableWidget {{
    background-color: {p['surface']};
    alternate-background-color: {p['surface2']};
    color: {p['fg']};
    gridline-color: {p['border']};
    border: 1px solid {p['border']};
    border-radius: 6px;
    selection-background-color: {p['accent_bg']};
    selection-color: {p['fg']};
}}

QHeaderView::section {{
    background-color: {p['surface2']};
    color: {p['fg']};
    font-weight: 700;
    padding: 6px 8px;
    border: none;
    border-right: 1px solid {p['border']};
    border-bottom: 1px solid {p['border']};
}}

QProgressBar {{
    background-color: {p['surface2']};
    border: 1px solid {p['border']};
    border-radius: 6px;
    text-align: center;
    color: {p['fg']};
    height: 18px;
}}

QProgressBar::chunk {{
    background-color: {p['accent']};
    border-radius: 5px;
}}

/* ==================== STATUS BAR ==================== */
QStatusBar {{
    background-color: {p['surface']};
    color: {p['muted']};
    border-top: 1px solid {p['border']};
    font-size: 8.5pt;
}}
"""
