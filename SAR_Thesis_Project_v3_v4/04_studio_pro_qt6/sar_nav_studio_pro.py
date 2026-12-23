#!/usr/bin/env python3
"""
sar_nav_studio_pro.py -- Commercial-Grade PySide6 (Qt 6) Desktop Application
for SAR Navigation Studio (USV 3-DOF + UAV 6-DOF, EKF & ESKF, Cooperative Navigation).

Zero modifications to any physics, sensor, or Kalman filter equations:
  Imports the untouched simulation engine and all 13 views directly from
  `01_original_and_previous_work/kalman_lab`.

Run on Windows / Linux / macOS:
    pip install PySide6
    python sar_nav_studio_pro.py
"""
from __future__ import annotations

import copy
import math
import os
import sys
import time
from pathlib import Path

# Locate untouched kalman_lab directory
THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent / "01_original_and_previous_work" / "kalman_lab"
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

import numpy as np

from PySide6.QtCore import QEvent, QObject, Qt, QTimer
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QStackedWidget,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from i18n_content import UI, VIEW_META, get_param_text
from theme_qss import PALETTES, build_qss
from qt_view_bridge import (
    QtExperimentView,
    build_all_12_live_views,
    load_original_modules,
)

import studio_engine as se

SPEED_OPTIONS = [
    ("0.5×", 0.5),
    ("1×", 1.0),
    ("2×", 2.0),
    ("4×", 4.0),
    ("8×", 8.0),
    ("16×", 16.0),
]

PERF_MODES = {
    "balanced": ("perf_balanced", 1.0 / 12.0, 0.055),
    "smooth": ("perf_smooth", 1.0 / 20.0, 0.035),
    "fast": ("perf_fast", 1.0 / 5.0, 0.140),
}

CATEGORIES = ["Vehicle", "Environment", "Pilot", "Sensors", "Filter", "Coop"]


# ---------------------------------------------------------------------------
# Hover Filter for Parameter Guide Card
# ---------------------------------------------------------------------------
class _HoverNotifier(QObject):
    def __init__(self, callback, parent=None):
        super().__init__(parent)
        self._cb = callback

    def eventFilter(self, obj, event):
        if event.type() in (QEvent.Type.Enter, QEvent.Type.MouseButtonPress, QEvent.Type.FocusIn):
            self._cb()
        return False


# ---------------------------------------------------------------------------
# Modern Parameter Row Widget (Linear / Log Slider / Checkbox)
# ---------------------------------------------------------------------------

class _NoWheelSlider(QSlider):
    """Ignores touchpad/mouse wheel events so two-finger scrolling scrolls the panel, never the slider."""
    def wheelEvent(self, event):
        event.ignore()


class _NoWheelComboBox(QComboBox):
    """Ignores wheel events unless the dropdown popup is open."""
    def wheelEvent(self, event):
        event.ignore()


class _NoWheelSpinBox(QSpinBox):
    """Ignores wheel events when not focused."""
    def wheelEvent(self, event):
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()


class QtParamRow(QFrame):
    """Single live parameter control with slider/checkbox, numeric box, and hover guide."""

    SLIDER_STEPS = 1000

    def __init__(self, app: "SARStudioProWindow", group: str, spec: tuple):
        super().__init__()
        self.app = app
        self.group = group
        self.key, self.en_label, self.lo, self.hi, self.step, self.en_help = spec
        self.is_check = (self.step == "check")
        self.is_log = (self.step == -1)
        self._updating = False

        self.setObjectName("ParamRow")
        self.setStyleSheet("QFrame#ParamRow { background: transparent; border-radius: 5px; padding: 2px; }")

        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 3, 4, 3)
        lay.setSpacing(3)

        self._hover = _HoverNotifier(self._show_help, self)
        self.installEventFilter(self._hover)

        if self.is_check:
            self.chk = QCheckBox(self.en_label)
            self.chk.installEventFilter(self._hover)
            self.chk.toggled.connect(self._on_checked)
            lay.addWidget(self.chk)
            self.lbl = None
            self.slider = None
            self.edit = None
        else:
            top = QHBoxLayout()
            top.setContentsMargins(0, 0, 0, 0)
            top.setSpacing(6)
            self.lbl = QLabel(self.en_label)
            self.lbl.setWordWrap(True)
            self.lbl.installEventFilter(self._hover)
            self.edit = QLineEdit()
            self.edit.setFixedWidth(68)
            self.edit.setAlignment(Qt.AlignmentFlag.AlignRight)
            self.edit.installEventFilter(self._hover)
            self.edit.editingFinished.connect(self._on_typed)
            top.addWidget(self.lbl, 1)
            top.addWidget(self.edit, 0)
            lay.addLayout(top)

            self.slider = _NoWheelSlider(Qt.Orientation.Horizontal)
            self.slider.setRange(0, self.SLIDER_STEPS)
            self.slider.installEventFilter(self._hover)
            self.slider.valueChanged.connect(self._on_slid)
            lay.addWidget(self.slider)
            self.chk = None

        self.refresh_from_cfg()

    def _show_help(self):
        lbl, hlp = get_param_text(self.group, self.key, self.en_label, self.en_help, self.app.lang)
        self.app.show_param_guide(lbl, hlp)

    def set_language(self, lang: str):
        lbl, _ = get_param_text(self.group, self.key, self.en_label, self.en_help, lang)
        direction = Qt.LayoutDirection.RightToLeft if lang == "fa" else Qt.LayoutDirection.LeftToRight
        if self.chk is not None:
            self.chk.setText(lbl)
            self.chk.setLayoutDirection(direction)
        elif self.lbl is not None:
            self.lbl.setText(lbl)
            self.lbl.setLayoutDirection(direction)

    def matches_filter(self, query: str) -> bool:
        if not query:
            return True
        q = query.lower().strip()
        fa_lbl, fa_hlp = get_param_text(self.group, self.key, self.en_label, self.en_help, "fa")
        blob = f"{self.key} {self.en_label} {self.en_help} {fa_lbl} {fa_hlp}".lower()
        return q in blob

    def _val_to_pos(self, v: float) -> int:
        if self.is_log:
            lo = max(float(self.lo), 1e-12)
            hi = max(float(self.hi), lo * 1.0001)
            v = min(max(float(v), lo), hi)
            frac = (math.log10(v) - math.log10(lo)) / (math.log10(hi) - math.log10(lo))
        else:
            span = max(float(self.hi) - float(self.lo), 1e-12)
            frac = (float(v) - float(self.lo)) / span
        return int(round(min(max(frac, 0.0), 1.0) * self.SLIDER_STEPS))

    def _pos_to_val(self, pos: int) -> float:
        frac = pos / float(self.SLIDER_STEPS)
        if self.is_log:
            lo = max(float(self.lo), 1e-12)
            hi = max(float(self.hi), lo * 1.0001)
            val = 10.0 ** (math.log10(lo) + frac * (math.log10(hi) - math.log10(lo)))
            return float(f"{val:.3g}")
        val = float(self.lo) + frac * (float(self.hi) - float(self.lo))
        if isinstance(self.step, (int, float)) and self.step > 0:
            val = round(val / self.step) * self.step
            val = min(max(val, float(self.lo)), float(self.hi))
        return val

    def _fmt(self, v: float) -> str:
        if self.is_log:
            return f"{v:.3g}"
        if isinstance(self.step, (int, float)) and self.step >= 1:
            return f"{v:.0f}"
        if isinstance(self.step, (int, float)) and self.step >= 0.1:
            return f"{v:.1f}"
        if isinstance(self.step, (int, float)) and self.step >= 0.01:
            return f"{v:.2f}"
        return f"{v:.4g}"

    def refresh_from_cfg(self):
        v = self.app.cfg[self.group][self.key]
        self._updating = True
        if self.is_check:
            self.chk.setChecked(bool(v))
        else:
            self.slider.setValue(self._val_to_pos(float(v)))
            self.edit.setText(self._fmt(float(v)))
        self._updating = False

    def _on_checked(self, checked: bool):
        if self._updating:
            return
        self.app.set_param(self.group, self.key, 1 if checked else 0)

    def _on_slid(self, pos: int):
        if self._updating:
            return
        val = self._pos_to_val(pos)
        self._updating = True
        self.edit.setText(self._fmt(val))
        self._updating = False
        self.app.note_ui_interaction()
        self.app.schedule_param(self.group, self.key, val)

    def _on_typed(self):
        if self._updating:
            return
        try:
            val = float(self.edit.text().strip())
        except ValueError:
            self.refresh_from_cfg()
            return
        val = min(max(val, float(self.lo)), float(self.hi))
        self._updating = True
        self.slider.setValue(self._val_to_pos(val))
        self.edit.setText(self._fmt(val))
        self._updating = False
        self.app.set_param(self.group, self.key, val)


# ---------------------------------------------------------------------------
# KPI Card Widget
# ---------------------------------------------------------------------------
class KpiCard(QFrame):
    def __init__(self, accent_color: str, title: str):
        super().__init__()
        self.accent_color = accent_color
        self.setProperty("role", "kpi_card")
        self.setFixedHeight(54)

        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 10, 0)
        outer.setSpacing(10)

        self.stripe = QFrame()
        self.stripe.setFixedWidth(4)
        self.stripe.setStyleSheet(
            f"background-color: {accent_color}; border-top-left-radius: 7px; border-bottom-left-radius: 7px;"
        )
        outer.addWidget(self.stripe)

        col = QVBoxLayout()
        col.setContentsMargins(0, 5, 0, 5)
        col.setSpacing(1)
        self.lbl_title = QLabel(title)
        self.lbl_title.setProperty("role", "muted")
        self.lbl_val = QLabel("—")
        self.lbl_val.setStyleSheet(f"font-size: 12pt; font-weight: 700; color: {accent_color};")
        col.addWidget(self.lbl_title)
        col.addWidget(self.lbl_val)
        outer.addLayout(col, 1)

    def set_title(self, text: str):
        self.lbl_title.setText(text)

    def set_value(self, text: str):
        self.lbl_val.setText(text)


# ---------------------------------------------------------------------------
# Main Application Window
# ---------------------------------------------------------------------------
class SARStudioProWindow(QMainWindow):
    """Commercial-grade PySide6 Desktop Application for SAR Navigation Studio."""

    def __init__(self):
        super().__init__()
        self.orig, self.coop = load_original_modules(LAB_DIR)

        self.theme = "dark"
        self.lang = "en"
        self.vehicle = "usv"
        self.seed = 0
        self.cfg = se.default_config()
        self._pair = None
        self.both_outage = False
        self.engine = se.Engine(self.cfg, self.vehicle, seed=self.seed)

        self.paused = False
        self._batch_paused = False
        self.speed = 4.0
        self.perf_mode = "balanced"
        self.active_view_idx = 0
        self.guide_visible = False
        self.inspector_visible = True

        self._last_tick = time.perf_counter()
        self._last_draw = 0.0
        self._last_kpi = 0.0
        self._fps_ema = 0.0
        self._real_speed_ema = 0.0
        self._dirty_while_paused = True

        self.param_rows: list[QtParamRow] = []
        self.cat_containers: dict[str, QWidget] = {}
        self.cat_buttons: dict[str, QPushButton] = {}
        self.nav_buttons: list[QPushButton] = []
        self.nav_group_labels: dict[str, QLabel] = {}
        self.active_cat = "Vehicle"

        self.setMinimumSize(1240, 740)
        self.resize(1460, 860)

        self._build_ui()
        self._apply_theme_and_language()
        self._select_view(4)  # Start on Model-Based Top View (or Dynamics) — rich & immediate!

        self._ui_busy_until = 0.0
        self._pending_params: dict[tuple[str, str], object] = {}
        self._param_flush_timer = QTimer(self)
        self._param_flush_timer.setSingleShot(True)
        self._param_flush_timer.setInterval(45)
        self._param_flush_timer.timeout.connect(self._flush_pending_params)

        # Single-shot re-armed tick timer so Qt always gets clean UI event time between frames
        self._closing = False
        self._real_speed_ema = 0.0
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._tick)
        self._timer.start(16)

    # ------------------------------------------------------------------ UI Build
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_v = QVBoxLayout(central)
        main_v.setContentsMargins(0, 0, 0, 0)
        main_v.setSpacing(0)

        # 1) Top Mission-Control Command Bar
        main_v.addWidget(self._build_top_bar())

        # 2) Body: Left Navigation Rail | Center Workspace | Right Inspector
        body_h = QHBoxLayout()
        body_h.setContentsMargins(0, 0, 0, 0)
        body_h.setSpacing(0)

        self.sidebar = self._build_sidebar()
        body_h.addWidget(self.sidebar)

        self.center = self._build_center_workspace()
        body_h.addWidget(self.center, 1)

        self.inspector = self._build_inspector()
        body_h.addWidget(self.inspector)

        main_v.addLayout(body_h, 1)

        # 3) Bottom Status Bar
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.lbl_status_left = QLabel()
        self.lbl_status_right = QLabel()
        self.status_bar.addWidget(self.lbl_status_left, 1)
        self.status_bar.addPermanentWidget(self.lbl_status_right)

    def _build_top_bar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("TopBar")
        outer = QVBoxLayout(bar)
        outer.setContentsMargins(12, 6, 12, 6)
        outer.setSpacing(6)

        # Row 1: Brand | Vehicle Switch | EKF/ESKF Mode | Perf | Language | Theme | Inspector
        r1 = QHBoxLayout()
        r1.setSpacing(8)

        brand = QLabel("SAR NAVIGATION STUDIO PRO")
        brand.setStyleSheet("font-size: 10.5pt; font-weight: 800; letter-spacing: 0.8px; color: #38BDF8;")
        r1.addWidget(brand)

        r1.addWidget(self._vsep())

        self.btn_usv = QPushButton()
        self.btn_usv.setProperty("role", "seg")
        self.btn_usv.setProperty("active", "true")
        self.btn_usv.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_usv.clicked.connect(lambda: self._switch_vehicle("usv"))

        self.btn_uav = QPushButton()
        self.btn_uav.setProperty("role", "seg")
        self.btn_uav.setProperty("active", "false")
        self.btn_uav.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_uav.clicked.connect(lambda: self._switch_vehicle("quad"))
        r1.addWidget(self.btn_usv)
        r1.addWidget(self.btn_uav)

        r1.addStretch(1)

        self.btn_eskf = QPushButton()
        self.btn_eskf.setMinimumWidth(148)
        self.btn_eskf.clicked.connect(self._toggle_eskf)
        r1.addWidget(self.btn_eskf)

        self.cb_perf = _NoWheelComboBox()
        self.cb_perf.setMinimumWidth(158)
        self.cb_perf.currentIndexChanged.connect(self._on_perf_changed)
        r1.addWidget(self.cb_perf)

        self.btn_lang = QPushButton()
        self.btn_lang.setFixedWidth(48)
        self.btn_lang.clicked.connect(self._toggle_language)
        r1.addWidget(self.btn_lang)

        self.btn_theme = QPushButton()
        self.btn_theme.setMinimumWidth(68)
        self.btn_theme.clicked.connect(self._toggle_theme)
        r1.addWidget(self.btn_theme)

        self.btn_inspector = QPushButton()
        self.btn_inspector.setCheckable(True)
        self.btn_inspector.setChecked(True)
        self.btn_inspector.setMinimumWidth(92)
        self.btn_inspector.clicked.connect(self._toggle_inspector)
        r1.addWidget(self.btn_inspector)

        # Row 2: Transport (Play/Pause, Restart, New Noise, Speed) | GNSS Status Pill + Timed Outage
        r2 = QHBoxLayout()
        r2.setSpacing(8)

        self.btn_pause = QPushButton()
        self.btn_pause.setMinimumWidth(78)
        self.btn_pause.clicked.connect(self._toggle_pause)
        r2.addWidget(self.btn_pause)

        self.btn_restart = QPushButton()
        self.btn_restart.setMinimumWidth(82)
        self.btn_restart.clicked.connect(lambda: self._rebuild_engine(new_seed=False))
        r2.addWidget(self.btn_restart)

        self.btn_noise = QPushButton()
        self.btn_noise.setMinimumWidth(88)
        self.btn_noise.clicked.connect(lambda: self._rebuild_engine(new_seed=True))
        r2.addWidget(self.btn_noise)

        self.cb_speed = _NoWheelComboBox()
        for label, _val in SPEED_OPTIONS:
            self.cb_speed.addItem(label)
        self.cb_speed.setCurrentIndex(3)  # 4x
        self.cb_speed.setFixedWidth(74)
        self.cb_speed.currentIndexChanged.connect(self._on_speed_changed)
        r2.addWidget(self.cb_speed)

        r2.addWidget(self._vsep())

        self.lbl_gnss_pill = QLabel()
        self.lbl_gnss_pill.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_gnss_pill.setMinimumWidth(142)
        r2.addWidget(self.lbl_gnss_pill)

        self.sp_outage = _NoWheelSpinBox()
        self.sp_outage.setRange(5, 300)
        self.sp_outage.setValue(60)
        self.sp_outage.setSuffix(" s")
        self.sp_outage.setFixedWidth(74)
        r2.addWidget(self.sp_outage)

        self.btn_outage = QPushButton()
        self.btn_outage.setProperty("role", "danger")
        self.btn_outage.setMinimumWidth(104)
        self.btn_outage.clicked.connect(self._start_outage)
        r2.addWidget(self.btn_outage)

        r2.addStretch(1)

        outer.addLayout(r1)
        outer.addLayout(r2)
        return bar

    def _vsep(self) -> QFrame:
        line = QFrame()
        line.setFrameShape(QFrame.Shape.VLine)
        line.setFixedWidth(1)
        line.setFixedHeight(22)
        line.setStyleSheet("background-color: #334155;")
        return line

    def _build_sidebar(self) -> QFrame:
        sb = QFrame()
        sb.setObjectName("Sidebar")
        sb.setFixedWidth(228)

        outer = QVBoxLayout(sb)
        outer.setContentsMargins(0, 6, 0, 6)
        outer.setSpacing(0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.verticalScrollBar().valueChanged.connect(lambda _v: self.note_ui_interaction())
        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(8, 2, 8, 10)
        lay.setSpacing(3)

        last_group = None
        for idx, meta in enumerate(VIEW_META):
            grp = meta["group"]
            if grp != last_group:
                glbl = QLabel()
                glbl.setProperty("role", "section")
                lay.addWidget(glbl)
                self.nav_group_labels[grp] = glbl
                last_group = grp

            btn = QPushButton()
            btn.setProperty("role", "nav")
            btn.setProperty("active", "false")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _chk=False, i=idx: self._select_view(i))
            lay.addWidget(btn)
            self.nav_buttons.append(btn)

        lay.addStretch(1)
        scroll.setWidget(inner)
        outer.addWidget(scroll)
        return sb

    def _build_center_workspace(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(8)

        # KPI Telemetry Strip
        kpi_frame = QFrame()
        kpi_frame.setObjectName("KpiStrip")
        kl = QHBoxLayout(kpi_frame)
        kl.setContentsMargins(0, 0, 0, 0)
        kl.setSpacing(8)

        self.kpi_time = KpiCard("#38BDF8", "Sim Time")
        self.kpi_norm = KpiCard("#3B82F6", "Normal INS")
        self.kpi_mod = KpiCard("#10B981", "Model-Based")
        self.kpi_flow = KpiCard("#A855F7", "Model + Flow")
        self.kpi_coop = KpiCard("#14B8A6", "Cooperative")
        for c in (self.kpi_time, self.kpi_norm, self.kpi_mod, self.kpi_flow, self.kpi_coop):
            kl.addWidget(c, 1)
        lay.addWidget(kpi_frame)

        # Collapsible Interactive Learning Guide Card
        self.guide_card = QFrame()
        self.guide_card.setObjectName("GuideCard")
        gl = QVBoxLayout(self.guide_card)
        gl.setContentsMargins(12, 8, 12, 8)
        gl.setSpacing(4)

        g_top = QHBoxLayout()
        g_top.setContentsMargins(0, 0, 0, 0)
        self.lbl_guide_hdr = QLabel()
        self.lbl_guide_hdr.setStyleSheet("font-weight: 700; font-size: 9.5pt; color: #38BDF8;")
        self.btn_guide_toggle = QPushButton()
        self.btn_guide_toggle.setFixedHeight(24)
        self.btn_guide_toggle.clicked.connect(self._toggle_guide)
        g_top.addWidget(self.lbl_guide_hdr, 1)
        g_top.addWidget(self.btn_guide_toggle, 0)
        gl.addLayout(g_top)

        self.guide_body_widget = QWidget()
        gbl = QVBoxLayout(self.guide_body_widget)
        gbl.setContentsMargins(0, 0, 0, 0)
        gbl.setSpacing(3)
        self.lbl_guide_desc = QLabel()
        self.lbl_guide_desc.setWordWrap(True)
        self.lbl_guide_try = QLabel()
        self.lbl_guide_try.setWordWrap(True)
        self.lbl_guide_try.setStyleSheet("font-weight: 600;")
        gbl.addWidget(self.lbl_guide_desc)
        gbl.addWidget(self.lbl_guide_try)
        gl.addWidget(self.guide_body_widget)
        self.guide_body_widget.setVisible(self.guide_visible)
        lay.addWidget(self.guide_card)

        # Plot Card wrapping QStackedWidget of all 13 Views
        plot_card = QFrame()
        plot_card.setObjectName("PlotCard")
        pl = QVBoxLayout(plot_card)
        pl.setContentsMargins(1, 1, 1, 1)
        pl.setSpacing(0)

        self.view_stack = QStackedWidget()
        self.views = build_all_12_live_views(self, self.view_stack, self.orig, self.coop)
        self.exp_view = QtExperimentView(self, self.orig, se, lang=self.lang)
        self.view_stack.addWidget(self.exp_view)
        self.views.append(self.exp_view)

        pl.addWidget(self.view_stack, 1)
        lay.addWidget(plot_card, 1)

        return w

    def _build_inspector(self) -> QFrame:
        insp = QFrame()
        insp.setObjectName("Inspector")
        insp.setFixedWidth(340)

        lay = QVBoxLayout(insp)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(8)

        # 1) Scenario Card
        scen = QFrame()
        scen.setProperty("role", "card")
        sl = QVBoxLayout(scen)
        sl.setContentsMargins(10, 6, 10, 6)
        sl.setSpacing(2)

        self.lbl_scen_title = QLabel()
        self.lbl_scen_title.setStyleSheet("font-weight: 700; font-size: 9.5pt;")
        sl.addWidget(self.lbl_scen_title)

        self.lbl_pilot_steers = QLabel()
        self.lbl_pilot_steers.setProperty("role", "muted")
        sl.addWidget(self.lbl_pilot_steers)

        pgrid = QGridLayout()
        pgrid.setContentsMargins(0, 0, 0, 0)
        pgrid.setSpacing(4)
        self.pilot_radios: dict[str, QRadioButton] = {}
        self.pilot_group = QButtonGroup(self)
        pilot_opts = [
            ("normal", "Normal"),
            ("model", "Model"),
            ("current", "Model+Flow"),
            ("coop", "Coop"),
            ("truth", "Truth"),
        ]
        for i, (val, label) in enumerate(pilot_opts):
            rb = QRadioButton(label)
            if val == "normal":
                rb.setChecked(True)
            rb.toggled.connect(lambda chk, v=val: self._on_pilot_mode(v) if chk else None)
            self.pilot_group.addButton(rb)
            self.pilot_radios[val] = rb
            pgrid.addWidget(rb, i // 3, i % 3)
        sl.addLayout(pgrid)

        self.chk_current = QCheckBox()
        self.chk_current.setChecked(True)
        self.chk_current.toggled.connect(self._on_current_toggled)

        self.chk_gnss = QCheckBox()
        self.chk_gnss.setChecked(True)
        self.chk_gnss.toggled.connect(self._on_gnss_toggled)

        self.chk_ideal = QCheckBox()
        self.chk_ideal.setChecked(False)
        self.chk_ideal.toggled.connect(self._on_ideal_toggled)

        self.chk_partner = QCheckBox()
        self.chk_partner.setChecked(False)
        self.chk_partner.toggled.connect(self._on_partner_toggled)

        for cb in (self.chk_current, self.chk_gnss, self.chk_ideal, self.chk_partner):
            sl.addWidget(cb)

        wrow = QHBoxLayout()
        wrow.setSpacing(6)
        self.lbl_wind_model = QLabel()
        self.lbl_wind_model.setProperty("role", "muted")
        self.cb_wind = _NoWheelComboBox()
        self.cb_wind.addItems(list(self.orig.WIND_MODELS))
        self.cb_wind.currentIndexChanged.connect(self._on_wind_model)
        wrow.addWidget(self.lbl_wind_model)
        wrow.addWidget(self.cb_wind, 1)
        sl.addLayout(wrow)

        lay.addWidget(scen)

        # 2) Parameters Card
        pcard = QFrame()
        pcard.setProperty("role", "card")
        pl = QVBoxLayout(pcard)
        pl.setContentsMargins(10, 8, 10, 8)
        pl.setSpacing(6)

        self.lbl_params_title = QLabel()
        self.lbl_params_title.setStyleSheet("font-weight: 700; font-size: 9.5pt;")
        pl.addWidget(self.lbl_params_title)

        self.ed_search = QLineEdit()
        self.ed_search.setClearButtonEnabled(True)
        self.ed_search.textChanged.connect(self._on_search_params)
        pl.addWidget(self.ed_search)

        # 3x2 Category Pills (never clipped!)
        cgrid = QGridLayout()
        cgrid.setContentsMargins(0, 0, 0, 0)
        cgrid.setSpacing(4)
        self.cat_group = QButtonGroup(self)
        self.cat_group.setExclusive(True)
        for i, cat in enumerate(CATEGORIES):
            btn = QPushButton(cat)
            btn.setProperty("role", "cat_pill")
            btn.setCheckable(True)
            if cat == self.active_cat:
                btn.setChecked(True)
            btn.clicked.connect(lambda _chk=False, c=cat: self._select_category(c))
            self.cat_group.addButton(btn)
            self.cat_buttons[cat] = btn
            cgrid.addWidget(btn, i // 3, i % 3)
        pl.addLayout(cgrid)

        # Scrollable Parameter Stack
        self.param_stack = QStackedWidget()
        self._build_parameter_pages()
        pl.addWidget(self.param_stack, 1)

        # Footer buttons (Reset / Save / Load)
        fgrid = QGridLayout()
        fgrid.setContentsMargins(0, 2, 0, 0)
        fgrid.setSpacing(5)
        self.btn_page_def = QPushButton()
        self.btn_page_def.clicked.connect(self._on_page_defaults)
        self.btn_all_def = QPushButton()
        self.btn_all_def.clicked.connect(self._on_all_defaults)
        self.btn_save = QPushButton()
        self.btn_save.clicked.connect(self._on_save_json)
        self.btn_load = QPushButton()
        self.btn_load.clicked.connect(self._on_load_json)
        fgrid.addWidget(self.btn_page_def, 0, 0)
        fgrid.addWidget(self.btn_all_def, 0, 1)
        fgrid.addWidget(self.btn_save, 1, 0)
        fgrid.addWidget(self.btn_load, 1, 1)
        pl.addLayout(fgrid)

        lay.addWidget(pcard, 1)

        # 3) Dedicated Live Parameter Guide Card
        pg = QFrame()
        pg.setObjectName("ParamGuideCard")
        pg.setMinimumHeight(74)
        pg.setMaximumHeight(96)
        pgl = QVBoxLayout(pg)
        pgl.setContentsMargins(10, 7, 10, 7)
        pgl.setSpacing(3)
        self.lbl_pg_title = QLabel()
        self.lbl_pg_title.setStyleSheet("font-weight: 700; font-size: 9pt; color: #38BDF8;")
        self.lbl_pg_body = QLabel()
        self.lbl_pg_body.setWordWrap(True)
        self.lbl_pg_body.setStyleSheet("font-size: 8.5pt;")
        pgl.addWidget(self.lbl_pg_title)
        pgl.addWidget(self.lbl_pg_body, 1)
        lay.addWidget(pg)

        return insp

    def _groups_for_category(self, cat: str) -> list[str]:
        if cat == "Vehicle":
            return [self.vehicle]
        if cat == "Environment":
            return [se.env_group(self.vehicle)]
        if cat == "Pilot":
            return [se.pilot_group(self.vehicle)]
        if cat == "Sensors":
            return ["gyro", "accel", "gnss", "mag"] + (["baro"] if self.vehicle == "quad" else [])
        if cat == "Filter":
            return ["filter"]
        if cat == "Coop":
            return ["radio"]
        return []

    def _build_parameter_pages(self):
        while self.param_stack.count():
            w = self.param_stack.widget(0)
            self.param_stack.removeWidget(w)
            w.deleteLater()
        self.param_rows.clear()
        self.cat_containers.clear()

        for cat in CATEGORIES:
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            scroll.verticalScrollBar().valueChanged.connect(lambda _v: self.note_ui_interaction())
            inner = QWidget()
            vlay = QVBoxLayout(inner)
            vlay.setContentsMargins(2, 2, 4, 6)
            vlay.setSpacing(4)

            for grp in self._groups_for_category(cat):
                if cat == "Sensors":
                    hdr = QLabel(se.SENSOR_NAMES.get(grp, grp).upper())
                    hdr.setProperty("role", "section")
                    vlay.addWidget(hdr)
                for spec in se.SPEC.get(grp, ()):
                    row = QtParamRow(self, grp, spec)
                    row.set_language(self.lang)
                    self.param_rows.append(row)
                    vlay.addWidget(row)

            vlay.addStretch(1)
            scroll.setWidget(inner)
            self.param_stack.addWidget(scroll)
            self.cat_containers[cat] = scroll

        self._select_category(self.active_cat)

    # ------------------------------------------------------------------ Actions
    def _select_view(self, idx: int):
        self.active_view_idx = idx
        self.view_stack.setCurrentIndex(idx)
        for i, btn in enumerate(self.nav_buttons):
            active = "true" if i == idx else "false"
            btn.setProperty("active", active)
            btn.style().unpolish(btn)
            btn.style().polish(btn)
        self._update_guide_card()
        v = self.views[idx]
        if hasattr(v, "need_full"):
            v.need_full = True
        self._dirty_while_paused = True

    def _select_category(self, cat: str):
        self.active_cat = cat
        if cat in CATEGORIES:
            self.param_stack.setCurrentIndex(CATEGORIES.index(cat))
        for c, b in self.cat_buttons.items():
            b.setChecked(c == cat)

    def _on_search_params(self, text: str):
        q = text.strip()
        for row in self.param_rows:
            row.setVisible(row.matches_filter(q))

    def _update_guide_card(self):
        meta = VIEW_META[self.active_view_idx]
        t = UI[self.lang]
        is_fa = (self.lang == "fa")
        direction = Qt.LayoutDirection.RightToLeft if is_fa else Qt.LayoutDirection.LeftToRight
        align = (
            (Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignAbsolute)
            if is_fa else
            (Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignAbsolute)
        ) | Qt.AlignmentFlag.AlignTop

        title = meta["fa"] if is_fa else meta["en"]
        desc = meta["guide_fa"] if is_fa else meta["guide_en"]
        tip = meta["try_fa"] if is_fa else meta["try_en"]

        self.guide_card.setLayoutDirection(direction)
        self.btn_guide_toggle.setText(t["guide_toggle_hide"] if self.guide_visible else t["guide_toggle_show"])

        if is_fa:
            self.lbl_guide_hdr.setTextFormat(Qt.TextFormat.RichText)
            self.lbl_guide_desc.setTextFormat(Qt.TextFormat.RichText)
            self.lbl_guide_try.setTextFormat(Qt.TextFormat.RichText)
            self.lbl_guide_hdr.setText(f'<div dir="rtl" align="right">{t["guide_header"]} — {title}</div>')
            self.lbl_guide_desc.setText(f'<div dir="rtl" align="right">{desc}</div>')
            self.lbl_guide_try.setText(f'<div dir="rtl" align="right"><b>{t["guide_try"]}</b> {tip}</div>')
        else:
            self.lbl_guide_hdr.setTextFormat(Qt.TextFormat.PlainText)
            self.lbl_guide_desc.setTextFormat(Qt.TextFormat.PlainText)
            self.lbl_guide_try.setTextFormat(Qt.TextFormat.PlainText)
            self.lbl_guide_hdr.setText(f"{t['guide_header']}  —  {title}")
            self.lbl_guide_desc.setText(desc)
            self.lbl_guide_try.setText(f"{t['guide_try']} {tip}")

        for w in (self.lbl_guide_hdr, self.lbl_guide_desc, self.lbl_guide_try):
            w.setLayoutDirection(direction)
            w.setAlignment(align)

    def _toggle_guide(self):
        self.guide_visible = not self.guide_visible
        self.guide_body_widget.setVisible(self.guide_visible)
        self._update_guide_card()

    def _toggle_inspector(self):
        self.inspector_visible = self.btn_inspector.isChecked()
        self.inspector.setVisible(self.inspector_visible)

    def show_param_guide(self, title: str, text: str):
        is_fa = (self.lang == "fa")
        direction = Qt.LayoutDirection.RightToLeft if is_fa else Qt.LayoutDirection.LeftToRight
        align = (
            (Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignAbsolute)
            if is_fa else
            (Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignAbsolute)
        ) | Qt.AlignmentFlag.AlignTop
        if is_fa:
            self.lbl_pg_title.setTextFormat(Qt.TextFormat.RichText)
            self.lbl_pg_body.setTextFormat(Qt.TextFormat.RichText)
            self.lbl_pg_title.setText(f'<div dir="rtl" align="right">{title}</div>')
            self.lbl_pg_body.setText(f'<div dir="rtl" align="right">{text}</div>')
        else:
            self.lbl_pg_title.setTextFormat(Qt.TextFormat.PlainText)
            self.lbl_pg_body.setTextFormat(Qt.TextFormat.PlainText)
            self.lbl_pg_title.setText(title)
            self.lbl_pg_body.setText(text)
        self.lbl_pg_title.setLayoutDirection(direction)
        self.lbl_pg_body.setLayoutDirection(direction)
        self.lbl_pg_title.setAlignment(align)
        self.lbl_pg_body.setAlignment(align)

    def _apply_theme_and_language(self):
        t = UI[self.lang]
        self.setWindowTitle(f"{t['app_title']}  —  {se.BUILD}")
        self.setStyleSheet(build_qss(self.theme, self.lang))

        # Top Bar labels
        self.btn_usv.setText(t["vehicle_usv"])
        self.btn_uav.setText(t["vehicle_uav"])
        self.btn_pause.setText(t["play"] if self.paused else t["pause"])
        self.btn_restart.setText(t["restart"])
        self.btn_noise.setText(t["new_noise"])
        self.btn_outage.setText(t["start_outage"])
        self.btn_lang.setText(t["lang_toggle"])
        self.btn_theme.setText(t["theme_light"] if self.theme == "dark" else t["theme_dark"])
        self.btn_inspector.setText(t["inspector_btn"])

        # Performance combo (preserve index)
        p_idx = max(0, self.cb_perf.currentIndex())
        self.cb_perf.blockSignals(True)
        self.cb_perf.clear()
        self.cb_perf.addItems([t["perf_balanced"], t["perf_smooth"], t["perf_fast"]])
        self.cb_perf.setCurrentIndex(min(p_idx, 2))
        self.cb_perf.blockSignals(False)

        # ESKF badge
        eskf_on = bool(self.cfg["filter"].get("eskf", 0))
        self.btn_eskf.setText(t["mode_eskf"] if eskf_on else t["mode_ekf"])
        self.btn_eskf.setProperty("role", "eskf_on" if eskf_on else "ekf_on")
        self.btn_eskf.style().unpolish(self.btn_eskf)
        self.btn_eskf.style().polish(self.btn_eskf)

        # KPI cards
        self.kpi_time.set_title(t["kpi_time"])
        self.kpi_norm.set_title(t["kpi_normal"])
        self.kpi_mod.set_title(t["kpi_model"])
        self.kpi_flow.set_title(t["kpi_flow"])
        self.kpi_coop.set_title(t["kpi_coop"])

        # Sidebar labels (with colored dot prefix)
        nav_dir = Qt.LayoutDirection.RightToLeft if self.lang == "fa" else Qt.LayoutDirection.LeftToRight
        for grp, glbl in self.nav_group_labels.items():
            glbl.setText(t[grp])
            glbl.setLayoutDirection(nav_dir)
        for idx, meta in enumerate(VIEW_META):
            label = meta["fa"] if self.lang == "fa" else meta["en"]
            btn = self.nav_buttons[idx]
            btn.setText(f"{idx + 1}. {label}  ●" if self.lang == "fa" else f"●  {idx + 1}. {label}")
            btn.setLayoutDirection(nav_dir)

        # Inspector labels
        self.lbl_scen_title.setText(t["scenario_title"])
        self.lbl_pilot_steers.setText(t["pilot_steers"])
        self.chk_current.setText(t["chk_current"])
        self.chk_gnss.setText(t["chk_gnss"])
        self.chk_ideal.setText(t["chk_ideal"])
        self.chk_partner.setText(t["chk_partner"])
        self.lbl_wind_model.setText(t["wind_model"])
        self.lbl_params_title.setText(t["params_title"])
        self.ed_search.setPlaceholderText(t["search_placeholder"])
        self.btn_page_def.setText(t["btn_page_def"])
        self.btn_all_def.setText(t["btn_all_def"])
        self.btn_save.setText(t["btn_save"])
        self.btn_load.setText(t["btn_load"])
        for cat, btn in self.cat_buttons.items():
            btn.setText(t[f"cat_{cat}"])
        for row in self.param_rows:
            row.set_language(self.lang)
        self.show_param_guide(t["param_guide_title"], t["param_guide_default"])

        for w in (
            self.lbl_scen_title, self.lbl_pilot_steers,
            self.chk_current, self.chk_gnss, self.chk_ideal, self.chk_partner,
            self.lbl_params_title, self.ed_search,
        ):
            w.setLayoutDirection(nav_dir)

        self.exp_view.set_language(self.lang)
        self._update_guide_card()
        self._refresh_kpis()

    def _toggle_theme(self):
        self.theme = "light" if self.theme == "dark" else "dark"
        self._apply_theme_and_language()

    def _toggle_language(self):
        self.lang = "fa" if self.lang == "en" else "en"
        self._apply_theme_and_language()

    def _toggle_pause(self):
        self.paused = not self.paused
        self.btn_pause.setText(UI[self.lang]["play"] if self.paused else UI[self.lang]["pause"])
        self._last_tick = time.perf_counter()

    def pause_for_batch(self, flag: bool):
        self._batch_paused = bool(flag)

    def _on_speed_changed(self, idx: int):
        if 0 <= idx < len(SPEED_OPTIONS):
            self.speed = SPEED_OPTIONS[idx][1]

    def _on_perf_changed(self, idx: int):
        keys = ["balanced", "smooth", "fast"]
        if 0 <= idx < len(keys):
            self.perf_mode = keys[idx]

    def _sync_vehicle_buttons(self):
        for btn, is_active in ((self.btn_usv, self.vehicle == "usv"), (self.btn_uav, self.vehicle == "quad")):
            btn.setProperty("active", "true" if is_active else "false")
            btn.style().unpolish(btn)
            btn.style().polish(btn)
            btn.update()

    def _switch_vehicle(self, veh: str):
        if veh == self.vehicle:
            self._sync_vehicle_buttons()
            return
        self.vehicle = veh
        self._sync_vehicle_buttons()
        self._rebuild_engine(new_seed=False)
        self._build_parameter_pages()

    def get_pair(self):
        E = self.engine
        if E.partner is None:
            return None
        key = (id(E), id(E.partner), id(E.radio))
        if self._pair is None or self._pair[0] != key:
            from studio_coop import EnginePair
            self._pair = (key, EnginePair(E))
        return self._pair[1]

    def gnss_who(self) -> str:
        return "both" if (self.both_outage and self.engine.partner is not None) else "own"

    def _rebuild_engine(self, new_seed: bool = False):
        if new_seed:
            self.seed += 1
        old = self.engine
        pilot_choice = old.pilot_choice()
        env_on = old.W.current_on
        ideal = old.ideal
        gnss_on = old.W.gnss_on
        self._pair = None
        self.engine = se.Engine(
            self.cfg, self.vehicle, seed=self.seed,
            pilot_mode=("truth" if pilot_choice == "truth" else "estimate"),
            env_on=env_on, ideal=ideal,
            steer=(pilot_choice if pilot_choice in ("model", "current", "coop") else "normal"),
        )
        self.engine.set_gnss(gnss_on, self.gnss_who())
        for v in self.views:
            if hasattr(v, "on_engine_rebuilt"):
                v.on_engine_rebuilt()
        self._dirty_while_paused = True
        self._update_gnss_pill()

    def _toggle_eskf(self):
        cur = int(self.cfg["filter"].get("eskf", 0))
        self.cfg["filter"]["eskf"] = 0 if cur else 1
        for row in self.param_rows:
            if row.group == "filter" and row.key == "eskf":
                row.refresh_from_cfg()
        self._rebuild_engine(new_seed=False)
        self._apply_theme_and_language()

    def _start_outage(self):
        dur = float(self.sp_outage.value())
        self.engine.start_outage(dur, self.gnss_who())
        self.chk_gnss.blockSignals(True)
        self.chk_gnss.setChecked(False)
        self.chk_gnss.blockSignals(False)
        self._update_gnss_pill()
        self._dirty_while_paused = True

    def _on_pilot_mode(self, mode: str):
        self.engine.set_pilot("estimate" if mode == "normal" else mode)
        self._dirty_while_paused = True

    def _on_current_toggled(self, checked: bool):
        self.engine.set_current(checked)
        self._dirty_while_paused = True

    def _on_gnss_toggled(self, checked: bool):
        self.engine.set_gnss(checked, self.gnss_who())
        self._update_gnss_pill()
        self._dirty_while_paused = True

    def _on_ideal_toggled(self, checked: bool):
        self.engine.set_ideal(checked)
        self._dirty_while_paused = True

    def _on_partner_toggled(self, checked: bool):
        self.both_outage = checked
        self.engine.set_gnss(self.engine.W.gnss_on, self.gnss_who())
        self._dirty_while_paused = True

    def _on_wind_model(self, idx: int):
        if idx < 0:
            return
        self.cfg["wind"]["gust_mode"] = idx
        if self.vehicle == "quad":
            self.engine.apply("wind")
        self._dirty_while_paused = True

    def note_ui_interaction(self):
        self._ui_busy_until = time.perf_counter() + 0.14

    def schedule_param(self, group: str, key: str, value):
        self.cfg[group][key] = value
        self._pending_params[(group, key)] = value
        self._param_flush_timer.start()

    def _flush_pending_params(self):
        if not self._pending_params:
            return
        groups = set()
        rebuild_eskf = False
        for (grp, key), val in list(self._pending_params.items()):
            self.cfg[grp][key] = val
            if grp == "filter" and key == "eskf":
                rebuild_eskf = True
            else:
                groups.add(grp)
        self._pending_params.clear()
        if rebuild_eskf:
            self._rebuild_engine(new_seed=False)
            self._apply_theme_and_language()
            return
        for grp in groups:
            self.engine.apply(grp)
        self._dirty_while_paused = True

    def set_param(self, group: str, key: str, value):
        self.cfg[group][key] = value
        if group == "filter" and key == "eskf":
            self._rebuild_engine(new_seed=False)
            self._apply_theme_and_language()
            return
        self.engine.apply(group)
        self._dirty_while_paused = True

    def _on_page_defaults(self):
        defaults = se.default_config()
        for grp in self._groups_for_category(self.active_cat):
            self.cfg[grp] = copy.deepcopy(defaults[grp])
        for row in self.param_rows:
            row.refresh_from_cfg()
        self.engine.apply_all()
        self._dirty_while_paused = True

    def _on_all_defaults(self):
        self.cfg = se.default_config()
        for row in self.param_rows:
            row.refresh_from_cfg()
        self._rebuild_engine(new_seed=False)
        self._apply_theme_and_language()

    def _on_save_json(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save Settings", "sar_studio_settings.json", "JSON (*.json)")
        if path:
            se.save_config(path, self.cfg)

    def _on_load_json(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load Settings", "", "JSON (*.json)")
        if not path:
            return
        try:
            self.cfg = se.load_config(path)
            for row in self.param_rows:
                row.refresh_from_cfg()
            self._rebuild_engine(new_seed=False)
            self._apply_theme_and_language()
        except Exception as exc:
            QMessageBox.warning(self, "Load Error", str(exc))

    # ------------------------------------------------------------------ Tick & Telemetry
    def _update_gnss_pill(self):
        t = UI[self.lang]
        p = PALETTES[self.theme]
        on = bool(self.engine.W.gnss_on)
        rem = max(0.0, (self.engine.W.outage_end or 0.0) - self.engine.W.t)
        if on:
            self.lbl_gnss_pill.setText(f"● {t['gnss_on']}")
            self.lbl_gnss_pill.setStyleSheet(
                f"background-color: {p['ok_bg']}; color: {p['ok']}; border: 1px solid {p['ok']}; "
                f"border-radius: 11px; padding: 3px 10px; font-weight: 700; font-size: 8.5pt;"
            )
        else:
            extra = f" ({rem:.0f}s)" if rem > 0.5 else ""
            self.lbl_gnss_pill.setText(f"● {t['gnss_off']}{extra}")
            self.lbl_gnss_pill.setStyleSheet(
                f"background-color: {p['danger_bg']}; color: {p['danger']}; border: 1px solid {p['danger']}; "
                f"border-radius: 11px; padding: 3px 10px; font-weight: 700; font-size: 8.5pt;"
            )

    def _refresh_kpis(self):
        E = self.engine
        t_unit = UI[self.lang]["kpi_err_unit"]
        s_norm = E.summary("normal")
        self.kpi_time.set_value(f"{s_norm['t']:5.1f} s  (×{self._real_speed_ema:3.1f} | {self._fps_ema:3.0f} FPS)")
        self.kpi_norm.set_value(f"{s_norm['err']:.2f} {t_unit}")
        self.kpi_mod.set_value(f"{E.summary('model')['err']:.2f} {t_unit}" if E.has("model") else "OFF")
        self.kpi_flow.set_value(f"{E.summary('current')['err']:.2f} {t_unit}" if E.has("current") else "OFF")
        self.kpi_coop.set_value(f"{E.summary('coop')['err']:.2f} {t_unit}" if E.has("coop") else "OFF")
        self._update_gnss_pill()

        if self.chk_gnss.isChecked() != bool(E.W.gnss_on):
            self.chk_gnss.blockSignals(True)
            self.chk_gnss.setChecked(bool(E.W.gnss_on))
            self.chk_gnss.blockSignals(False)

        partner_name = "UAV" if self.vehicle == "usv" else "USV"
        p_gnss = "ON" if (E.partner is not None and E.partner.W.gnss_on) else "OFF"
        self.lbl_status_left.setText(
            f"{s_norm['kind']}  ({s_norm['cpu']:.0f} us/step)  |  2DRMS {s_norm['drms2']:.2f} m  |  "
            f"XTE true {s_norm['xte']:.2f} m, est {s_norm['xte_est']:.2f} m"
        )
        self.lbl_status_right.setText(f"Partner ({partner_name}): GNSS {p_gnss}")

    def _tick(self):
        if self._closing:
            return
        now = time.perf_counter()
        if now < self._ui_busy_until:
            self._last_tick = now
            self._timer.start(20)
            return
        dt_real = min(now - self._last_tick, 0.25)
        self._last_tick = now

        _lbl, draw_period, step_budget = PERF_MODES[self.perf_mode]
        if self.speed >= 8.0:
            step_budget = min(0.16, step_budget * 1.8)

        advanced_sim = 0.0
        if not self.paused and not self._batch_paused:
            sim_dt = dt_real * self.speed
            t_start = time.perf_counter()
            rem = sim_dt
            while rem > 1e-6 and (time.perf_counter() - t_start) < step_budget:
                chunk = min(rem, 0.10)
                self.engine.advance(chunk)
                rem -= chunk
                advanced_sim += chunk
            inst_speed = advanced_sim / max(dt_real, 1e-3)
            self._real_speed_ema = (
                0.8 * self._real_speed_ema + 0.2 * inst_speed
                if self._real_speed_ema > 0
                else inst_speed
            )
        else:
            self._real_speed_ema = 0.0

        # Draw active view at configured FPS (skip while paused unless dirty)
        if (advanced_sim > 0.0 or self._dirty_while_paused) and (now - self._last_draw >= draw_period):
            v = self.views[self.active_view_idx]
            if hasattr(v, "frame"):
                v.frame()
            now_after = time.perf_counter()
            dt_draw = max(now_after - self._last_draw, 1e-3)
            self._fps_ema = 0.8 * self._fps_ema + 0.2 * (1.0 / dt_draw) if self._fps_ema > 0 else (1.0 / dt_draw)
            self._last_draw = now_after
            self._dirty_while_paused = False

        # Refresh KPIs at 5 Hz
        if now - self._last_kpi >= 0.2:
            self._refresh_kpis()
            self._last_kpi = now

        if not self._closing:
            self._timer.start(12)

    def closeEvent(self, event):
        self._closing = True
        self._timer.stop()
        self.exp_view.shutdown()
        super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")  # Consistent cross-platform base so Windows native theme never breaks QSS!
    win = SARStudioProWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
