"""
qt_view_bridge.py -- Pure PySide6 (Qt 6) bridge that adapts all 12 live Matplotlib
views from `01_original_and_previous_work/kalman_lab` (`sar_nav_studio.py` +
`coop_views.py`) onto native `FigureCanvasQTAgg` and styled Qt6 toolbars with
ZERO modifications to any original file, plus a native Qt6 `QtExperimentView`.
"""
from __future__ import annotations

import concurrent.futures as cf
import copy
import csv
import multiprocessing as mp
import queue
import sys
import textwrap
import threading
import time
import types
from pathlib import Path

import numpy as np

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

import matplotlib
matplotlib.use("QtAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg

from i18n_content import UI


# ---------------------------------------------------------------------------
# Lightweight Qt6-backed stand-ins for the tiny toolbar calls inside
# sar_nav_studio.py & coop_views.py (ZERO Tkinter widgets created anywhere!)
# ---------------------------------------------------------------------------
class _QtVar:
    """Minimal StringVar/IntVar/BooleanVar backed by a Python value + callbacks."""

    def __init__(self, value=""):
        self._value = value
        self._listeners: list = []

    def get(self):
        return self._value

    def set(self, value):
        self._value = value
        for fn in list(self._listeners):
            fn(value)

    def _bind_widget(self, fn):
        self._listeners.append(fn)


class _QtPackMixin:
    def pack(self, side="top", fill=None, expand=False, padx=0, pady=0, **_kw):
        parent = getattr(self, "_qt_parent", None)
        if parent is None:
            return self
        layout = parent.layout()
        if layout is not None:
            if isinstance(self, QWidget):
                layout.addWidget(self, 1 if expand else 0)
        return self

    def grid(self, **_kw):
        return self


class _QtBarFrame(QFrame, _QtPackMixin):
    def __init__(self, parent_widget: QWidget | None = None, is_bar: bool = False):
        super().__init__(parent_widget)
        self._qt_parent = parent_widget
        if is_bar:
            self.setProperty("role", "view_bar")
            lay = QHBoxLayout(self)
            lay.setContentsMargins(10, 5, 10, 5)
            lay.setSpacing(8)
        else:
            lay = QVBoxLayout(self)
            lay.setContentsMargins(0, 0, 0, 0)
            lay.setSpacing(0)

    def finalize_bar(self):
        lay = self.layout()
        if isinstance(lay, QHBoxLayout):
            lay.addStretch(1)


class _QtLabel(QLabel, _QtPackMixin):
    def __init__(self, parent=None, text="", foreground=None, **_kw):
        super().__init__(str(text), parent)
        self._qt_parent = parent
        if foreground is not None:
            self.setProperty("role", "muted")

    def __setitem__(self, key, value):
        if key == "text":
            self.setText(str(value))


class _QtButton(QPushButton, _QtPackMixin):
    def __init__(self, parent=None, text="", command=None, width=None, **_kw):
        super().__init__(str(text), parent)
        self._qt_parent = parent
        if command is not None:
            self.clicked.connect(lambda _checked=False, cb=command: cb())
        if width is not None:
            self.setMinimumWidth(max(58, int(width) * 9))


class _QtCombo(QComboBox, _QtPackMixin):
    def __init__(self, parent=None, textvariable=None, values=(), width=None, **_kw):
        super().__init__(parent)
        self._qt_parent = parent
        self._var = textvariable
        self._select_cbs: list = []
        self._updating = False
        if values:
            self.addItems([str(v) for v in values])
        if width is not None:
            self.setMinimumWidth(max(92, int(width) * 8))
        if self._var is not None:
            cur = str(self._var.get())
            idx = self.findText(cur)
            if idx >= 0:
                self.setCurrentIndex(idx)
            self._var._bind_widget(self._on_var_set)
        self.currentTextChanged.connect(self._on_text_changed)

    def _on_var_set(self, val):
        self._updating = True
        idx = self.findText(str(val))
        if idx >= 0 and self.currentIndex() != idx:
            self.setCurrentIndex(idx)
        self._updating = False

    def _on_text_changed(self, text: str):
        if self._updating:
            return
        if self._var is not None:
            self._var._value = text
        for cb in list(self._select_cbs):
            cb(None)

    def __setitem__(self, key, value):
        if key == "values":
            self._updating = True
            cur = self._var.get() if self._var is not None else self.currentText()
            self.clear()
            items = [str(v) for v in value]
            self.addItems(items)
            idx = self.findText(str(cur))
            if idx >= 0:
                self.setCurrentIndex(idx)
            elif items:
                self.setCurrentIndex(0)
                if self._var is not None:
                    self._var._value = items[0]
            self._updating = False

    def bind(self, event_name: str, callback):
        if "ComboboxSelected" in event_name:
            self._select_cbs.append(callback)


class _QtCanvasWrapper:
    """Wraps FigureCanvasQTAgg with `.get_tk_widget()` compatibility for BlitView."""

    def __init__(self, fig: Figure, master=None):
        self._canvas = FigureCanvasQTAgg(fig)
        self._canvas.setParent(master)
        self._canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._qt_parent = master

    def get_tk_widget(self):
        w = self._canvas
        w._qt_parent = self._qt_parent

        def _pack(side="top", fill=None, expand=False, **_kw):
            lay = self._qt_parent.layout() if self._qt_parent is not None else None
            if lay is not None:
                lay.addWidget(w, 1)
            return w

        w.pack = _pack
        return w

    def __getattr__(self, name):
        return getattr(self._canvas, name)


class _StackAdapter:
    """Accepts `nb.add(page, text=...)` and adds each view page to a QStackedWidget."""

    def __init__(self, stack: QStackedWidget):
        self.stack = stack
        self.pages: list[QWidget] = []

    def add(self, page: QWidget, text: str = ""):
        self.stack.addWidget(page)
        self.pages.append(page)


# ---------------------------------------------------------------------------
# Safe loader for original sar_nav_studio & coop_views without Tkinter
# ---------------------------------------------------------------------------
_LOADED_ORIG = None
_LOADED_COOP = None


def load_original_modules(lab_dir: Path):
    """Import untouched `sar_nav_studio` and `coop_views` bound to native Qt6 widgets."""
    global _LOADED_ORIG, _LOADED_COOP
    if _LOADED_ORIG is not None and _LOADED_COOP is not None:
        return _LOADED_ORIG, _LOADED_COOP

    if str(lab_dir) not in sys.path:
        sys.path.insert(0, str(lab_dir))

    # Build clean Qt6 shim modules BEFORE importing sar_nav_studio so Tkinter is never touched
    tk_mod = types.ModuleType("tkinter")
    ttk_mod = types.ModuleType("tkinter.ttk")
    fd_mod = types.ModuleType("tkinter.filedialog")
    mb_mod = types.ModuleType("tkinter.messagebox")
    tkagg_mod = types.ModuleType("matplotlib.backends.backend_tkagg")

    tk_mod.StringVar = _QtVar
    tk_mod.IntVar = _QtVar
    tk_mod.DoubleVar = _QtVar
    tk_mod.BooleanVar = _QtVar
    tk_mod.Tk = object
    tk_mod.ttk = ttk_mod
    tk_mod.filedialog = fd_mod
    tk_mod.messagebox = mb_mod

    def _make_frame(parent=None, **_kw):
        # First child of QStackedWidget is a page; child of a page is a toolbar bar
        is_bar = isinstance(parent, _QtBarFrame)
        return _QtBarFrame(parent if isinstance(parent, QWidget) else None, is_bar=is_bar)

    ttk_mod.Frame = _make_frame
    ttk_mod.Label = _QtLabel
    ttk_mod.Button = _QtButton
    ttk_mod.Combobox = _QtCombo
    ttk_mod.Entry = _QtLabel
    ttk_mod.Spinbox = _QtLabel
    ttk_mod.Progressbar = _QtLabel
    ttk_mod.Treeview = _QtLabel
    ttk_mod.Notebook = object
    ttk_mod.Style = object
    ttk_mod.Labelframe = _make_frame
    ttk_mod.Checkbutton = _QtButton
    ttk_mod.Radiobutton = _QtButton
    ttk_mod.Scale = _QtLabel
    ttk_mod.Scrollbar = _QtLabel

    tkagg_mod.FigureCanvasTkAgg = _QtCanvasWrapper

    # Prevent matplotlib.use("TkAgg") inside sar_nav_studio.py from overriding QtAgg
    orig_mpl_use = matplotlib.use

    def _safe_mpl_use(backend, *args, **kwargs):
        if str(backend).lower() == "tkagg":
            return orig_mpl_use("QtAgg", force=False)
        return orig_mpl_use(backend, *args, **kwargs)

    saved = {}
    for name, mod in [
        ("tkinter", tk_mod),
        ("tkinter.ttk", ttk_mod),
        ("tkinter.filedialog", fd_mod),
        ("tkinter.messagebox", mb_mod),
        ("matplotlib.backends.backend_tkagg", tkagg_mod),
    ]:
        saved[name] = sys.modules.get(name)
        sys.modules[name] = mod

    matplotlib.use = _safe_mpl_use
    try:
        import sar_nav_studio as orig
        import coop_views as coop
        _LOADED_ORIG, _LOADED_COOP = orig, coop
    finally:
        matplotlib.use = orig_mpl_use
        # Keep the Qt shims attached on orig/coop module globals (already bound),
        # restore sys.modules cleanly if anything else was previously loaded
        for name, old in saved.items():
            if old is not None:
                sys.modules[name] = old

    return _LOADED_ORIG, _LOADED_COOP


def build_all_12_live_views(app, stack: QStackedWidget, orig, coop) -> list:
    """Instantiate all 12 live BlitViews onto native Qt6 pages inside `stack`."""
    nb = _StackAdapter(stack)
    view_classes = [
        orig.DynamicsView,
        orig.SensorView,
        orig.FilterView,
        orig.Nav3DView,
        orig.ModelFilterView,
        orig.ModelNav3DView,
        orig.FlowFilterView,
        orig.FlowNav3DView,
        orig.Compare2DView,
        orig.Compare3DView,
        coop.CoopTopView,
        coop.Coop3DView,
    ]
    from matplotlib.transforms import Bbox

    def _install_fast_qt_blit(view):
        """High-FPS staggered Qt6 blitting with tight-bbox title padding.

        Redraws only the 1-2 scheduled regions per frame (BlitView's period/offset),
        expands each region's background capture to cover full subplot titles/ticks,
        and blits the full figure bbox once so Windows HiDPI never clips or flickers.
        """
        for _name, arts, _ext, _p, _o in getattr(view, "regions", ()):
            for a in arts:
                a.set_animated(True)

        view._clean_bg = {}
        view._safe_bboxes = {}
        view._full_bg = None
        view.need_full = True

        # Remove BlitView's original bound draw_event callback so it never runs twice
        for cid in list(view.canvas.callbacks.callbacks.get("draw_event", {}).keys()):
            view.canvas.mpl_disconnect(cid)

        def _safe_region_bbox(arts, ext, renderer):
            fb = view.fig.bbox
            eb = view._bbox(ext)
            x0, y0, x1, y1 = eb.x0, eb.y0, eb.x1, eb.y1
            for a in arts:
                try:
                    tb = a.get_tightbbox(renderer)
                except Exception:
                    tb = None
                if tb is None:
                    continue
                # Expand to include full subplot titles & tick labels, without letting 3D axes swallow 2D plots
                if tb.y1 > y1 and (tb.y1 - y1) < 42.0:
                    y1 = tb.y1 + 2.0
                if tb.y0 < y0 and (y0 - tb.y0) < 24.0:
                    y0 = tb.y0 - 2.0
                if tb.x0 < x0 and (x0 - tb.x0) < 24.0:
                    x0 = tb.x0 - 2.0
                if tb.x1 > x1 and (tb.x1 - x1) < 24.0:
                    x1 = tb.x1 + 2.0
            return Bbox.from_extents(
                max(fb.x0, x0), max(fb.y0, y0), min(fb.x1, x1), min(fb.y1, y1)
            )

        def _on_draw(_ev=None):
            c = view.canvas
            renderer = c.get_renderer()
            fb = view.fig.bbox
            view._full_bg = c.copy_from_bbox(fb)
            view._clean_bg = {}
            view._safe_bboxes = {}
            # Draw all regions once to measure actual tight bboxes (incl. titles)
            for name, arts, _ext, _p, _o in view.regions:
                view._update(name)
                for a in arts:
                    view.fig.draw_artist(a)
            raw_boxes = {}
            for name, arts, ext, _p, _o in view.regions:
                raw_boxes[name] = list(_safe_region_bbox(arts, ext, renderer).extents)
            # Prevent vertically stacked regions in the same column from erasing each other's titles/ticks
            names_list = list(raw_boxes.keys())
            for i in range(len(names_list)):
                for j in range(i + 1, len(names_list)):
                    a_box = raw_boxes[names_list[i]]
                    b_box = raw_boxes[names_list[j]]
                    # Check significant horizontal overlap (>40% of min width)
                    ov_x = min(a_box[2], b_box[2]) - max(a_box[0], b_box[0])
                    min_w = max(1.0, min(a_box[2] - a_box[0], b_box[2] - b_box[0]))
                    if ov_x > 0.4 * min_w:
                        # Determine which is upper vs lower by center y
                        cy_a = 0.5 * (a_box[1] + a_box[3])
                        cy_b = 0.5 * (b_box[1] + b_box[3])
                        upper, lower = (a_box, b_box) if cy_a > cy_b else (b_box, a_box)
                        if upper[1] < lower[3]:
                            # Preserve the lower subplot's full title height without clipping
                            upper[1] = lower[3]
            for name, ex in raw_boxes.items():
                view._safe_bboxes[name] = Bbox.from_extents(*ex)
            # Capture clean white background for each safe bbox, then render all regions cleanly
            c.restore_region(view._full_bg)
            for name, sb in view._safe_bboxes.items():
                view._clean_bg[name] = c.copy_from_bbox(sb)
            for name, arts, _ext, _p, _o in view.regions:
                for a in arts:
                    view.fig.draw_artist(a)
            view.bg = view._full_bg

        def _fast_frame():
            c = view.canvas
            if view._full_bg is None or view.need_full or not view._clean_bg:
                view.need_full = False
                c.draw()
                c.blit(view.fig.bbox)
                view.n += 1
                return
            dirty = [
                (name, arts)
                for name, arts, _ext, p, o in view.regions
                if (view.n % p) == (o % p)
            ]
            if not dirty:
                view.n += 1
                return
            for name, arts in dirty:
                bg_reg = view._clean_bg.get(name)
                if bg_reg is not None:
                    c.restore_region(bg_reg)
                view._update(name)
                for a in arts:
                    view.fig.draw_artist(a)
            c.blit(view.fig.bbox)
            view.n += 1

        view._on_draw = _on_draw
        view.canvas.mpl_connect("draw_event", _on_draw)
        view.frame = _fast_frame

    views = []
    for cls in view_classes:
        v = cls(app, nb)
        if hasattr(v, "bar") and isinstance(v.bar, _QtBarFrame):
            v.bar.finalize_bar()
        _install_fast_qt_blit(v)
        views.append(v)
    return views


# ---------------------------------------------------------------------------
# Tab 13: 100% Native PySide6 Outage Experiment Benchmark View
# ---------------------------------------------------------------------------
class QtExperimentView(QWidget):
    """Native Qt6 Monte-Carlo GNSS Outage Experiment runner & visualizer."""

    def __init__(self, app, orig, se_mod, lang: str = "en"):
        super().__init__()
        self.app = app
        self.orig = orig
        self.se = se_mod
        self.lang = lang

        self.rows: list[dict] = []
        self.q: queue.Queue = queue.Queue()
        self.thread: threading.Thread | None = None
        self.pool = None
        self.mgr = None
        self.stop_ev = None
        self._stop = False
        self.truth = None
        self.meta = ""
        self.N = 0
        self.n_done = 0
        self._last_draw = 0.0

        self._build_ui()
        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(120)
        self._poll_timer.timeout.connect(self.poll)
        self._poll_timer.start()

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        # Control card
        ctrl_card = QFrame()
        ctrl_card.setProperty("role", "card")
        cl = QVBoxLayout(ctrl_card)
        cl.setContentsMargins(12, 10, 12, 10)
        cl.setSpacing(6)

        self.lbl_title = QLabel()
        self.lbl_title.setStyleSheet("font-size: 11.5pt; font-weight: 700;")
        self.lbl_sub = QLabel()
        self.lbl_sub.setProperty("role", "muted")
        self.lbl_sub.setWordWrap(True)
        cl.addWidget(self.lbl_title)
        cl.addWidget(self.lbl_sub)

        row1 = QHBoxLayout()
        row1.setSpacing(8)
        self.lbl_dur = QLabel()
        self.ed_dur = QLineEdit("0, 15, 30, 60")
        self.ed_dur.setFixedWidth(130)

        self.lbl_seeds = QLabel()
        self.sp_seeds = QSpinBox()
        self.sp_seeds.setRange(1, 20)
        self.sp_seeds.setValue(2)
        self.sp_seeds.setFixedWidth(60)

        self.lbl_start = QLabel()
        self.ed_start = QLineEdit("240")
        self.ed_start.setFixedWidth(65)

        self.lbl_after = QLabel()
        self.ed_after = QLineEdit("30")
        self.ed_after.setFixedWidth(65)

        self.btn_run = QPushButton()
        self.btn_run.setProperty("role", "primary")
        self.btn_run.clicked.connect(self.run_benchmark)

        self.btn_stop = QPushButton()
        self.btn_stop.setProperty("role", "danger")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self.stop_benchmark)

        self.btn_csv = QPushButton()
        self.btn_csv.setEnabled(False)
        self.btn_csv.clicked.connect(self.save_csv)

        for w in [
            self.lbl_dur, self.ed_dur,
            self.lbl_seeds, self.sp_seeds,
            self.lbl_start, self.ed_start,
            self.lbl_after, self.ed_after,
            self.btn_run, self.btn_stop, self.btn_csv,
        ]:
            row1.addWidget(w)
        row1.addStretch(1)
        cl.addLayout(row1)

        row2 = QHBoxLayout()
        row2.setSpacing(10)
        self.prog = QProgressBar()
        self.prog.setRange(0, 100)
        self.prog.setValue(0)
        self.prog.setFixedWidth(240)
        self.lbl_status = QLabel()
        self.lbl_status.setProperty("role", "muted")
        row2.addWidget(self.prog)
        row2.addWidget(self.lbl_status, 1)
        cl.addLayout(row2)

        root.addWidget(ctrl_card)

        # Charts
        self.fig = Figure(figsize=(11, 4.4), dpi=100, facecolor="white")
        self.axes = [
            self.fig.add_axes([0.055, 0.22, 0.195, 0.68]),
            self.fig.add_axes([0.295, 0.22, 0.195, 0.68]),
            self.fig.add_axes([0.535, 0.22, 0.195, 0.68]),
            self.fig.add_axes([0.775, 0.22, 0.195, 0.68]),
        ]
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.canvas.setMinimumHeight(250)
        root.addWidget(self.canvas, 3)

        # Summary Table
        self.lbl_note = QLabel()
        self.lbl_note.setProperty("role", "muted")
        self.lbl_note.setWordWrap(True)
        root.addWidget(self.lbl_note)

        cols = self.orig.TABLE_COLS
        self.table = QTableWidget(0, len(cols))
        self.table.setAlternatingRowColors(True)
        self.table.setHorizontalHeaderLabels([c[1] for c in cols])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setMinimumHeight(155)
        root.addWidget(self.table, 2)

        self.set_language(self.lang)
        self.draw_results()

    def set_language(self, lang: str):
        self.lang = lang
        t = UI[lang]
        self.lbl_title.setText(t["exp_title"])
        self.lbl_sub.setText(t["exp_sub"])
        self.lbl_dur.setText(t["exp_dur"])
        self.lbl_seeds.setText(t["exp_seeds"])
        self.lbl_start.setText(t["exp_start"])
        self.lbl_after.setText(t["exp_after"])
        self.btn_run.setText(t["exp_run"])
        self.btn_stop.setText(t["exp_stop"])
        self.btn_csv.setText(t["exp_csv"])
        self.lbl_note.setText(t["exp_col_note"])
        if self.thread is None and not self.rows:
            self.lbl_status.setText(t["exp_ready"])
        direction = Qt.LayoutDirection.RightToLeft if lang == "fa" else Qt.LayoutDirection.LeftToRight
        self.lbl_title.setLayoutDirection(direction)
        self.lbl_sub.setLayoutDirection(direction)
        self.lbl_note.setLayoutDirection(direction)

    def frame(self):
        pass

    def on_engine_rebuilt(self):
        pass

    def run_benchmark(self):
        if self.thread is not None:
            return
        try:
            durs = [float(x) for x in self.ed_dur.text().replace(";", ",").split(",") if x.strip()]
            seeds = int(self.sp_seeds.value())
            t_start = float(self.ed_start.text())
            t_after = float(self.ed_after.text())
            if not durs or seeds < 1 or t_start < 10 or t_after < 5:
                raise ValueError("Invalid benchmark parameters.")
        except Exception as exc:
            QMessageBox.warning(self, "Invalid Input", str(exc))
            return

        cfg = copy.deepcopy(self.app.cfg)
        veh = self.app.vehicle
        E = self.app.engine
        pilot_mode = E.W.pilot_mode
        current_on = E.W.current_on
        self.truth = (pilot_mode == "truth")

        lost = self.app.gnss_who()
        jobs, self.N = self.se.experiment_jobs(
            cfg, veh, durs, list(range(1, seeds + 1)), t_start,
            pilot_mode, current_on, t_after, lost=lost,
        )
        self.rows = []
        self.n_done = 0
        self._stop = False
        self.meta = f"{veh}, pilot={pilot_mode}, eskf={cfg['filter'].get('eskf', 0)}"
        self.prog.setRange(0, max(1, self.N))
        self.prog.setValue(0)
        self.btn_run.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.btn_csv.setEnabled(False)
        self.lbl_status.setText(UI[self.lang]["exp_running"].format(done=0, total=self.N))
        self.app.pause_for_batch(True)

        self.mgr = mp.Manager()
        self.stop_ev = self.mgr.Event()
        self.res_q = self.mgr.Queue()
        workers = max(1, min(4, (mp.cpu_count() or 2) - 1))
        self.pool = cf.ProcessPoolExecutor(max_workers=workers)

        def _worker():
            try:
                futs = [self.pool.submit(self.se._exp_job, j, self.stop_ev, self.res_q) for j in jobs]
                for f in cf.as_completed(futs):
                    f.result()
                self.q.put(("done", None))
            except Exception as e:
                self.q.put(("error", str(e)))

        self.thread = threading.Thread(target=_worker, daemon=True)
        self.thread.start()

    def stop_benchmark(self):
        self._stop = True
        if self.stop_ev is not None:
            self.stop_ev.set()

    def shutdown(self):
        self.stop_benchmark()
        if self.pool is not None:
            self.pool.shutdown(wait=False)
            self.pool = None
        if self.mgr is not None:
            try:
                self.mgr.shutdown()
            except Exception:
                pass
            self.mgr = None

    def _drain(self) -> bool:
        new = False
        if not hasattr(self, "res_q") or self.res_q is None:
            return False
        while True:
            try:
                msg = self.res_q.get_nowait()
            except Exception:
                break
            rows = msg[1]
            self.rows += rows
            self.n_done += 1
            self.prog.setValue(self.n_done)
            self.lbl_status.setText(
                UI[self.lang]["exp_running"].format(done=self.n_done, total=self.N)
            )
            new = True
        return new

    def poll(self):
        if self.thread is None:
            return
        if self._drain() and time.perf_counter() - self._last_draw > 1.0:
            self.draw_results()
            self._last_draw = time.perf_counter()
        while not self.q.empty():
            msg = self.q.get()
            self._drain()
            self.thread = None
            if self.pool is not None:
                self.pool.shutdown(wait=False)
                self.pool = None
            if self.mgr is not None:
                try:
                    self.mgr.shutdown()
                except Exception:
                    pass
                self.mgr = None
            self.btn_run.setEnabled(True)
            self.btn_stop.setEnabled(False)
            self.btn_csv.setEnabled(bool(self.rows))
            self.app.pause_for_batch(False)
            if msg[0] == "error":
                self.lbl_status.setText("ERROR: " + str(msg[1]))
            elif self._stop:
                self.lbl_status.setText(UI[self.lang]["exp_stopped"])
            else:
                self.lbl_status.setText(UI[self.lang]["exp_done"].format(total=len(self.rows)))
            self.rows.sort(
                key=lambda r: (self.orig.METHOD_ORDER.index(r["method"]), r["dur"], r["seed"])
            )
            self.draw_results()

    def draw_results(self):
        for ax in self.axes:
            ax.cla()
        truth = self.truth if self.truth is not None else (self.app.engine.W.pilot_mode == "truth")
        titles = [
            "Error at end of outage [m]",
            "Peak error during outage [m]" if truth else "Distance from path at end [m]",
            "Estimate jump at GNSS return [m]",
            "Peak TRUE jerk after return [m/s³]",
        ]
        for ax, t in zip(self.axes, titles):
            ax.set_title(t, loc="left", fontsize=9.0, weight="bold")
            ax.set_xlabel("outage length [s]", fontsize=8.0)
            ax.grid(alpha=0.25)

        self.table.setRowCount(0)
        if not self.rows:
            self.canvas.draw_idle()
            return

        S = self.se.summarize(self.rows)
        meths = [m for m in self.orig.METHOD_ORDER if any(s["method"] == m for s in S)]
        durs = sorted({s["dur"] for s in S})
        x = np.arange(len(durs))
        w = 0.8 / max(1, len(meths))
        a0, a1, a2, a3 = self.axes

        for j, m in enumerate(meths):
            c = self.orig.METHOD_COLOR[m]
            nm = self.orig.METHOD_NAME[m]
            Sm = [s for s in S if s["method"] == m]
            d = np.array([s["dur"] for s in Sm])
            R = [r for r in self.rows if r["method"] == m]
            a0.scatter([r["dur"] for r in R], [r["end_err"] for r in R], color=c, s=16, alpha=0.45)
            a0.plot(d, [s["end_err"] for s in Sm], color=c, lw=2, marker="o", label=f"{nm}: err")
            a0.plot(d, [s["end_2drms"] for s in Sm], color=c, lw=1.2, ls="--", label=f"{nm}: 2DRMS")
            if truth:
                a1.scatter([r["dur"] for r in R], [r["max_err"] for r in R], color=c, s=16, alpha=0.45)
                a1.plot(d, [s["max_err"] for s in Sm], color=c, lw=2, marker="o", label=nm)
            else:
                a1.plot(d, [s["xte_end"] for s in Sm], color=c, lw=2, marker="o", label=f"{nm}: TRUE")
                a1.plot(d, [s["xte_est_end"] for s in Sm], color=c, lw=1.2, ls="--", marker="x", label=f"{nm}: est")
            k = [durs.index(s["dur"]) for s in Sm]
            off = (j - (len(meths) - 1) / 2) * w
            a2.bar(
                x[k] + off,
                [0.0 if not np.isfinite(s.get("jump_m", np.nan)) else s["jump_m"] for s in Sm],
                width=w * 0.92, color=c, label=nm,
            )
            ja = [s["jmax_after"] for s in Sm]
            if np.isfinite(ja).any():
                a3.bar(x[k] + off, np.nan_to_num(ja), width=w * 0.92, color=c, label=nm)

        for a in (a2, a3):
            a.set_xticks(x)
            a.set_xticklabels([f"{dd:.0f}" for dd in durs])
        for a in self.axes:
            a.set_ylim(bottom=0)
            if a.get_legend_handles_labels()[0]:
                a.legend(fontsize=7, frameon=False, loc="best")

        cols = self.orig.TABLE_COLS
        self.table.setRowCount(len(S))
        for r_idx, s in enumerate(S):
            vals = dict(s, method=self.orig.TABLE_METHOD[s["method"]])
            for c_idx, (k, _hdr, fmt) in enumerate(cols):
                item = QTableWidgetItem(fmt.format(vals[k]))
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.table.setItem(r_idx, c_idx, item)

        self.canvas.draw_idle()

    def save_csv(self):
        if not self.rows:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export CSV", "sar_outage_benchmark.csv", "CSV (*.csv)")
        if not path:
            return
        keys = list(self.rows[0].keys())
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(self.rows)
