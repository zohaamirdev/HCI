"""
gui/main_window.py
Main application window — dark futuristic UI using PyQt6.
"""
import sys
import cv2
import numpy as np
from PyQt5.QtWidgets import (
    QMainWindow, QWidget, QHBoxLayout, QVBoxLayout, QLabel,
    QPushButton, QSlider, QCheckBox, QGroupBox, QTabWidget,
    QComboBox, QSpinBox, QDoubleSpinBox, QStatusBar, QFrame,
    QGridLayout, QSizePolicy
)
from PyQt5.QtCore    import Qt, QTimer, pyqtSlot
from PyQt5.QtGui     import QImage, QPixmap, QFont, QColor, QPalette, QIcon

from src.engine import ProcessingEngine
from config.config_manager import load_config, save_config


DARK_STYLE = """
QMainWindow, QWidget {
    background-color: #0d0f14;
    color: #c8d0e0;
    font-family: 'Segoe UI', sans-serif;
    font-size: 13px;
}
QGroupBox {
    border: 1px solid #1e3a5f;
    border-radius: 8px;
    margin-top: 12px;
    padding: 8px;
    color: #5bc8f5;
    font-weight: bold;
    font-size: 12px;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 6px;
}
QPushButton {
    background-color: #112240;
    color: #5bc8f5;
    border: 1px solid #1e3a5f;
    border-radius: 6px;
    padding: 8px 18px;
    font-weight: bold;
}
QPushButton:hover  { background-color: #1a3a6c; border-color: #5bc8f5; }
QPushButton:pressed{ background-color: #0a1628; }
QPushButton#btn_start {
    background-color: #0a3d2e;
    color: #00ffaa;
    border-color: #00ffaa;
    font-size: 14px;
    padding: 10px 24px;
}
QPushButton#btn_start:hover  { background-color: #0d5c44; }
QPushButton#btn_stop {
    background-color: #3d0a0a;
    color: #ff4444;
    border-color: #ff4444;
    font-size: 14px;
    padding: 10px 24px;
}
QPushButton#btn_stop:hover   { background-color: #5c1a1a; }
QSlider::groove:horizontal {
    height: 4px;
    background: #1e3a5f;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    background: #5bc8f5;
    width: 14px; height: 14px;
    margin: -5px 0;
    border-radius: 7px;
}
QSlider::sub-page:horizontal { background: #5bc8f5; border-radius: 2px; }
QCheckBox::indicator { width: 16px; height: 16px; border: 1px solid #1e3a5f; border-radius: 3px; }
QCheckBox::indicator:checked { background: #5bc8f5; }
QTabWidget::pane  { border: 1px solid #1e3a5f; border-radius: 6px; }
QTabBar::tab      { background: #112240; color: #5bc8f5; padding: 8px 18px; border-radius: 4px 4px 0 0; }
QTabBar::tab:selected { background: #1a3a6c; color: #ffffff; }
QLabel#stat_val   { color: #00ffaa; font-weight: bold; font-size: 14px; }
QLabel#stat_label { color: #8899aa; font-size: 11px; }
QStatusBar        { background: #080a10; color: #5bc8f5; border-top: 1px solid #1e3a5f; }
QFrame#divider    { background: #1e3a5f; }
QDoubleSpinBox, QSpinBox, QComboBox {
    background: #112240; color: #c8d0e0;
    border: 1px solid #1e3a5f; border-radius: 4px; padding: 4px;
}
"""


class StatCard(QWidget):
    def __init__(self, label: str, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 8, 12, 8)
        lay.setSpacing(2)
        self.val_lbl = QLabel("—")
        self.val_lbl.setObjectName("stat_val")
        self.val_lbl.setAlignment(Qt.AlignCenter)
        self.lbl = QLabel(label)
        self.lbl.setObjectName("stat_label")
        self.lbl.setAlignment(Qt.AlignCenter)
        lay.addWidget(self.val_lbl)
        lay.addWidget(self.lbl)
        self.setFixedHeight(64)
        self.setStyleSheet("background:#112240; border:1px solid #1e3a5f; border-radius:8px;")

    def set_value(self, v):
        self.val_lbl.setText(str(v))


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AI Hand & Eye HCI Controller")
        self.setMinimumSize(1100, 700)
        self.setStyleSheet(DARK_STYLE)

        self.config  = load_config()
        self.engine  = None
        self._screen = self._get_screen_size()

        self._build_ui()
        self.statusBar().showMessage("Ready — Press START to begin tracking")

    def _get_screen_size(self) -> tuple[int, int]:
        from PyQt5.QtWidgets import QApplication
        screen = QApplication.primaryScreen().geometry()
        return screen.width(), screen.height()

    # ─────────────────────── UI BUILD ────────────────────────
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(12)

        # Left: camera + stats
        left = QVBoxLayout()
        left.setSpacing(10)

        # Camera view
        self.camera_lbl = QLabel()
        self.camera_lbl.setFixedSize(640, 480)
        self.camera_lbl.setStyleSheet(
            "background:#080a10; border:1px solid #1e3a5f; border-radius:8px;")
        self.camera_lbl.setAlignment(Qt.AlignCenter)
        self.camera_lbl.setText("📷  Camera feed will appear here")
        left.addWidget(self.camera_lbl)

        # Stats row
        stats_row = QHBoxLayout()
        self.st_fps     = StatCard("FPS")
        self.st_gesture = StatCard("Gesture")
        self.st_action  = StatCard("Action")
        self.st_source  = StatCard("Source")
        self.st_gaze    = StatCard("Gaze X/Y")
        for w in [self.st_fps, self.st_gesture, self.st_action, self.st_source, self.st_gaze]:
            stats_row.addWidget(w)
        left.addLayout(stats_row)

        # Control buttons
        btn_row = QHBoxLayout()
        self.btn_start = QPushButton("▶  START")
        self.btn_start.setObjectName("btn_start")
        self.btn_start.clicked.connect(self._on_start)
        self.btn_stop  = QPushButton("■  STOP")
        self.btn_stop.setObjectName("btn_stop")
        self.btn_stop.clicked.connect(self._on_stop)
        self.btn_stop.setEnabled(False)
        btn_row.addWidget(self.btn_start)
        btn_row.addWidget(self.btn_stop)
        left.addLayout(btn_row)

        root.addLayout(left, stretch=3)

        # Right: tabs (Settings + Calibration + Gestures guide)
        tabs = QTabWidget()
        tabs.setFixedWidth(360)
        tabs.addTab(self._build_settings_tab(),    "⚙  Settings")
        tabs.addTab(self._build_calibration_tab(), "🎯  Calibration")
        tabs.addTab(self._build_gestures_tab(),    "✋  Gestures")
        root.addWidget(tabs, stretch=0)

    # ─────────────────────── SETTINGS TAB ────────────────────
    def _build_settings_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setSpacing(14)

        # Modules
        mod_box = QGroupBox("Active Modules")
        mod_lay = QVBoxLayout(mod_box)
        self.chk_hand = QCheckBox("Hand Gesture Tracking")
        self.chk_eye  = QCheckBox("Eye Gaze Tracking")
        self.chk_hand.setChecked(self.config["active_modules"]["hand"])
        self.chk_eye.setChecked(self.config["active_modules"]["eye"])
        mod_lay.addWidget(self.chk_hand)
        mod_lay.addWidget(self.chk_eye)
        lay.addWidget(mod_box)

        # Smoothing
        sm_box = QGroupBox("Cursor Smoothing")
        sm_lay = QGridLayout(sm_box)
        sm_lay.addWidget(QLabel("Alpha (speed):"), 0, 0)
        self.sl_alpha = QSlider(Qt.Horizontal)
        self.sl_alpha.setRange(5, 95)
        self.sl_alpha.setValue(int(self.config["smooth_alpha"] * 100))
        self.lbl_alpha = QLabel(f"{self.config['smooth_alpha']:.2f}")
        self.sl_alpha.valueChanged.connect(
            lambda v: self.lbl_alpha.setText(f"{v/100:.2f}"))
        sm_lay.addWidget(self.sl_alpha, 0, 1)
        sm_lay.addWidget(self.lbl_alpha, 0, 2)

        sm_lay.addWidget(QLabel("Hand weight:"), 1, 0)
        self.sl_hw = QSlider(Qt.Horizontal)
        self.sl_hw.setRange(0, 100)
        self.sl_hw.setValue(int(self.config["hand_weight"] * 100))
        self.lbl_hw = QLabel(f"{self.config['hand_weight']:.2f}")
        self.sl_hw.valueChanged.connect(
            lambda v: self.lbl_hw.setText(f"{v/100:.2f}"))
        sm_lay.addWidget(self.sl_hw, 1, 1)
        sm_lay.addWidget(self.lbl_hw, 1, 2)
        lay.addWidget(sm_box)

        # Click settings
        clk_box = QGroupBox("Click Settings")
        clk_lay = QGridLayout(clk_box)
        clk_lay.addWidget(QLabel("Cooldown (s):"), 0, 0)
        self.sp_cooldown = QDoubleSpinBox()
        self.sp_cooldown.setRange(0.2, 2.0)
        self.sp_cooldown.setSingleStep(0.1)
        self.sp_cooldown.setValue(self.config["click_cooldown"])
        clk_lay.addWidget(self.sp_cooldown, 0, 1)

        self.chk_dwell = QCheckBox("Enable Dwell Click")
        self.chk_dwell.setChecked(self.config["dwell_enabled"])
        clk_lay.addWidget(self.chk_dwell, 1, 0, 1, 2)

        clk_lay.addWidget(QLabel("Dwell time (s):"), 2, 0)
        self.sp_dwell = QDoubleSpinBox()
        self.sp_dwell.setRange(0.5, 5.0)
        self.sp_dwell.setSingleStep(0.25)
        self.sp_dwell.setValue(self.config["dwell_seconds"])
        clk_lay.addWidget(self.sp_dwell, 2, 1)
        lay.addWidget(clk_box)

        # Camera
        cam_box = QGroupBox("Camera")
        cam_lay = QHBoxLayout(cam_box)
        cam_lay.addWidget(QLabel("Index:"))
        self.sp_cam = QSpinBox()
        self.sp_cam.setRange(0, 9)
        self.sp_cam.setValue(self.config["camera_index"])
        cam_lay.addWidget(self.sp_cam)
        lay.addWidget(cam_box)

        # Save
        btn_save = QPushButton("💾  Save Settings")
        btn_save.clicked.connect(self._on_save)
        lay.addWidget(btn_save)
        lay.addStretch()
        return w

    # ─────────────────────── CALIBRATION TAB ─────────────────
    def _build_calibration_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setSpacing(12)

        info = QLabel(
            "Eye gaze calibration adjusts the mapping between\n"
            "your iris position and screen coordinates.\n\n"
            "Look at each corner of your screen, then adjust\n"
            "the sliders until cursor tracks accurately."
        )
        info.setWordWrap(True)
        info.setStyleSheet("color:#8899aa; font-size:12px;")
        lay.addWidget(info)

        cal_box = QGroupBox("Gaze Calibration Range")
        cal_lay = QGridLayout(cal_box)
        cal = self.config["gaze_calibration"]

        def make_slider(val, mn=0, mx=100):
            s = QSlider(Qt.Horizontal)
            s.setRange(mn, mx)
            s.setValue(int(val * 100))
            return s

        self.cal_min_x = make_slider(cal["min_x"])
        self.cal_max_x = make_slider(cal["max_x"])
        self.cal_min_y = make_slider(cal["min_y"])
        self.cal_max_y = make_slider(cal["max_y"])

        for row, (lbl, sl) in enumerate([
            ("Min X:", self.cal_min_x), ("Max X:", self.cal_max_x),
            ("Min Y:", self.cal_min_y), ("Max Y:", self.cal_max_y),
        ]):
            cal_lay.addWidget(QLabel(lbl), row, 0)
            cal_lay.addWidget(sl, row, 1)
        lay.addWidget(cal_box)

        btn_apply = QPushButton("✅  Apply Calibration")
        btn_apply.clicked.connect(self._apply_calibration)
        lay.addWidget(btn_apply)

        btn_reset = QPushButton("↺  Reset to Defaults")
        btn_reset.clicked.connect(self._reset_calibration)
        lay.addWidget(btn_reset)
        lay.addStretch()
        return w

    # ─────────────────────── GESTURES TAB ────────────────────
    def _build_gestures_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setSpacing(8)
        lay.addWidget(QLabel("<b>Hand Gestures</b>"))

        gestures = [
            ("☝️  Index finger up",       "Move cursor"),
            ("✌️  Index + Middle (V)",     "Left Click"),
            ("🤌  Thumb + Index Pinch",   "Right Click"),
            ("🖐️  All fingers up",        "Scroll mode"),
            ("✊  Fist",                  "Stop / Freeze"),
        ]
        for gesture, action in gestures:
            row = QHBoxLayout()
            g_lbl = QLabel(gesture)
            g_lbl.setFixedWidth(180)
            a_lbl = QLabel(action)
            a_lbl.setStyleSheet("color:#00ffaa; font-weight:bold;")
            row.addWidget(g_lbl)
            row.addWidget(QLabel("→"))
            row.addWidget(a_lbl)
            lay.addLayout(row)

        div = QFrame()
        div.setObjectName("divider")
        div.setFixedHeight(1)
        lay.addWidget(div)

        lay.addWidget(QLabel("<b>Eye Actions</b>"))
        eye_gestures = [
            ("😉  Wink / Blink (both)", "Left Click"),
            ("👁️  Gaze movement",      "Assist cursor"),
        ]
        for gesture, action in eye_gestures:
            row = QHBoxLayout()
            g_lbl = QLabel(gesture)
            g_lbl.setFixedWidth(180)
            a_lbl = QLabel(action)
            a_lbl.setStyleSheet("color:#5bc8f5; font-weight:bold;")
            row.addWidget(g_lbl)
            row.addWidget(QLabel("→"))
            row.addWidget(a_lbl)
            lay.addLayout(row)

        lay.addStretch()
        return w

    # ─────────────────────── SLOTS ───────────────────────────
    def _on_start(self):
        self._on_save()
        self.engine = ProcessingEngine(self.config, *self._screen)
        self.engine.frame_ready.connect(self._update_frame)
        self.engine.status_ready.connect(self._update_status)
        self.engine.start()
        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.statusBar().showMessage("🟢  Tracking active")

    def _on_stop(self):
        if self.engine:
            self.engine.stop()
            self.engine = None
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.camera_lbl.setText("📷  Camera feed will appear here")
        self.statusBar().showMessage("⏹  Tracking stopped")

    def _on_save(self):
        self.config["smooth_alpha"]          = self.sl_alpha.value() / 100
        self.config["hand_weight"]           = self.sl_hw.value() / 100
        self.config["click_cooldown"]        = self.sp_cooldown.value()
        self.config["dwell_enabled"]         = self.chk_dwell.isChecked()
        self.config["dwell_seconds"]         = self.sp_dwell.value()
        self.config["camera_index"]          = self.sp_cam.value()
        self.config["active_modules"]["hand"]= self.chk_hand.isChecked()
        self.config["active_modules"]["eye"] = self.chk_eye.isChecked()
        save_config(self.config)
        if self.engine:
            self.engine.update_config(self.config)
        self.statusBar().showMessage("✅  Settings saved", 3000)

    def _apply_calibration(self):
        cal = {
            "min_x": self.cal_min_x.value() / 100,
            "max_x": self.cal_max_x.value() / 100,
            "min_y": self.cal_min_y.value() / 100,
            "max_y": self.cal_max_y.value() / 100,
        }
        self.config["gaze_calibration"] = cal
        save_config(self.config)
        if self.engine:
            self.engine.eye_trk.set_calibration(**cal)
        self.statusBar().showMessage("🎯  Calibration applied", 3000)

    def _reset_calibration(self):
        defaults = {"min_x": 0.35, "max_x": 0.65, "min_y": 0.30, "max_y": 0.70}
        self.cal_min_x.setValue(35)
        self.cal_max_x.setValue(65)
        self.cal_min_y.setValue(30)
        self.cal_max_y.setValue(70)
        self.config["gaze_calibration"] = defaults
        save_config(self.config)
        self.statusBar().showMessage("↺  Calibration reset", 3000)

    @pyqtSlot(np.ndarray)
    def _update_frame(self, frame: np.ndarray):
        h, w, ch = frame.shape
        frame_rgb = frame[..., ::-1].copy()
        img = QImage(frame_rgb.data, w, h, ch * w, QImage.Format_RGB888)
        self.camera_lbl.setPixmap(
            QPixmap.fromImage(img).scaled(
                640, 480,
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation
            )
        )

    @pyqtSlot(dict)
    def _update_status(self, status: dict):
        if "error" in status:
            self.statusBar().showMessage(f"❌  {status['error']}")
            return
        self.st_fps.set_value(status.get("fps", "—"))
        self.st_gesture.set_value(status.get("gesture", "—"))
        self.st_action.set_value(status.get("action", "—"))
        self.st_source.set_value(status.get("source", "—"))
        gx = status.get("gaze_x", "—")
        gy = status.get("gaze_y", "—")
        self.st_gaze.set_value(f"{gx}, {gy}")

    def closeEvent(self, event):
        self._on_stop()
        event.accept()
