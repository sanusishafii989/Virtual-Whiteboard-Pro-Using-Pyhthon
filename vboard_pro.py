"""
╔══════════════════════════════════════════════════════════════╗
║          VBoard Pro — Advanced Hand-Tracked Whiteboard       ║
║  Built upon fearlesstilted/vboard with major enhancements:   ║
║   • Threaded camera (zero blocking I/O)                      ║
║   • Undo / Redo stack (40 levels)                            ║
║   • On-screen toolbar (hover or pinch to activate)           ║
║   • Tools: Pen, Marker, Highlighter, Line, Rect, Circle      ║
║   • 8-colour palette + eraser with live-size ring            ║
║   • Velocity-aware EMA cursor smoothing                      ║
║   • Shape preview on temp layer                              ║
║   • Pinch gesture (thumb ↔ index) to interact with toolbar   ║
║   • 2-finger (index+middle) = erase                          ║
║   • 1-finger (index only) = draw                             ║
╚══════════════════════════════════════════════════════════════╝
"""

import os
import sys
import time
import threading
import logging
import urllib.request
import traceback
from collections import deque
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass, field
from typing import Tuple, List, Optional, Dict, Deque, Any

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# ──────────────────────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="[%(levelname)s] %(asctime)s – %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("vboard")
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")

# ──────────────────────────────────────────────────────────────
# Types
# ──────────────────────────────────────────────────────────────
BGR   = Tuple[int, int, int]
Pt    = Tuple[int, int]
Pts   = List[Pt]

# ──────────────────────────────────────────────────────────────
# Window / Camera
# ──────────────────────────────────────────────────────────────
WIN_W: int        = 1280
WIN_H: int        = 720
DETECT_W: int     = 480      # width of small frame sent to MediaPipe
TARGET_FPS: int   = 30
CAM_INDEX: int    = 0

# ──────────────────────────────────────────────────────────────
# Smoothing
# ──────────────────────────────────────────────────────────────
EMA_ALPHA: float  = 0.42    # higher = more responsive, more jitter
VEL_ALPHA: float  = 0.25    # how fast velocity estimate tracks

# ──────────────────────────────────────────────────────────────
# Gesture thresholds
# ──────────────────────────────────────────────────────────────
FINGER_UP_GAP: int      = 16    # px above PIP joint to call finger "up"
PINCH_RATIO: float      = 0.08  # thumb-index dist / wrist-middle dist
HOVER_FRAMES: int       = 10    # frames to hover toolbar button before firing

# ──────────────────────────────────────────────────────────────
# Canvas / Undo
# ──────────────────────────────────────────────────────────────
MAX_UNDO: int     = 40
TOOLBAR_H: int    = 78

# ──────────────────────────────────────────────────────────────
# Colour palette  (name, BGR)
# ──────────────────────────────────────────────────────────────
PALETTE: List[Tuple[str, BGR]] = [
    ("White",   (235, 235, 235)),
    ("Red",     (30,  40,  220)),
    ("Orange",  (0,  145,  255)),
    ("Yellow",  (0,  220,  220)),
    ("Green",   (40, 200,   40)),
    ("Cyan",    (200, 210,   0)),
    ("Blue",    (210,  80,   0)),
    ("Magenta", (200,   0,  200)),
]

# ──────────────────────────────────────────────────────────────
# MediaPipe model
# ──────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "hand_landmarker.task"
MODEL_URL  = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

TOOLS: List[str] = ["PEN", "MARKER", "HIGHLIGHT", "LINE", "RECT", "CIRCLE"]
TOOL_LABELS: Dict[str, str] = {
    "PEN": "PEN", "MARKER": "MKR", "HIGHLIGHT": "HLT",
    "LINE": "LINE", "RECT": "RECT", "CIRCLE": "CIRC",
}


# ══════════════════════════════════════════════════════════════
# Data classes
# ══════════════════════════════════════════════════════════════

@dataclass
class Gesture:
    mode: str = "IDLE"   # IDLE | DRAW | ERASE | PINCH
    index_up: bool = False
    middle_up: bool = False
    pinch: bool = False
    tip: np.ndarray = field(default_factory=lambda: np.zeros(2, np.float32))


@dataclass
class Tool:
    name:        str = "PEN"
    color_idx:   int = 0
    brush_size:  int = 7
    eraser_size: int = 44


# ══════════════════════════════════════════════════════════════
# Cursor smoother  (EMA + velocity prediction)
# ══════════════════════════════════════════════════════════════

class CursorSmoother:
    def __init__(self, alpha: float = EMA_ALPHA, vel_alpha: float = VEL_ALPHA):
        self._alpha = alpha
        self._va    = vel_alpha
        self._pos:  Optional[np.ndarray] = None
        self._vel:  np.ndarray           = np.zeros(2, np.float32)

    def update(self, raw: Pt) -> Pt:
        pt = np.array(raw, np.float32)
        if self._pos is None:
            self._pos = pt.copy()
            return raw
        predicted   = self._pos + self._vel
        self._pos   = predicted * (1 - self._alpha) + pt * self._alpha
        new_vel     = pt - self._pos
        self._vel   = self._vel * (1 - self._va) + new_vel * self._va
        return (int(self._pos[0]), int(self._pos[1]))

    def reset(self):
        self._pos = None
        self._vel = np.zeros(2, np.float32)


# ══════════════════════════════════════════════════════════════
# Threaded camera capture
# ══════════════════════════════════════════════════════════════

class Camera:
    """Non-blocking frame reader — always returns the freshest frame."""

    def __init__(self, idx: int = CAM_INDEX, w: int = WIN_W, h: int = WIN_H):
        self._cap = cv2.VideoCapture(idx)
        self._cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        self._cap.set(cv2.CAP_PROP_FPS, TARGET_FPS)
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        ok, frame = self._cap.read()
        if not ok:
            raise RuntimeError("Could not open webcam.")
        self._frame = frame
        self._lock  = threading.Lock()
        self._alive = True
        t = threading.Thread(target=self._loop, daemon=True)
        t.start()
        log.info(f"Camera up  {frame.shape[1]}×{frame.shape[0]}")

    def _loop(self):
        while self._alive:
            ok, f = self._cap.read()
            if ok:
                with self._lock:
                    self._frame = f

    def read(self) -> np.ndarray:
        with self._lock:
            return self._frame.copy()

    def release(self):
        self._alive = False
        self._cap.release()


# ══════════════════════════════════════════════════════════════
# On-screen Toolbar
# ══════════════════════════════════════════════════════════════

_SWATCH_W  = 54
_TOOL_W    = 66
_BTN_H     = TOOLBAR_H - 18
_PAD       = 4

class Toolbar:
    """
    Horizontal strip at the bottom of the frame.
    Hover the index fingertip OR pinch over a button for HOVER_FRAMES to fire.
    """

    def __init__(self, w: int, h: int):
        self.w, self.h = w, h
        self.y0 = h - TOOLBAR_H
        self._hover: Dict[int, int] = {}
        self._buttons: List[Dict] = []
        self._build()

    # ── layout ──────────────────────────────────────────────
    def _build(self):
        btns  = self._buttons
        bid   = 0
        y0, y1 = self.y0 + 9, self.y0 + 9 + _BTN_H
        x = 10

        # colour swatches
        for i, (name, bgr) in enumerate(PALETTE):
            btns.append(dict(id=bid, rect=(x, y0, x + _SWATCH_W, y1),
                             action="COLOR", data=i, color=bgr, label=""))
            x += _SWATCH_W + _PAD
            bid += 1

        x += 12  # divider gap

        # tool buttons
        for tool_name in TOOLS:
            btns.append(dict(id=bid, rect=(x, y0, x + _TOOL_W, y1),
                             action="TOOL", data=tool_name, color=None,
                             label=TOOL_LABELS[tool_name]))
            x += _TOOL_W + _PAD
            bid += 1

        # right-aligned action buttons
        rx = self.w - 10
        for act, lbl in reversed([("UNDO", "UNDO"), ("REDO", "REDO"),
                                   ("CLEAR", "CLR"),  ("SAVE", "SAVE")]):
            btns.append(dict(id=bid, rect=(rx - 68, y0, rx, y1),
                             action=act, data=None, color=None, label=lbl))
            rx -= 74
            bid += 1

    # ── hit-test ────────────────────────────────────────────
    def hit(self, pt: Pt) -> Optional[Dict]:
        x, y = pt
        for b in self._buttons:
            x0, y0, x1, y1 = b["rect"]
            if x0 <= x <= x1 and y0 <= y <= y1:
                return b
        return None

    # ── hover update (returns button if activated) ──────────
    def tick(self, cursor: Pt) -> Optional[Dict]:
        btn = self.hit(cursor)
        for k in list(self._hover):
            if btn is None or k != btn["id"]:
                self._hover[k] = 0
        if btn is None:
            return None
        bid = btn["id"]
        self._hover[bid] = self._hover.get(bid, 0) + 1
        if self._hover[bid] >= HOVER_FRAMES:
            self._hover[bid] = 0
            return btn
        return None

    def hover_progress(self, btn: Dict) -> float:
        return self._hover.get(btn["id"], 0) / HOVER_FRAMES

    # ── render ──────────────────────────────────────────────
    def draw(self, frame: np.ndarray, tool: Tool, cursor: Optional[Pt]):
        ov = frame.copy()
        cv2.rectangle(ov, (0, self.y0), (self.w, self.h), (18, 18, 18), -1)
        cv2.addWeighted(ov, 0.84, frame, 0.16, 0, frame)
        cv2.line(frame, (0, self.y0), (self.w, self.y0), (55, 55, 55), 1)

        hovered_btn = self.hit(cursor) if cursor else None

        for b in self._buttons:
            x0, y0, x1, y1 = b["rect"]
            prog = self.hover_progress(b)

            if b["action"] == "COLOR":
                active  = tool.color_idx == b["data"]
                bgr     = b["color"]
                cv2.rectangle(frame, (x0, y0), (x1, y1), bgr, -1)
                border  = (255, 255, 255) if active else (70, 70, 70)
                bw      = 3 if active else 1
                cv2.rectangle(frame, (x0, y0), (x1, y1), border, bw)
            else:
                active  = b["action"] == "TOOL" and tool.name == b["data"]
                bg      = (45, 95, 170) if active else (38, 38, 38)
                cv2.rectangle(frame, (x0, y0), (x1, y1), bg, -1)
                cv2.rectangle(frame, (x0, y0), (x1, y1), (72, 72, 72), 1)
                lbl = b["label"]
                tw, th = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.41, 1)[0]
                cx = x0 + (x1 - x0 - tw) // 2
                cy = y0 + (y1 - y0 + th) // 2
                cv2.putText(frame, lbl, (cx, cy), cv2.FONT_HERSHEY_SIMPLEX,
                            0.41, (215, 215, 215), 1, cv2.LINE_AA)

            # hover progress bar
            if prog > 0:
                pw = int((x1 - x0) * prog)
                cv2.rectangle(frame, (x0, y1 - 4), (x0 + pw, y1),
                              (0, 200, 255), -1)

            # glow for hovered button
            if hovered_btn and hovered_btn["id"] == b["id"]:
                cv2.rectangle(frame, (x0 - 1, y0 - 1), (x1 + 1, y1 + 1),
                              (0, 200, 255), 2)


# ══════════════════════════════════════════════════════════════
# Canvas manager (undo / redo)
# ══════════════════════════════════════════════════════════════

class Canvas:
    def __init__(self, w: int, h: int):
        self.w, self.h = w, h
        self.layer  = np.zeros((h, w, 3), np.uint8)   # permanent strokes
        self.temp   = np.zeros((h, w, 3), np.uint8)   # shape preview
        self._undo: Deque[np.ndarray] = deque(maxlen=MAX_UNDO)
        self._redo: Deque[np.ndarray] = deque(maxlen=MAX_UNDO)

    def snapshot(self):
        self._undo.append(self.layer.copy())
        self._redo.clear()

    def undo(self):
        if self._undo:
            self._redo.append(self.layer.copy())
            self.layer = self._undo.pop()
            log.info("Undo")

    def redo(self):
        if self._redo:
            self._undo.append(self.layer.copy())
            self.layer = self._redo.pop()
            log.info("Redo")

    def clear(self):
        self.snapshot()
        self.layer[:] = 0

    def composite(self) -> np.ndarray:
        out  = self.layer.copy()
        mask = cv2.threshold(cv2.cvtColor(self.temp, cv2.COLOR_BGR2GRAY),
                             1, 255, cv2.THRESH_BINARY)[1]
        out[mask > 0] = self.temp[mask > 0]
        return out


# ══════════════════════════════════════════════════════════════
# Drawing engine
# ══════════════════════════════════════════════════════════════

class DrawEngine:
    def __init__(self, canvas: Canvas):
        self._cv       = canvas
        self._prev: Optional[Pt]  = None
        self._start: Optional[Pt] = None

    # ── freehand strokes ────────────────────────────────────
    def begin(self, pt: Pt):
        self._start = pt
        self._prev  = pt
        self._cv.snapshot()

    def stroke(self, pt: Pt, tool: Tool):
        if self._prev is None:
            self._prev = pt
            return
        color = PALETTE[tool.color_idx][1]
        if tool.name == "PEN":
            cv2.line(self._cv.layer, self._prev, pt,
                     color, tool.brush_size, cv2.LINE_AA)
        elif tool.name == "MARKER":
            cv2.line(self._cv.layer, self._prev, pt,
                     color, tool.brush_size * 4, cv2.LINE_AA)
        elif tool.name == "HIGHLIGHT":
            ov = self._cv.layer.copy()
            cv2.line(ov, self._prev, pt, color, tool.brush_size * 6, cv2.LINE_AA)
            cv2.addWeighted(ov, 0.30, self._cv.layer, 0.70, 0, self._cv.layer)
        self._prev = pt

    # ── shape preview ────────────────────────────────────────
    def preview(self, pt: Pt, tool: Tool):
        if self._start is None:
            return
        self._cv.temp[:] = 0
        color = PALETTE[tool.color_idx][1]
        s, e, bz = self._start, pt, tool.brush_size
        if tool.name == "LINE":
            cv2.line(self._cv.temp, s, e, color, bz, cv2.LINE_AA)
        elif tool.name == "RECT":
            cv2.rectangle(self._cv.temp, s, e, color, bz)
        elif tool.name == "CIRCLE":
            cx = (s[0] + e[0]) // 2
            cy = (s[1] + e[1]) // 2
            rx = max(abs(e[0] - s[0]) // 2, 1)
            ry = max(abs(e[1] - s[1]) // 2, 1)
            cv2.ellipse(self._cv.temp, (cx, cy), (rx, ry),
                        0, 0, 360, color, bz, cv2.LINE_AA)

    def commit_shape(self, pt: Pt, tool: Tool):
        self.preview(pt, tool)
        mask = cv2.threshold(cv2.cvtColor(self._cv.temp, cv2.COLOR_BGR2GRAY),
                             1, 255, cv2.THRESH_BINARY)[1]
        self._cv.layer[mask > 0] = self._cv.temp[mask > 0]
        self.end()

    # ── erase ────────────────────────────────────────────────
    def erase(self, pt: Pt, size: int):
        cv2.circle(self._cv.layer, pt, size, (0, 0, 0), -1, cv2.LINE_AA)

    def end(self):
        self._prev  = None
        self._start = None
        self._cv.temp[:] = 0

    @property
    def is_shape_tool(self) -> bool:
        return False   # set from outside

    @property
    def shape_started(self) -> bool:
        return self._start is not None


# ══════════════════════════════════════════════════════════════
# Gesture classifier
# ══════════════════════════════════════════════════════════════

def _up(pts: Pts, tip: int, pip: int) -> bool:
    return pts[tip][1] < pts[pip][1] - FINGER_UP_GAP


def _dist(a: Pt, b: Pt) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def classify(pts: Pts) -> Gesture:
    idx_up  = _up(pts, 8,  6)
    mid_up  = _up(pts, 12, 10)
    ring_up = _up(pts, 16, 14)
    # normalised pinch distance
    ref     = max(_dist(pts[0], pts[9]), 1.0)
    pinch   = _dist(pts[4], pts[8]) / ref < PINCH_RATIO

    if pinch:
        mode = "PINCH"
    elif idx_up and mid_up and ring_up:
        mode = "IDLE"
    elif idx_up and mid_up:
        mode = "ERASE"
    elif idx_up:
        mode = "DRAW"
    else:
        mode = "IDLE"

    return Gesture(mode=mode, index_up=idx_up, middle_up=mid_up,
                   pinch=pinch, tip=np.array(pts[8], np.float32))


def extract_pts(lm: Any, w: int, h: int) -> Pts:
    return [(int(np.clip(p.x * w, 0, w - 1)),
             int(np.clip(p.y * h, 0, h - 1))) for p in lm]


# ══════════════════════════════════════════════════════════════
# HUD
# ══════════════════════════════════════════════════════════════

MODE_CLR: Dict[str, BGR] = {
    "DRAW":  (0, 255, 120),
    "ERASE": (30,  80, 255),
    "PINCH": (255, 200,  0),
    "IDLE":  (130, 130, 130),
}

def draw_hud(frame: np.ndarray, tool: Tool, g: Gesture, fps: float):
    ov = frame.copy()
    cv2.rectangle(ov, (8, 8), (400, 95), (10, 10, 10), -1)
    cv2.addWeighted(ov, 0.72, frame, 0.28, 0, frame)

    col_name, bgr = PALETTE[tool.color_idx]
    mc = MODE_CLR.get(g.mode, (200, 200, 200))
    cv2.putText(frame, f"FPS: {fps:5.1f}   MODE: {g.mode}",
                (22, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.60, mc, 1, cv2.LINE_AA)
    cv2.circle(frame, (30, 65), 10, bgr, -1)
    cv2.putText(frame, f"{col_name}  |  {tool.name}  |  brush:{tool.brush_size}px",
                (50, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (180, 180, 180), 1, cv2.LINE_AA)
    cv2.putText(frame,
                "[/] brush   ,/. eraser   1-8 color   T tool   U undo   Z redo   C clear   S save   Q quit",
                (10, WIN_H - TOOLBAR_H - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.32, (90, 90, 90), 1, cv2.LINE_AA)


def draw_cursor(frame: np.ndarray, pt: Pt, g: Gesture, tool: Tool):
    if g.mode == "ERASE":
        cv2.circle(frame, pt, tool.eraser_size, (30, 80, 220), 2, cv2.LINE_AA)
        cv2.circle(frame, pt, 3, (30, 80, 220), -1)
    elif g.mode == "DRAW":
        bgr = PALETTE[tool.color_idx][1]
        cv2.circle(frame, pt, max(tool.brush_size, 4), bgr, 2, cv2.LINE_AA)
    elif g.mode == "PINCH":
        cv2.drawMarker(frame, pt, (0, 210, 255),
                       cv2.MARKER_CROSS, 22, 2, cv2.LINE_AA)
    else:
        cv2.circle(frame, pt, 7, (160, 160, 160), 1, cv2.LINE_AA)


def draw_landmarks(frame: np.ndarray, pts: Pts):
    CONNECTIONS = [
        (0,1),(1,2),(2,3),(3,4),
        (0,5),(5,6),(6,7),(7,8),
        (5,9),(9,10),(10,11),(11,12),
        (9,13),(13,14),(14,15),(15,16),
        (13,17),(17,18),(18,19),(19,20),(0,17),
    ]
    for a, b in CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (0, 180, 0), 1, cv2.LINE_AA)
    for i, p in enumerate(pts):
        r = 5 if i in (4, 8) else 3
        cv2.circle(frame, p, r, (0, 255, 80), -1)


# ══════════════════════════════════════════════════════════════
# Model helpers
# ══════════════════════════════════════════════════════════════

def ensure_model():
    if MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 1024:
        return
    log.info("Downloading MediaPipe hand model …")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    log.info("Model ready.")


def make_detector() -> vision.HandLandmarker:
    opts = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.55,
        min_hand_presence_confidence=0.50,
        min_tracking_confidence=0.50,
    )
    return vision.HandLandmarker.create_from_options(opts)


# ══════════════════════════════════════════════════════════════
# Main application
# ══════════════════════════════════════════════════════════════

class VBoardPro:

    def __init__(self):
        ensure_model()
        self.detector  = make_detector()
        self.cam       = Camera()
        self.canvas    = Canvas(WIN_W, WIN_H)
        self.engine    = DrawEngine(self.canvas)
        self.toolbar   = Toolbar(WIN_W, WIN_H)
        self.tool      = Tool()
        self.smoother  = CursorSmoother()
        self.gesture   = Gesture()

        self._drawing  = False
        self._shape_tools = {"LINE", "RECT", "CIRCLE"}

        self._fps_buf: Deque[float] = deque(maxlen=30)
        self._last_t   = time.monotonic()

        self._show_hud       = True
        self._show_landmarks = False

    # ── run loop ─────────────────────────────────────────────
    def run(self):
        cv2.namedWindow("VBoard Pro", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("VBoard Pro", WIN_W, WIN_H)
        log.info("VBoard Pro running.  Press Q or Esc to quit.")

        while True:
            raw   = self.cam.read()
            frame = cv2.resize(cv2.flip(raw, 1), (WIN_W, WIN_H))

            # ── hand detection on scaled-down frame ───────────
            dh    = int(WIN_H * DETECT_W / WIN_W)
            small = cv2.resize(frame, (DETECT_W, dh))
            rgb   = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = self.detector.detect_for_video(
                mp_img, int(time.monotonic() * 1000))

            hand_pts: List[Pts] = [
                extract_pts(lm, WIN_W, WIN_H)
                for lm in result.hand_landmarks
            ]

            cursor: Optional[Pt] = None

            if hand_pts:
                pts            = hand_pts[0]
                self.gesture   = classify(pts)
                raw_cursor     = (int(pts[8][0]), int(pts[8][1]))
                cursor         = self.smoother.update(raw_cursor)
                self._dispatch(cursor)
                if self._show_landmarks:
                    draw_landmarks(frame, pts)
            else:
                if self._drawing:
                    self._end_draw(cursor=(0, 0))
                self.gesture = Gesture()
                self.smoother.reset()

            # ── compose frame ─────────────────────────────────
            comp   = self.canvas.composite()
            mask   = cv2.threshold(cv2.cvtColor(comp, cv2.COLOR_BGR2GRAY),
                                   1, 255, cv2.THRESH_BINARY)[1]
            out    = frame.copy()
            blend  = cv2.addWeighted(frame, 0.22, comp, 0.88, 0)
            out[mask > 0] = blend[mask > 0]

            self.toolbar.draw(out, self.tool, cursor)

            if self._show_hud:
                now = time.monotonic()
                self._fps_buf.append(1.0 / max(now - self._last_t, 1e-6))
                self._last_t = now
                draw_hud(out, self.tool, self.gesture,
                         float(np.mean(self._fps_buf)))

            if cursor:
                draw_cursor(out, cursor, self.gesture, self.tool)

            cv2.imshow("VBoard Pro", out)
            if not self._key(cv2.waitKey(1) & 0xFF):
                break

        self._shutdown()

    # ── gesture dispatch ──────────────────────────────────────
    def _dispatch(self, cursor: Pt):
        in_tb = cursor[1] >= self.toolbar.y0

        if in_tb:
            # toolbar interaction — pinch fires immediately, hover counts
            if self.gesture.mode == "PINCH":
                btn = self.toolbar.hit(cursor)
                if btn:
                    self._fire(btn)
            else:
                fired = self.toolbar.tick(cursor)
                if fired:
                    self._fire(fired)
            if self._drawing:
                self._end_draw(cursor)
        else:
            # clear hover counts when leaving toolbar
            self.toolbar._hover.clear()
            self._process_draw(cursor)

    def _process_draw(self, cursor: Pt):
        g = self.gesture
        is_shape = self.tool.name in self._shape_tools

        if g.mode == "DRAW":
            if not self._drawing:
                self.engine.begin(cursor)
                self._drawing = True
            if is_shape:
                self.engine.preview(cursor, self.tool)
            else:
                self.engine.stroke(cursor, self.tool)

        elif g.mode == "ERASE":
            if self._drawing:
                self._end_draw(cursor)
            self.engine.erase(cursor, self.tool.eraser_size)

        else:  # IDLE / PINCH
            if self._drawing:
                self._end_draw(cursor)

    def _end_draw(self, cursor: Pt):
        if self.tool.name in self._shape_tools and self.engine.shape_started:
            self.engine.commit_shape(cursor, self.tool)
        else:
            self.engine.end()
        self._drawing = False

    # ── toolbar action handler ───────────────────────────────
    def _fire(self, btn: Dict):
        act = btn["action"]
        if act == "COLOR":
            self.tool.color_idx = btn["data"]
        elif act == "TOOL":
            self.tool.name = btn["data"]
            if self._drawing:
                self.engine.end()
                self._drawing = False
        elif act == "UNDO":
            self.canvas.undo()
        elif act == "REDO":
            self.canvas.redo()
        elif act == "CLEAR":
            self.canvas.clear()
        elif act == "SAVE":
            self._save()

    # ── keyboard ─────────────────────────────────────────────
    def _key(self, k: int) -> bool:
        if k in (27, ord("q")):
            return False
        if   k == ord("u"):  self.canvas.undo()
        elif k == ord("z"):  self.canvas.redo()
        elif k == ord("c"):  self.canvas.clear()
        elif k == ord("s"):  self._save()
        elif k == ord("h"):  self._show_hud = not self._show_hud
        elif k == ord("l"):  self._show_landmarks = not self._show_landmarks
        elif k == ord("["):  self.tool.brush_size  = max(2,  self.tool.brush_size  - 2)
        elif k == ord("]"):  self.tool.brush_size  = min(60, self.tool.brush_size  + 2)
        elif k == ord(","):  self.tool.eraser_size = max(10, self.tool.eraser_size - 5)
        elif k == ord("."):  self.tool.eraser_size = min(120, self.tool.eraser_size + 5)
        elif ord("1") <= k <= ord("8"):
            self.tool.color_idx = k - ord("1")
        elif k == ord("t"):
            idx = TOOLS.index(self.tool.name) if self.tool.name in TOOLS else 0
            self.tool.name = TOOLS[(idx + 1) % len(TOOLS)]
        return True

    # ── save ─────────────────────────────────────────────────
    def _save(self):
        out = BASE_DIR / "captures"
        out.mkdir(exist_ok=True)
        p = out / f"vboard_{datetime.now():%Y%m%d_%H%M%S}.png"
        cv2.imwrite(str(p), self.canvas.layer)
        log.info(f"Saved → {p.name}")

    def _shutdown(self):
        log.info("Shutting down …")
        self.cam.release()
        self.detector.close()
        cv2.destroyAllWindows()


# ══════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    try:
        VBoardPro().run()
    except cv2.error as e:
        log.critical(f"OpenCV error: {e}")
        sys.exit(1)
    except RuntimeError as e:
        log.critical(f"Runtime error: {e}")
        sys.exit(1)
    except KeyboardInterrupt:
        log.info("Interrupted.")
        sys.exit(0)
    except Exception as e:
        log.critical(f"Unexpected: {e}")
        traceback.print_exc()
        sys.exit(1)
