# VBoard Pro — Advanced Hand-Tracked Virtual Whiteboard

A significantly enhanced virtual whiteboard built on the architecture of
[fearlesstilted/vboard](https://github.com/fearlesstilted/vboard), with a
complete redesign for robustness, usability, and feature depth.

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run
python vboard_pro.py
```

The MediaPipe hand model downloads automatically on first run (~25 MB).

---

## Gestures

| Gesture | Action |
|---|---|
| ☝️ Index finger up only | **Draw** with the selected tool |
| ✌️ Index + Middle up | **Erase** (circle shows eraser size) |
| 🤏 Pinch (thumb ↔ index) | **Toolbar interaction** — fires immediately |
| Hover index tip over toolbar | **Toolbar interaction** — fires after holding |
| ✋ Three+ fingers up | **Idle** — lifts pen |

---

## Keyboard Shortcuts

| Key | Action |
|---|---|
| `1` – `8` | Select colour |
| `T` | Cycle through tools |
| `[` / `]` | Decrease / Increase brush size |
| `,` / `.` | Decrease / Increase eraser size |
| `U` | Undo (40 levels) |
| `Z` | Redo |
| `C` | Clear canvas |
| `S` | Save canvas PNG to `captures/` |
| `H` | Toggle HUD |
| `L` | Toggle hand landmark overlay |
| `Q` / `Esc` | Quit |

---

## Tools

| Tool | Description |
|---|---|
| **PEN** | Thin, anti-aliased freehand line |
| **MARKER** | 4× thick opaque stroke |
| **HIGHLIGHT** | Semi-transparent wide highlight |
| **LINE** | Straight line (preview while drawing, commits on lift) |
| **RECT** | Rectangle (preview, commits on lift) |
| **CIRCLE** | Ellipse (preview, commits on lift) |

---

## Architecture improvements over the original

| Feature | Original vboard | VBoard Pro |
|---|---|---|
| Camera I/O | Blocking `cap.read()` | **Threaded** (no frame latency) |
| Cursor smoothing | Simple EMA | **EMA + velocity prediction** |
| Undo / Redo | ❌ | ✅ 40-level stroke stack |
| On-screen toolbar | ❌ | ✅ Hover or pinch to activate |
| Shape tools | ❌ | ✅ Line, Rect, Circle with preview |
| Tools | Pen only | **Pen, Marker, Highlighter** |
| Colours | 5 | **8** |
| Gesture model | Index/2-finger | **+ Pinch gesture** |
| Eraser indicator | ❌ | ✅ Visible ring cursor |
| State architecture | Mixed globals | **Full OOP (Canvas, Engine, Toolbar)** |
| Temp/preview layer | ❌ | ✅ Non-destructive shape preview |

---

## Notes

- Good lighting is important. Webcams in dark rooms may drop FPS due to auto-exposure.
- On Linux, run from a terminal (not VS Code) if the OpenCV window doesn't appear.
- Saved captures land in the `captures/` subdirectory.
