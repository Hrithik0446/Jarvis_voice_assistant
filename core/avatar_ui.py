"""Floating transparent multi-pose 2D anime avatar window for Jarvis."""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from PySide6.QtCore import QObject, QPoint, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QApplication, QMenu, QWidget

POSES_DIR = Path(__file__).resolve().parent.parent / "assets" / "poses"
SKIN_COLOR = QColor(236, 217, 210)


class AvatarBridge(QObject):
    """Thread-safe signal bridge from background voice threads to the Qt GUI thread."""

    state_changed = Signal(str)
    mouth_changed = Signal(float)
    transcript_added = Signal(str, str)
    transcript_chunk = Signal(str)


class JarvisAvatar(QWidget):
    """Frameless, transparent, draggable multi-pose 2D anime character avatar."""

    STATES = ("STANDBY", "LISTENING", "THINKING", "SPEAKING", "WAVE", "POINT")
    STATE_TO_POSE = {
        "STANDBY": "idle",
        "LISTENING": "idle",
        "THINKING": "thinking",
        "SPEAKING": "speaking",
        "WAVE": "wave",
        "POINT": "point",
    }

    def __init__(self, scale_height: int = 290):
        super().__init__()
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)

        self._poses: dict[str, QPixmap] = {}
        max_w = 180
        for pose_name in ("idle", "wave", "thinking", "speaking", "point"):
            p = POSES_DIR / f"{pose_name}.png"
            if p.exists():
                pm = QPixmap(str(p))
                if not pm.isNull():
                    pm = pm.scaledToHeight(scale_height, Qt.TransformationMode.SmoothTransformation)
                    self._poses[pose_name] = pm
                    max_w = max(max_w, pm.width())

        self.setFixedSize(max_w + 80, scale_height + 150)

        # Manga-style speech balloon state (auto-shows when speaking, auto-hides after 4.5s)
        self._bubble_speaker = ""
        self._bubble_text = ""
        self._bubble_visible = False
        self._bubble_hide_at = 0.0
        self._show_transcript = True
        self._jarvis_line_open = False

        screen = QApplication.primaryScreen()
        if screen:
            geo = screen.availableGeometry()
            self.move(geo.right() - self.width() - 24, geo.bottom() - self.height() - 20)

        self._drag_pos: QPoint | None = None
        self._start_time = time.monotonic()
        self._next_blink_time = self._start_time + 2.8
        self._blink_progress = 0.0
        self._is_blinking = False

        self._state = "STANDBY"
        self._current_pose = "idle"
        self._prev_pose: str | None = None
        self._fade = 1.0
        self._mouth_level = 0.0
        self._smooth_mouth = 0.0
        self._demo_speaking = False

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(33)

    def set_state(self, state: str, demo: bool = False):
        if state not in self.STATES:
            return
        self._state = state
        self._demo_speaking = demo
        if state != "SPEAKING":
            self._mouth_level = 0.0
        target_pose = self.STATE_TO_POSE.get(state, "idle")
        if target_pose != self._current_pose and target_pose in self._poses:
            self._prev_pose = self._current_pose
            self._current_pose = target_pose
            self._fade = 0.0

    def set_mouth_level(self, level: float):
        self._mouth_level = max(0.0, min(1.0, float(level)))

    def add_transcript(self, speaker: str, text: str):
        if not text:
            return
        self._bubble_speaker = speaker
        self._bubble_text = text.strip()
        self._bubble_visible = True
        self._bubble_hide_at = time.monotonic() + 4.5
        self._jarvis_line_open = False

    def append_jarvis_chunk(self, chunk: str):
        if not chunk:
            return
        if not self._jarvis_line_open:
            self._bubble_speaker = "Jarvis"
            self._bubble_text = ""
            self._jarvis_line_open = True
        self._bubble_text += chunk
        self._bubble_visible = True
        self._bubble_hide_at = time.monotonic() + 5.0

    def finish_jarvis_line(self):
        self._jarvis_line_open = False

    def _tick(self):
        now = time.monotonic()
        if not self._is_blinking and now >= self._next_blink_time:
            self._is_blinking = True
            self._blink_start = now

        if self._is_blinking:
            elapsed = now - self._blink_start
            duration = 0.18
            if elapsed >= duration:
                self._is_blinking = False
                self._blink_progress = 0.0
                self._next_blink_time = now + 2.6 + (now % 2.2)
            else:
                self._blink_progress = math.sin((elapsed / duration) * math.pi)

        if self._fade < 1.0:
            self._fade = min(1.0, self._fade + 0.18)
            if self._fade >= 1.0:
                self._prev_pose = None

        if self._demo_speaking and self._state == "SPEAKING":
            t = now - self._start_time
            self._mouth_level = min(1.0, abs(math.sin(t * 9.5) * 0.65 + math.sin(t * 14.3) * 0.35))

        # Smooth mouth envelope for natural lip-sync
        self._smooth_mouth += (self._mouth_level - self._smooth_mouth) * 0.38

        if self._bubble_visible and self._state != "SPEAKING" and now >= self._bubble_hide_at:
            self._bubble_visible = False

        self.update()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_pos = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()

    def mouseMoveEvent(self, event):
        if event.buttons() & Qt.MouseButton.LeftButton and self._drag_pos is not None:
            self.move(event.globalPosition().toPoint() - self._drag_pos)
            event.accept()

    def mouseReleaseEvent(self, event):
        self._drag_pos = None

    def contextMenuEvent(self, event):
        menu = QMenu(self)
        menu.setStyleSheet(
            "QMenu { background-color: #1e1e2e; color: #cdd6f4; border: 1px solid #45475a; border-radius: 6px; padding: 4px; }"
            "QMenu::item:selected { background-color: #313244; }"
        )
        preview_menu = menu.addMenu("Preview Pose")
        act_standby = preview_menu.addAction("Standby (Idle)")
        act_listen = preview_menu.addAction("Listening")
        act_think = preview_menu.addAction("Thinking (Hand on Chin)")
        act_wave = preview_menu.addAction("Say Hi (Wave)")
        act_point = preview_menu.addAction("Pointing")
        act_speak = preview_menu.addAction("Speaking (Lip-Sync Demo)")
        act_toggle_chat = menu.addAction(
            "Hide Transcript" if self._show_transcript else "Show Transcript"
        )
        menu.addSeparator()
        quit_action = menu.addAction("Quit Jarvis")

        action = menu.exec(event.globalPos())
        if action == act_standby:
            self.set_state("STANDBY")
        elif action == act_listen:
            self.set_state("LISTENING")
        elif action == act_think:
            self.set_state("THINKING")
        elif action == act_wave:
            self.set_state("WAVE")
        elif action == act_point:
            self.set_state("POINT")
        elif action == act_speak:
            self.set_state("SPEAKING", demo=True)
        elif action == act_toggle_chat:
            self._show_transcript = not self._show_transcript
            if not self._show_transcript:
                self._bubble_visible = False
        elif action == quit_action:
            QApplication.quit()

    def _draw_pose(self, painter: QPainter, pm: QPixmap, opacity: float, bob_y: float, scale: float = 1.0, tilt: float = 0.0):
        if pm.isNull() or opacity <= 0.01:
            return
        painter.save()
        painter.setOpacity(opacity)
        x = (self.width() - pm.width()) / 2.0
        y = 114.0 + bob_y
        cx = x + pm.width() / 2.0
        cy = y + pm.height() * 0.6
        painter.translate(cx, cy)
        painter.rotate(tilt)
        painter.scale(scale, scale)
        painter.translate(-cx, -cy)
        painter.drawPixmap(QRectF(x, y, pm.width(), pm.height()), pm, QRectF(pm.rect()))
        painter.restore()

    def paintEvent(self, event):
        if not self._poses:
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        t = time.monotonic() - self._start_time
        bob_y = math.sin(t * 2.0) * (2.2 if self._state != "SPEAKING" else 2.8)
        breath_scale = 1.0 + math.sin(t * 2.0) * 0.006
        tilt = math.sin(t * 1.4) * (0.5 if self._state == "STANDBY" else 0.9)

        if self._prev_pose and self._prev_pose in self._poses and self._fade < 1.0:
            self._draw_pose(painter, self._poses[self._prev_pose], 1.0 - self._fade, bob_y, breath_scale, tilt)

        cur_pm = self._poses.get(self._current_pose)
        if cur_pm:
            self._draw_pose(painter, cur_pm, self._fade, bob_y, breath_scale, tilt)

            # Subtle animated lip-sync mouth pulse when speaking
            if self._state == "SPEAKING" and self._fade >= 0.8 and self._smooth_mouth > 0.10:
                pw, ph = cur_pm.width(), cur_pm.height()
                x = (self.width() - pw) / 2.0
                y = 114.0 + bob_y
                mx = x + pw * 0.50
                my = y + ph * 0.277
                mw = pw * 0.052
                mh = max(1.5, ph * 0.014 * self._smooth_mouth)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QBrush(QColor(145, 58, 72, int(190 * self._smooth_mouth))))
                painter.drawEllipse(QRectF(mx - mw / 2, my - mh / 2, mw, mh))

        # Manga-style speech balloon popup (only visible when speaking / recent message)
        if self._show_transcript and self._bubble_visible and self._bubble_text:
            bw = self.width() - 16
            bh = 86
            bx = 8.0
            by = 6.0

            bubble = QPainterPath()
            bubble.addRoundedRect(QRectF(bx, by, bw, bh), 16, 16)
            # Little manga speech tail pointing down toward her
            tail = QPainterPath()
            tail.moveTo(self.width() / 2.0 - 8, by + bh)
            tail.lineTo(self.width() / 2.0 + 2, by + bh + 12)
            tail.lineTo(self.width() / 2.0 + 10, by + bh)
            tail.closeSubpath()

            painter.setPen(QPen(QColor(45, 55, 72), 1.8))
            painter.setBrush(QBrush(QColor(252, 253, 255, 242)))
            painter.drawPath(bubble.united(tail))

            # Speaker label + wrapped text
            label_color = QColor(30, 100, 200) if self._bubble_speaker == "You" else QColor(24, 125, 90)
            painter.setPen(label_color)
            painter.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
            painter.drawText(QRectF(bx + 10, by + 6, bw - 20, 16), Qt.AlignmentFlag.AlignLeft, f"{self._bubble_speaker}:")

            painter.setPen(QColor(24, 28, 38))
            painter.setFont(QFont("Segoe UI", 8))
            display_txt = self._bubble_text[-140:] if len(self._bubble_text) > 140 else self._bubble_text
            painter.drawText(
                QRectF(bx + 10, by + 22, bw - 20, bh - 28),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap,
                display_txt,
            )

        # Status pill
        pill_colors = {
            "STANDBY": (QColor(30, 34, 46, 185), QColor(160, 175, 200), "Standby"),
            "LISTENING": (QColor(20, 58, 72, 210), QColor(110, 235, 255), "Listening..."),
            "THINKING": (QColor(48, 34, 76, 210), QColor(200, 165, 255), "Thinking..."),
            "SPEAKING": (QColor(24, 62, 54, 210), QColor(120, 245, 195), "Speaking..."),
            "WAVE": (QColor(24, 62, 54, 210), QColor(120, 245, 195), "Hi!"),
            "POINT": (QColor(48, 34, 76, 210), QColor(200, 165, 255), "Look!"),
        }
        bg_col, fg_col, label = pill_colors.get(self._state, pill_colors["STANDBY"])
        pill_w, pill_h = 92, 22
        px = (self.width() - pill_w) / 2.0
        py = self.height() - pill_h - 4
        painter.setPen(QPen(fg_col, 1.0))
        painter.setBrush(QBrush(bg_col))
        painter.drawRoundedRect(QRectF(px, py, pill_w, pill_h), 11, 11)
        painter.setPen(fg_col)
        painter.setFont(QFont("Segoe UI", 8, QFont.Weight.DemiBold))
        painter.drawText(QRectF(px, py, pill_w, pill_h), Qt.AlignmentFlag.AlignCenter, label)


def main():
    app = QApplication(sys.argv)
    avatar = JarvisAvatar()
    avatar.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
