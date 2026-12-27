"""Bounded local history of confirmed shiny notifications."""

import re
from datetime import datetime
from pathlib import Path

import cv2

from src.core.user_data import REPORTS_DIR
from src.route.base_scheduler import RoutePause
from src.workshop.store import atomic_write

HISTORY = REPORTS_DIR / "shiny"
_FILE = re.compile(r"shiny-[0-9]{8}-[0-9]{6}-[0-9]{6}\.png")


class ShinyAlert(RoutePause):
    """The detector has already marked the badge and masked the player ID."""

    def __init__(self, message, frame, *, notification_frame, badges=()):
        super().__init__(message, frame, notification_frame=notification_frame)
        self.badges = badges
        self.saved_path: Path | None = None

    def save_notification(self):
        if self.saved_path is not None:
            return
        path = HISTORY / datetime.now().strftime("shiny-%Y%m%d-%H%M%S-%f.png")
        ok, image = cv2.imencode(".png", self.notification_frame)
        if not ok:
            raise OSError("Failed to encode the shiny notification")
        atomic_write(path, image.tobytes())
        self.saved_path = path
        previous = sorted(
            p for p in HISTORY.iterdir() if p != path and _FILE.fullmatch(p.name) and p.is_file() and not p.is_symlink()
        )
        for old in previous[:-11]:
            old.unlink(missing_ok=True)
