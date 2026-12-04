class TargetInputGate:
    """Keep the fight alive while withholding input when the target disappears."""

    def __init__(self, pause_after_missing_ms: int, resume_after_visible_frames: int):
        if type(pause_after_missing_ms) is not int or pause_after_missing_ms < 0:
            raise ValueError("attack.pause_after_missing_ms must be a nonnegative integer")
        if type(resume_after_visible_frames) is not int or resume_after_visible_frames < 1:
            raise ValueError("attack.resume_after_visible_frames must be a positive integer")
        self.pause_after_missing = pause_after_missing_ms / 1000
        self.resume_after_visible_frames = resume_after_visible_frames
        self.reset()

    def reset(self):
        self._last_frame = None
        self._visible_frames = 0
        self._missing_since = None
        self._tracked_target = False
        self._allowed = True

    def allows(self, frame, now, target_visible):
        if frame is self._last_frame:
            return self._allowed
        self._last_frame = frame
        if target_visible(frame):
            self._missing_since = None
            self._visible_frames += 1
            if self._visible_frames >= self.resume_after_visible_frames:
                self._tracked_target = True
                self._allowed = True
        else:
            self._visible_frames = 0
            if self._missing_since is None:
                self._missing_since = now
            if self._tracked_target and now - self._missing_since >= self.pause_after_missing:
                self._allowed = False
        return self._allowed
