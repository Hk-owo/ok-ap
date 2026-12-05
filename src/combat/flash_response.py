class FlashResponse:
    """Confirm a cue on two distinct samples and respond once per visible flash."""

    def __init__(self, hz):
        self.interval = 1 / hz
        self.window = max(0.2, self.interval * 1.5)
        self._frame = None
        self._sampled_at = -float("inf")
        self._color = None
        self._seen_at = -float("inf")
        self._confirmed = False
        self._previous_color = None

    def reset_confirmation(self) -> None:
        """Allow the current flash to be retried on the next matching sample if input failed."""
        self._confirmed = False

    def observe(self, frame, now, detect):
        if frame is self._frame or now - self._sampled_at < self.interval:
            return None
        self._frame = frame
        self._sampled_at = now
        color = detect(frame)
        previous_color = self._previous_color
        self._previous_color = color
        if color is None:
            if now - self._seen_at > self.window:
                self._color = None
                self._confirmed = False
            return None
        if color != self._color or now - self._seen_at > self.window:
            self._color = color
            self._seen_at = now
            self._confirmed = False
            return None
        self._seen_at = now
        if self._confirmed or previous_color != color:
            return None
        self._confirmed = True
        return color
