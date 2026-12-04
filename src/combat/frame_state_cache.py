from dataclasses import dataclass


@dataclass
class Sample:
    value: object
    refresh_at: int


class FrameStateCache:
    """Refresh cached HUD readings after a configurable number of new frames."""

    def __init__(self, slot_refresh_frames: int, skill_refresh_frames: int):
        for name, interval in (("slot", slot_refresh_frames), ("skill", skill_refresh_frames)):
            if type(interval) is not int or interval < 1:
                raise ValueError(f"{name}_refresh_frames must be a positive integer")
        self.slot_refresh_frames = slot_refresh_frames
        self.skill_refresh_frames = skill_refresh_frames
        self.reset()

    def reset(self):
        self._frame = None
        self._sequence = 0
        self._samples = {}

    def _advance(self, frame):
        if frame is not self._frame:
            self._frame = frame
            self._sequence += 1

    def _read(self, key, interval, probe):
        sample = self._samples.get(key)
        if sample is None or self._sequence >= sample.refresh_at:
            value = probe()
            if key == "team" and sample is not None and sample.value != value:
                self._samples.clear()
            sample = self._samples[key] = Sample(value, self._sequence + interval)
        return sample.value

    def team(self, frame, probe):
        self._advance(frame)
        return self._read("team", self.slot_refresh_frames, lambda: probe(frame))

    def skill(self, frame, key, probe):
        self._advance(frame)
        return self._read(key, self.skill_refresh_frames, lambda: probe(frame, key))

    def refresh_next_frame(self, key):
        if sample := self._samples.get(key):
            sample.refresh_at = min(sample.refresh_at, self._sequence + 1)
