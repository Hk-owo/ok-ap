import time


def move_keys(self, keys, duration):
    if isinstance(keys, str):
        keys = list(keys)  # "wa" -> ["w", "a"]

    pressed = []
    try:
        for key in keys:
            if self.send_key_down(key) is False:
                return
            pressed.append(key)
        time.sleep(duration)
    finally:
        for key in reversed(pressed):
            self.send_key_up(key)
