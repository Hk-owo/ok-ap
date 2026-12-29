"""PC client survey measurements. Geometry uses the game's 1920 x 1080 canvas."""

import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

_ROOT = Path(__file__).resolve().parents[2] / "assets/kibo"
CODEX = json.loads((_ROOT / "survey_cn.json").read_bytes())
_counts = Counter(name for _, name in CODEX)
INDEX = {name: i for i, (_, name) in enumerate(CODEX) if _counts[name] == 1}
NUMBER = {name: label for label, name in CODEX if name in INDEX}
TIERS = (3, 10, 15, 25, 50)
PET_CENTERS = ((740, 282), (1054, 240), (1369, 282))
ROLE_CENTERS = ((649, 224), (955, 179), (1270, 224))


def normalize(text):
    return "".join(unicodedata.normalize("NFKC", text).split())


class Codex:
    """Use the printed form number to keep existing progress keys across OCR languages."""

    def __init__(self, lang):
        self.words = lang.kibo_survey
        # The hut has more translations than the survey. Its prefixes can be
        # in the game language even when the UI falls back to the CN codex.
        self.prefixes = [
            rule for key in ("shiny", "star_color", "flash") for rule in lang.kibo_hut.matchers_for_all_locales(key)
        ]
        self.prefixes.append(self.words.rare)
        server = {"ja_JP": "jp", "zh_TW": "tw"}.get(lang.locale, "cn")
        rows = CODEX if server == "cn" else json.loads((_ROOT / f"survey_{server}.json").read_bytes())
        self.labels = {label: i for i, (label, _) in enumerate(rows)}
        local = {label: normalize(name) for label, name in rows}
        self.counts = Counter(local.values())
        self.names = {name: local[label] for name, label in NUMBER.items() if label in local}
        self.keys = {text: name for name, text in self.names.items() if self.counts[text] == 1}

    def species(self, text):
        text = normalize(text)
        for prefix in self.prefixes:
            if isinstance(prefix, str):
                text = text.removeprefix(prefix)
            elif match := prefix.match(text):
                text = text[match.end() :]
        return self.keys.get(text)

    def entry_number(self, title):
        match = self.words.entry_number.match(normalize(title).upper())
        return match[1] if match else None

    def entry_matches(self, title, name):
        if code := self.entry_number(title):
            return code == NUMBER[name]
        expected = self.names[name]
        return expected in title and not any(
            other in title for other in self.counts if expected in other and other != expected
        )

    def possible_misread(self, text, name):
        # A translated skill row can retain the original name. The caller must
        # verify the printed number in either case. Never alias another species.
        if text in self.counts:
            return False
        expected = self.names[name]
        return text == name or (
            len(text) == len(expected) and sum(a != b for a, b in zip(text, expected, strict=True)) == 1
        )

    def squad_name(self, text):
        if match := self.words.squad_name.search(normalize(text)):
            digit = match[1]
            return int(digit) if digit.isdecimal() else int(unicodedata.numeric(digit))

    def page_index(self, cells):
        matches = Counter()
        for col, text in enumerate(cells):
            hit = self.words.entry_number.fullmatch(normalize(text).upper())
            if hit and hit[1] in self.labels:
                offset = self.labels[hit[1]] - col
                if offset >= 0 and offset % 21 == 0:
                    matches[offset // 21] += 1
        if len(matches) == 1 and max(matches.values()) >= 2:
            return next(iter(matches))
        return None


def slot_center(index):
    row, col = divmod(index, 10)
    return round(311 + 144.6 * col), round(547 + 146.5 * row)


def label_image(frame, *, contrast):
    # White lettering on dark badges is easier to read inverted on some streams.
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.addWeighted(gray, -2.1, gray, 0, 444) if contrast else cv2.bitwise_not(gray)


def region(frame, x, y, w, h):
    height, width = frame.shape[:2]
    return frame[
        round((y - h) * height / 1080) : round((y + h) * height / 1080),
        round((x - w) * width / 1920) : round((x + w) * width / 1920),
        :3,
    ]


def texture(frame, point, size=26):
    img = region(frame, *point, size, size)
    img = cv2.resize(img, (size * 2, size * 2), interpolation=cv2.INTER_AREA)
    return float(cv2.absdiff(img[:, 1:], img[:, :-1]).mean())


def names_on(frame):
    button = region(frame, 574, 1012, 10, 9).astype(np.int16)
    return (button[:, :, 2] - button[:, :, 0] > 70).mean() > 0.47


def last_house(frame):
    # Both arrows disappear during transitions. Require the previous arrow.
    def arrow(x):
        pixels = region(frame, x, 670, 15, 19)
        return np.mean(np.min(pixels, axis=2) > 238)

    return 0.04 < arrow(125) < 0.25 and arrow(1782) < 0.01


def tooltip_left(frame, slot_x):
    # Details open on the side of the selected badge with room for the card.
    left = slot_x + 78 if slot_x < 960 else slot_x - 484
    body = region(frame, left + 202, 559, 189, 145)
    if np.mean(np.min(body, axis=2) > 201) > 0.75:
        return left


def counter(text):
    hit = re.fullmatch(r"(\d{1,2})/(\d{1,2})", normalize(text))
    if hit:
        have, target = map(int, hit.groups())
        if target in TIERS and have <= target and (not TIERS.index(target) or have >= TIERS[TIERS.index(target) - 1]):
            return have, target
    return None


def skill_checked(frame):
    # A completed skill row has a small green tick over its dark AXP badge.
    b, g, r = cv2.split(region(frame, 1362, 471, 17, 11).astype(np.int16))
    tick = (g > 90) & (g - b > 28) & (g - r > 28)
    return 0.08 < tick.mean() < 0.30


def vacant_slot(frame):
    """Find a single empty stand by its white +, not just a missing sprite."""
    vacant = [i for i, point in enumerate(PET_CENTERS) if texture(frame, point) < 10]
    if len(vacant) != 1:
        return None
    slot = vacant[0]
    x, y = PET_CENTERS[slot]
    # The stand bobs vertically. Locate the horizontal stroke, then check
    # the vertical stroke against the two sides above and below it.
    badge = cv2.resize(region(frame, x + 17, y + 22, 10, 13), (20, 26)).mean(axis=2)
    sides = badge[:, [4, 5, 15, 16]].mean(axis=1)
    row = 8 + sides[8:19].argmax()
    arms = [row - 5, row - 4, row + 4, row + 5]
    background = sides[arms].mean()
    if min(sides[row], badge[arms, 9:12].mean()) > max(195, background + 14):
        return slot
    return None


def selected_slot(frame):
    # The glow fades into the scene at the top. Use the bright lower
    # part of the strip and verify that it ends at the portrait edge.
    marked = []
    for i, (x, y) in enumerate(PET_CENTERS):
        b, g, r = region(frame, x + 54, y + 25, 3, 10).mean((0, 1))
        outside = region(frame, x + 71, y + 25, 3, 10)[:, :, 0].mean()
        if b > 215 and g > 208 and b - r > 24 and b - outside > 36:
            marked.append(i)
    if marked:
        return marked[0] if len(marked) == 1 else None
    # Selecting an empty stand opens the house without lighting the strip.
    return vacant_slot(frame)


def selected_pet(frame, index):
    x, y = slot_center(index)
    sides = np.concatenate([region(frame, x + d, y - 49, 4, 24) for d in (-54, 54)])
    b, g, r = sides.mean((0, 1))
    return b > 176 and g > 168 and b - r > 24


def new_party(frame, count):
    """Only positively identify a fully loaded row or the empty circles."""
    for i, (role, pet) in enumerate(zip(ROLE_CENTERS, PET_CENTERS, strict=True)):
        a, b = texture(frame, role, 33), texture(frame, pet)
        if i < count:
            if a < 5.5 or b < 11:
                return False
            continue
        # A low-texture loading frame alone is not evidence of a free slot.
        # Require the lit add-member emblem and the small empty kibo stand.
        x, y = role
        emblem = region(frame, x, y + 24, 18, 18).mean()
        backdrop = region(frame, x - 42, y + 24, 10, 18).mean()
        if a >= 3.8 or not 1 < b < 7 or emblem - backdrop < 4:
            return False
    return True


def lineup(frame):
    # Compare the same editor view with the first kibo selected. The other
    # tabs move the slot centers, and the miniature sprites animate slightly.
    from src.image.stability import perceptual_hash

    return [perceptual_hash(region(frame, *p, 32, 30)) for p in ROLE_CENTERS + PET_CENTERS]


def matches(observed, expected, *, vacant=None):
    return len(expected) == len(observed) == 6 and all(
        (a ^ b).bit_count() <= (6 if i < 3 else 12)
        for i, (a, b) in enumerate(zip(observed, expected, strict=True))
        if i < 3 or i - 3 != vacant
    )
