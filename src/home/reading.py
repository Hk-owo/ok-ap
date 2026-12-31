"""Text recognition and parsing shared across home views."""

import re
import unicodedata

from opencc import OpenCC

_SIMPLIFY = OpenCC("t2s")


class HomeReadError(RuntimeError):
    """A game view could not be verified well enough to change the order or queue."""


def clean(text):
    return "".join(unicodedata.normalize("NFKC", text).split())


def item_name(text):
    # The OCR can alternate between simplified and traditional glyphs for the same label.
    return _SIMPLIFY.convert(clean(text))


def ratio(text):
    match = re.fullmatch(r"([\d,.]+[KkMm万萬]?)\/(\d+)", clean(text))
    if match and int(match[2]) > 0:
        return match[1], int(match[2])
    return None


def unmet_order_totals(text: str) -> tuple[int, ...]:
    """还原缺料订单库存条的需求量。7160 可能是 7/60，也可能是 7/160。"""
    text = clean(text)
    totals = []
    for i, char in enumerate(text[1:], start=1):
        owned = text[:i]
        if not re.fullmatch(r"0|[1-9][0-9]{0,3}", owned):
            break
        candidates = []
        if char in "1Il|":
            candidates.append(text[i + 1 :])
        # 库存为 0 时分界明确。否则只在疑似斜杠的 1 处保留它作为需求首位的读法。
        if owned == "0" or char == "1":
            candidates.append(text[i:])
        for total in candidates:
            if re.fullmatch(r"[1-9][0-9]{0,3}", total) and int(owned) < int(total):
                totals.append(int(total))
    return tuple(dict.fromkeys(totals))


def recognize(task, strips):
    """The locations are known, so skip the text detector and batch the recognizer."""
    if not strips:
        return []
    engine = task.executor.ocr_lib()
    if hasattr(engine, "text_recognizer"):
        return [clean(text) if score >= 0.80 else "" for text, score in engine.text_recognizer(strips)]
    return [clean("".join(box.name for box in task.ocr(0, 0, 1, 1, frame=strip))) for strip in strips]
