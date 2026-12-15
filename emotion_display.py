"""
Display HAT Mini output for emotion detection.

- show(label, conf)  : one full-screen emotion (used by video_emotion.py)
- show_all(rows)     : one row per source (used by combined_emotion.py)
- close()            : turn off the LED and blank the screen
"""
from PIL import Image, ImageDraw, ImageFont
from displayhatmini import DisplayHATMini

# Accept FER+ names ("happiness") and audio-model names ("HAPPY") alike
NORMALIZE = {
    "happiness": "happy",
    "sadness": "sad",
    "anger": "angry",
    "fear": "fearful",
    "disgust": "disgusted",
    "surprise": "surprised",
    "emo_unknown": "unknown",
}

COLORS = {
    "neutral":   (110, 110, 110),
    "happy":     (255, 200, 0),
    "surprised": (255, 130, 0),
    "sad":       (30, 90, 220),
    "angry":     (220, 30, 30),
    "disgusted": (40, 160, 60),
    "fearful":   (140, 60, 200),
    "contempt":  (160, 100, 60),
}
DEFAULT_COLOR = (30, 30, 30)
FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
LED_LEVEL = 0.3  # keep the RGB LED dim
# Translated text may be Japanese/Chinese/Korean: prefer a CJK font if installed
# (sudo apt install fonts-noto-cjk), else fall back to DejaVu.
TEXT_FONT_CANDIDATES = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
    FONT_PATH,
]

def _text_font(size):
    for path in TEXT_FONT_CANDIDATES:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _norm(label):
    if label is None:
        return None
    s = str(label).strip("<|>").strip().lower()
    return NORMALIZE.get(s, s)


def _font(size):
    try:
        return ImageFont.truetype(FONT_PATH, size)
    except OSError:
        return ImageFont.load_default()


def _text_color(bg):
    brightness = 0.299 * bg[0] + 0.587 * bg[1] + 0.114 * bg[2]
    return (0, 0, 0) if brightness > 140 else (255, 255, 255)


class EmotionDisplay:
    def __init__(self):
        self.w, self.h = DisplayHATMini.WIDTH, DisplayHATMini.HEIGHT
        self.buffer = Image.new("RGB", (self.w, self.h))
        self.draw = ImageDraw.Draw(self.buffer)
        self.hat = DisplayHATMini(self.buffer)

        self.big = _font(44)
        self.small = _font(26)
        self.mid = _font(28)
        self.tiny = _font(14)
        self._last = None
        
        self.row_font = _font(17)
        self.heard_font = _text_font(14)
        self.trans_font = _text_font(22)

    def _wrap(self, text, font, max_w, max_lines):
        sep = " " if " " in text else ""       # CJK text has no spaces: wrap per character
        tokens = text.split(" ") if sep else list(text)
        lines, cur = [], ""
        for tok in tokens:
            trial = tok if not cur else cur + sep + tok
            if not cur or self.draw.textlength(trial, font=font) <= max_w:
                cur = trial
            else:
                lines.append(cur)
                cur = tok
        if cur:
            lines.append(cur)
        if len(lines) > max_lines:
            lines = lines[:max_lines]
            lines[-1] = lines[-1].rstrip() + "..."
        return lines

    def show_dashboard(self, rows, heard="", translated=""):
        """Compact emotion rows on top; heard text and translation underneath."""
        rows = [(t, (_norm(i[0]), i[1]) if i else None) for t, i in rows]
        key = ("dash", heard, translated) + tuple(
            (t, i and (i[0], i[1] is not None and round(i[1], 2))) for t, i in rows)
        if key == self._last:
            return
        self._last = key

        self.draw.rectangle((0, 0, self.w, self.h), fill=(15, 15, 15))
        row_h = 30
        led = None
        for k, (title, item) in enumerate(rows):
            top = k * row_h
            label = item[0] if item else None
            color = COLORS.get(label, DEFAULT_COLOR)
            fg = _text_color(color)
            self.draw.rectangle((0, top, self.w, top + row_h - 2), fill=color)
            if item:
                text = (label or "unknown").capitalize()
                if item[1] is not None:
                    text += f" {item[1]:.0%}"
            else:
                text = "--"
            self.draw.text((6, top + 5), f"{title}  {text}", font=self.row_font, fill=fg)
            if led is None and item:
                led = color

        y = len(rows) * row_h + 6
        if heard:
            for line in self._wrap(heard, self.heard_font, self.w - 12, 2):
                self.draw.text((6, y), line, font=self.heard_font, fill=(170, 170, 170))
                y += 18
            y += 4
        if translated:
            max_lines = max(1, (self.h - y) // 27)
            for line in self._wrap(translated, self.trans_font, self.w - 12, max_lines):
                self.draw.text((6, y), line, font=self.trans_font, fill=(255, 255, 255))
                y += 27

        self._set_led(led or (0, 0, 0))
        self.hat.display()

    # ---------- helpers ----------
    def _centered(self, text, font, y, fill):
        box = self.draw.textbbox((0, 0), text, font=font)
        x = max((self.w - (box[2] - box[0])) // 2, 0)
        self.draw.text((x, y), text, font=font, fill=fill)

    def _set_led(self, color):
        self.hat.set_led(color[0] / 255 * LED_LEVEL,
                         color[1] / 255 * LED_LEVEL,
                         color[2] / 255 * LED_LEVEL)

    # ---------- single full-screen emotion ----------
    def show(self, label=None, conf=0.0):
        label = _norm(label)
        key = ("single", label, round(conf, 2))
        if key == self._last:
            return
        self._last = key

        color = COLORS.get(label, DEFAULT_COLOR)
        fg = _text_color(color)

        self.draw.rectangle((0, 0, self.w, self.h), fill=color)
        if label is None:
            self._centered("No face", self.big, 90, fg)
        else:
            self._centered(label.capitalize(), self.big, 80, fg)
            self._centered(f"{conf:.0%}", self.small, 140, fg)

        self._set_led(color)
        self.hat.display()

    # ---------- one row per source ----------
    def show_all(self, rows):
        """
        rows: list of (title, item)
              item is (label, confidence_or_None), or None for "no reading"
        """
        rows = [(t, (_norm(i[0]), i[1]) if i else None) for t, i in rows]
        if not rows:
            return

        key = ("rows",) + tuple(
            (t, i and (i[0], i[1] is not None and round(i[1], 2))) for t, i in rows)
        if key == self._last:
            return
        self._last = key

        rh = self.h // len(rows)
        led = None
        for k, (title, item) in enumerate(rows):
            top = k * rh
            label = item[0] if item else None
            color = COLORS.get(label, DEFAULT_COLOR)
            fg = _text_color(color)

            self.draw.rectangle((0, top, self.w, top + rh), fill=color)
            self.draw.text((8, top + 4), title, font=self.tiny, fill=fg)

            if item:
                text = (label or "unknown").capitalize()
                if item[1] is not None:
                    text += f" {item[1]:.0%}"
            else:
                text = "--"
            self._centered(text, self.mid, top + (rh - 28) // 2 + 6, fg)

            if led is None and item:
                led = color  # LED follows the first row that has a reading

        self._set_led(led or (0, 0, 0))
        self.hat.display()

    # ---------- shutdown ----------
    def close(self):
        self.hat.set_led(0, 0, 0)
        self.draw.rectangle((0, 0, self.w, self.h), fill=(0, 0, 0))
        self.hat.display()
