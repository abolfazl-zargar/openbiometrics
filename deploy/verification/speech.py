"""Local Persian ASR. The expected challenge never conditions the decoder."""
import re
import unicodedata

import numpy as np
import sherpa_onnx

from models import DIRECTORY

RATE = 16000
_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩يك", "01234567890123456789یک")
_UNITS = ("", "یک", "دو", "سه", "چهار", "پنج", "شش", "هفت", "هشت", "نه")
_TEENS = ("ده", "یازده", "دوازده", "سیزده", "چهارده", "پانزده", "شانزده", "هفده", "هجده", "نوزده")
_TENS = ("", "", "بیست", "سی", "چهل", "پنجاه", "شصت", "هفتاد", "هشتاد", "نود")
_PUNCT = re.compile(r"""[\s،,؛;؟!?«»."\u200c\u200d\u200e\u200f]+""")
_MARKS = re.compile(r"[\u0640\u064b-\u065f\u0670]")


def clean(text):
    text = unicodedata.normalize("NFC", text).translate(_DIGITS)
    return _PUNCT.sub(" ", _MARKS.sub("", text)).strip()


def matches(expected, transcript):
    if not isinstance(expected, str) or len(expected) > 100 or not isinstance(transcript, str):
        return False
    target = re.fullmatch(r"([آ-ی]+) ([1-9][0-9]) ([آ-ی]+(?: [آ-ی]+){0,3})", clean(expected))
    if not target:
        return False
    first, digits, last = target.groups()
    tens, units = map(int, digits)
    if tens == 1:
        number = _TEENS[units]
    else:
        number = _TENS[tens] + ("و" + _UNITS[units] if units else "")
    spoken = clean(transcript)
    # Exact, ordered comparison. Accept typography and spoken vs written
    # numbers, but never a substring, edit-distance hit, or digit suffix.
    if not spoken.startswith(first + " ") or not spoken.endswith(" " + last):
        return False
    middle = spoken[len(first) + 1:-(len(last) + 1)]
    forms = {number}
    if tens >= 2 and units == 1:
        forms.add(_TENS[tens] + "ویه")
    if tens == 6:
        forms.add(number.replace("شصت", "شست"))
    if digits == "18":
        forms.add("هیجده")
    return middle == digits or middle.replace(" ", "") in forms


class PersianSpeech:
    def __init__(self):
        self.model = sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
            model=str(DIRECTORY / "shenava.onnx"),
            tokens=str(DIRECTORY / "shenava-tokens.txt"),
            num_threads=2, provider="cpu", decoding_method="greedy_search",
        )

    def transcribe(self, samples):
        if samples.size < RATE or samples.size > 31 * RATE or not np.isfinite(samples).all():
            return ""
        stream = self.model.create_stream()
        stream.accept_waveform(RATE, samples)
        self.model.decode_stream(stream)
        return stream.result.text

    def verify(self, samples, phrase):
        return matches(phrase, self.transcribe(samples))
