"""Чтение изображения целиком: одно слово, строка или страница.

Модель распознаёт слова, поэтому строка сначала делится на слова, каждое слово
читается отдельно, а результат склеивается пробелами. Страница делится на строки.
"""
from recognizer import recognize
from segmentation import crop_to_ink, split_lines, split_words

NOT_RECOGNIZED = "(текст не распознан)"
MODES = ("word", "line", "page")


def _join(texts):
    return " ".join(t for t in texts if t and t != NOT_RECOGNIZED)


def read_image(image, mode="word", gap_frac=0.3):
    """Возвращает распознанный текст.

    mode: "word" (одно слово), "line" (строка из слов), "page" (несколько строк).
    gap_frac: чувствительность деления строки на слова (меньше: больше разрезов).
    """
    if mode == "word":
        return recognize(crop_to_ink(image))

    if mode == "line":
        words = split_words(image, gap_frac=gap_frac)
        return _join([recognize(w) for w in words]) or NOT_RECOGNIZED

    if mode == "page":
        lines = []
        for line in split_lines(image):
            words = split_words(line, gap_frac=gap_frac)
            text = _join([recognize(w) for w in words])
            if text:
                lines.append(text)
        return "\n".join(lines) or NOT_RECOGNIZED

    raise ValueError(f"Неизвестный режим: {mode}. Допустимо: {', '.join(MODES)}")
