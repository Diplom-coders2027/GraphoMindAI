"""Подготовка фото перед распознаванием: обрезка по тексту, деление на строки и на слова.

Модель обучена на плотно обрезанных словах и коротких фрагментах, поэтому фото с большими
полями, тенью или целыми предложениями нужно сначала привести к такому виду:
    страница -> строки -> слова -> модель -> слова склеиваются обратно.

Использует только numpy и Pillow.

    from segmentation import crop_to_ink, split_lines, split_words
    word = crop_to_ink(Image.open("kot.jpg"))      # одно слово
    words = split_words(Image.open("line.jpg"))    # строка -> список слов
    lines = split_lines(Image.open("page.jpg"))    # страница -> список строк
"""
import numpy as np
from PIL import Image, ImageFilter, ImageOps


def _gray(image):
    image = ImageOps.exif_transpose(image)
    return image.convert("L")


def _ink_mask(gray):
    """Булева матрица: True там, где чернила (тёмное на светлом фоне).

    Сначала выравнивается освещение (делим на размытый фон), чтобы тень и
    неравномерный свет не превращались в «чернила», затем порог по Оцу.
    """
    w, h = gray.size
    radius = max(w, h) // 20 + 1
    background = np.asarray(gray.filter(ImageFilter.GaussianBlur(radius)), dtype=np.float32)
    flat = np.asarray(gray, dtype=np.float32) / np.maximum(background, 1.0) * 255.0
    flat = np.clip(flat, 0, 255).astype(np.uint8)

    hist = np.bincount(flat.ravel(), minlength=256).astype(np.float64)
    total = hist.sum()
    sum_all = np.dot(np.arange(256), hist)
    best_t, best_var = 0, -1.0
    w_b = sum_b = 0.0
    for t in range(256):
        w_b += hist[t]
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break
        sum_b += t * hist[t]
        m_b = sum_b / w_b
        m_f = (sum_all - sum_b) / w_f
        var = w_b * w_f * (m_b - m_f) ** 2
        if var > best_var:
            best_var, best_t = var, t
    return flat <= best_t


def _runs(flags):
    """Участки подряд идущих True: список [начало, конец)."""
    runs, start = [], None
    for i, flag in enumerate(flags):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            runs.append([start, i])
            start = None
    if start is not None:
        runs.append([start, len(flags)])
    return runs


def _bounds(mask, x0, x1, y0, y1, min_ink=2):
    """Рамка (left, top, right, bottom) вокруг чернил внутри заданной области или None."""
    sub = mask[y0:y1, x0:x1]
    rows = np.where(sub.sum(axis=1) >= min_ink)[0]
    cols = np.where(sub.sum(axis=0) >= min_ink)[0]
    if len(rows) == 0 or len(cols) == 0:
        return None
    return (x0 + cols[0], y0 + rows[0], x0 + cols[-1] + 1, y0 + rows[-1] + 1)


def _crop(gray, box, pad):
    left, top, right, bottom = box
    margin = int((bottom - top) * pad)
    return gray.crop((
        max(0, left - margin), max(0, top - margin),
        min(gray.width, right + margin), min(gray.height, bottom + margin),
    ))


def crop_to_ink(image, pad=0.1):
    """Обрезает изображение по тексту; поля задаются долей высоты текста.

    Если текста не найдено, возвращает исходное изображение в оттенках серого.
    """
    gray = _gray(image)
    mask = _ink_mask(gray)
    box = _bounds(mask, 0, gray.width, 0, gray.height)
    if box is None:
        return gray
    return _crop(gray, box, pad)


def split_lines(image, min_height_frac=0.01, gap_frac=0.4, pad=0.1):
    """Делит страницу на строки по горизонтальной проекции чернил.

    min_height_frac: участки ниже этой доли высоты страницы считаются шумом;
    gap_frac: просветы короче этой доли высоты строки считаются частью той же строки
    (чтобы выносные элементы букв не рвали строку).
    Возвращает список изображений строк сверху вниз.
    """
    gray = _gray(image)
    mask = _ink_mask(gray)
    profile = mask.sum(axis=1).astype(np.float32)
    if profile.max() == 0:
        return []

    smooth = np.convolve(profile, np.ones(5, dtype=np.float32) / 5, mode="same")
    runs = _runs(smooth > 0.1 * smooth.max())
    if not runs:
        return []

    merged = [runs[0]]
    for s, e in runs[1:]:
        prev_s, prev_e = merged[-1]
        if s - prev_e < gap_frac * (prev_e - prev_s):
            merged[-1][1] = e
        else:
            merged.append([s, e])

    min_h = max(3, int(min_height_frac * gray.height))
    lines = []
    for s, e in merged:
        if e - s < min_h:
            continue
        box = _bounds(mask, 0, gray.width, s, e)
        if box is not None:
            lines.append(_crop(gray, box, pad))
    return lines


def split_words(image, gap_frac=0.3, pad=0.1):
    """Делит строку на слова по вертикальной проекции чернил.

    gap_frac: просвет шире этой доли высоты текста считается пробелом между словами.
    Если слова склеиваются, уменьшите значение; если слова рвутся на части, увеличьте.
    Возвращает список изображений слов слева направо.
    """
    gray = _gray(image)
    mask = _ink_mask(gray)
    line_box = _bounds(mask, 0, gray.width, 0, gray.height)
    if line_box is None:
        return []
    text_h = line_box[3] - line_box[1]

    ink_cols = mask.sum(axis=0) >= 2
    runs = _runs(ink_cols)
    if not runs:
        return []

    threshold = max(2, int(gap_frac * text_h))
    merged = [runs[0]]
    for s, e in runs[1:]:
        if s - merged[-1][1] > threshold:
            merged.append([s, e])
        else:
            merged[-1][1] = e

    min_w = max(2, int(0.1 * text_h))     # совсем узкие пятна считаем шумом
    words = []
    for s, e in merged:
        if e - s < min_w:
            continue
        box = _bounds(mask, s, e, 0, gray.height)
        if box is not None:
            words.append(_crop(gray, box, pad))
    return words
