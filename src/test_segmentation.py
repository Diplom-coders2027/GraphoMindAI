"""Тесты деления изображения на строки и слова (не требуют PyTorch и шрифтов).

Запуск из корня проекта:
    python -m pytest tests -v
"""
import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from segmentation import crop_to_ink, split_lines, split_words  # noqa: E402


def _draw_line(draw, x0, y0, words, letter_w=16, letter_gap=3, word_gap=30, height=40):
    """Рисует «строку»: слова из тёмных прямоугольников-букв с промежутками."""
    x = x0
    for n_letters in words:
        for _ in range(n_letters):
            draw.rectangle((x, y0, x + letter_w, y0 + height), fill=20)
            x += letter_w + letter_gap
        x += word_gap


def test_split_words_finds_every_word():
    line = Image.new("L", (800, 120), 235)
    _draw_line(ImageDraw.Draw(line), 40, 40, [3, 4, 2, 3])
    assert len(split_words(line)) == 4


def test_split_lines_and_words_on_ruled_page():
    page = Image.new("L", (900, 700), 235)
    draw = ImageDraw.Draw(page)
    for y in range(60, 700, 70):
        draw.line((0, y, 900, y), fill=205, width=2)      # светлая тетрадная линовка
    for i, words in enumerate([[3, 4, 2], [5, 3], [2, 2, 4, 3]]):
        _draw_line(draw, 50, 100 + i * 200, words)

    lines = split_lines(page)
    assert len(lines) == 3
    assert [len(split_words(line)) for line in lines] == [3, 2, 4]


def test_crop_to_ink_removes_large_margins():
    image = Image.new("L", (900, 600), 235)
    ImageDraw.Draw(image).rectangle((380, 270, 520, 330), fill=20)
    cropped = crop_to_ink(image)
    assert cropped.width < 300 and cropped.height < 150


def test_blank_image_gives_no_text():
    blank = Image.new("L", (300, 200), 240)
    assert split_lines(blank) == []
    assert split_words(blank) == []
    assert crop_to_ink(blank).size == (300, 200)
