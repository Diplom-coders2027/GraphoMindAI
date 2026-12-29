"""Оценка распознавания на своих фотографиях.

Подготовка: папка с фото и файл labels.tsv, в каждой строке имя файла, табуляция, правильный текст:
    real_test/
        01.jpg
        02.jpg
        labels.tsv     (01.jpg<TAB>кот)

Запуск из корня проекта:
    python src/eval_real.py real_test --mode word     # на фото одно слово
    python src/eval_real.py real_test --mode line     # на фото строка
"""
import sys
from pathlib import Path

from PIL import Image

from page_reader import MODES, read_image
from train import edit_distance


def main():
    args = sys.argv[1:]
    mode = "word"
    if "--mode" in args:
        i = args.index("--mode")
        if i + 1 >= len(args) or args[i + 1] not in MODES:
            print("Использование: python src/eval_real.py папка [--mode word|line|page]")
            sys.exit(1)
        mode = args[i + 1]
        del args[i:i + 2]
    if not args:
        print("Использование: python src/eval_real.py папка [--mode word|line|page]")
        sys.exit(1)

    folder = Path(args[0])
    labels = folder / "labels.tsv"
    if not labels.exists():
        print(f"Не найден файл {labels}")
        sys.exit(1)

    ce = cn = we = wn = total = 0
    with open(labels, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\r\n").split("\t", 1)
            if len(parts) < 2 or not parts[1].strip():
                continue
            name, truth = parts[0], parts[1].strip()
            try:
                image = Image.open(folder / name)
            except (FileNotFoundError, Image.UnidentifiedImageError):
                print(f"пропуск: не открывается {name}")
                continue
            pred = read_image(image, mode)
            ce += edit_distance(pred, truth)
            cn += len(truth)
            we += edit_distance(pred.split(), truth.split())
            wn += len(truth.split())
            total += 1
            print(f"{name}: эталон «{truth}», ответ «{pred}»")

    if total == 0:
        print("Нет ни одного подходящего фото.")
        sys.exit(1)
    char_acc = max(0.0, 1 - ce / max(cn, 1)) * 100
    word_acc = max(0.0, 1 - we / max(wn, 1)) * 100
    print(f"\nФото: {total}. Точность по символам {char_acc:.1f} %, по словам {word_acc:.1f} %")


if __name__ == "__main__":
    main()
