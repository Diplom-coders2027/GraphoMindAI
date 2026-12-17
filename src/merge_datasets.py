"""Объединяет несколько датасетов (формат train.tsv / test.tsv + папки с картинками) в один.

Картинки не копируются: в новый .tsv записываются полные пути к исходным файлам,
поэтому место на диске почти не расходуется.

Запуск из корня проекта:
    python src/merge_datasets.py --out data_merged data data_notebooks_crops
Потом:
    python src/train.py --data data_merged --epochs 15 --out models/crnn_merged.pt
"""
import argparse
from pathlib import Path


def collect(dataset_dir, split):
    """Возвращает строки "полный_путь<TAB>текст" для одной части датасета (train или test)."""
    root = Path(dataset_dir).resolve()
    tsv = root / f"{split}.tsv"
    if not tsv.exists():
        print(f"  пропуск: нет файла {tsv}")
        return []
    rows = []
    with open(tsv, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            parts = line.split("\t", 1)
            if len(parts) < 2 or not parts[1].strip():
                continue
            name, text = parts[0], parts[1].strip()
            rows.append(f"{root / split / name}\t{text}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="папка для объединённого датасета")
    ap.add_argument("datasets", nargs="+", help="папки датасетов, которые нужно объединить")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for split in ("train", "test"):
        all_rows = []
        for d in args.datasets:
            rows = collect(d, split)
            print(f"{split}: {d} -> {len(rows)} фрагментов")
            all_rows.extend(rows)
        (out / f"{split}.tsv").write_text("\n".join(all_rows) + "\n", encoding="utf-8")
        print(f"{split}: всего {len(all_rows)} фрагментов -> {out / (split + '.tsv')}")


if __name__ == "__main__":
    main()
