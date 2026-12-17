"""Тесты проекта GraphoMindAI.

Запуск из корня проекта:
    python -m pytest tests -v
Если PyTorch не установлен, тесты будут пропущены (skipped).
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

torch = pytest.importorskip("torch")

from train import edit_distance, greedy_decode, read_tsv  # noqa: E402


# ---------- edit_distance (расстояние Левенштейна) ----------

def test_edit_distance_identical_strings():
    assert edit_distance("привет", "привет") == 0


def test_edit_distance_one_substitution():
    assert edit_distance("привет", "приват") == 1


def test_edit_distance_against_empty_string():
    assert edit_distance("", "abc") == 3
    assert edit_distance("abc", "") == 3


def test_edit_distance_works_on_word_lists():
    assert edit_distance(["a", "b"], ["b"]) == 1


def test_word_accuracy_can_exceed_char_accuracy():
    # эталон «aaaaaaaaa b», ответ «b»: по символам 10 ошибок, по словам 1
    assert edit_distance("aaaaaaaaa b", "b") == 10
    assert edit_distance(["aaaaaaaaa", "b"], ["b"]) == 1


# ---------- greedy_decode (расшифровка ответа CTC) ----------

def _logits(sequence, n_classes):
    """Ответ модели формы (T, 1, C): на каждом шаге побеждает один заданный класс."""
    one_hot = torch.nn.functional.one_hot(torch.tensor(sequence), n_classes).float()
    return one_hot.unsqueeze(1)


def test_greedy_decode_collapses_repeats_and_blanks():
    idx2char = {1: "п", 2: "р", 3: "и"}
    logits = _logits([1, 1, 0, 2, 2, 0, 3], 4)
    assert greedy_decode(logits, idx2char) == ["при"]


def test_greedy_decode_keeps_double_letter_split_by_blank():
    logits = _logits([1, 0, 1], 2)
    assert greedy_decode(logits, {1: "л"}) == ["лл"]


def test_greedy_decode_all_blanks_gives_empty_string():
    logits = _logits([0, 0, 0], 2)
    assert greedy_decode(logits, {1: "а"}) == [""]


# ---------- read_tsv (чтение файла с подписями) ----------

def test_read_tsv_skips_bad_lines(tmp_path):
    img_dir = tmp_path / "train"
    img_dir.mkdir()
    (img_dir / "a.png").write_bytes(b"")
    (img_dir / "b.png").write_bytes(b"")
    tsv = tmp_path / "train.tsv"
    tsv.write_text(
        "a.png\tМолдова\n"
        "b.png\tпродолжила борьбу\n"
        "missing.png\tнет файла\n"
        "a.png\t\n"
        "без табуляции\n",
        encoding="utf-8",
    )
    assert read_tsv(tsv, img_dir) == [
        (str(img_dir / "a.png"), "Молдова"),
        (str(img_dir / "b.png"), "продолжила борьбу"),
    ]


# ---------- recognizer и CLI ----------

def test_recognize_reports_missing_model(monkeypatch, tmp_path):
    import recognizer

    monkeypatch.setattr(recognizer, "MODEL_PATH", tmp_path / "no_such_model.pt")
    recognizer.load_model.cache_clear()
    with pytest.raises(FileNotFoundError):
        recognizer.recognize(Image.new("RGB", (40, 20), "white"))


def _run_cli(*args):
    env = {**os.environ, "PYTHONUTF8": "1"}
    return subprocess.run(
        [sys.executable, str(SRC / "cli.py"), *args],
        capture_output=True, text=True, encoding="utf-8", env=env, cwd=ROOT,
    )


def test_cli_without_arguments_prints_usage():
    result = _run_cli()
    assert result.returncode == 1
    assert "Использование" in result.stdout


def test_cli_reports_unreadable_image():
    result = _run_cli("no_such_file.jpg")
    assert result.returncode == 1
    assert "Не удалось открыть изображение" in result.stdout
