# МТ-202
# Исаев Максим — реализовал импорт записей и расшифровок.

"""Сбор записей и расшифровок из inbox без изменения исходных файлов."""

import csv
import shutil
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

from src.audit import inspect_wav, read_csv_rows


def read_answers(path: Path, expected: set[str]) -> dict[str, str]:
    answers = {}
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip().startswith("V05-"):
            continue
        key, _, text = line.partition("=")
        key, text = key.strip(), text.strip()
        if key not in expected or key in answers or not text:
            raise ValueError(f"{path.name}, строка {number}. Проверьте код и текст для {key}")
        answers[key] = text
    missing = expected - answers.keys()
    if missing:
        raise ValueError(f"{path.name}. Не хватает строк для {', '.join(sorted(missing))}")
    return answers


def prepare_wav(source: Path, target: Path) -> None:
    if source.suffix.lower() == ".wav" and inspect_wav(source)["valid"]:
        shutil.copyfile(source, target)
    else:
        local = Path(sys.executable).with_name("ffmpeg.exe")
        ffmpeg = str(local) if local.is_file() else shutil.which("ffmpeg")
        if not ffmpeg:
            raise ValueError(f"{source.name} нужно преобразовать. Установите FFmpeg или экспортируйте "
                             "через Audacity в WAV PCM 16 бит, моно, 16000 Гц.")
        subprocess.run(
            [ffmpeg, "-nostdin", "-v", "error", "-i", str(source), "-vn", "-map_metadata", "-1",
             "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(target)],
            check=True,
        )
    info = inspect_wav(target)
    if not info["valid"]:
        raise ValueError(f"{source.name} — {info['error']}")
    if not 5 <= info["duration_sec"] <= 20:
        print(f"Проверьте длительность {source.name} ({info['duration_sec']} с)")


def collect(root: Path) -> int:
    inbox = root / "inbox"
    inbox.mkdir(exist_ok=True)
    rows = read_csv_rows(root / "dataset.csv")
    plan = read_csv_rows(root / "plan.csv")
    fields = ("clip_id", "card_id", "category", "split", "wav_path")
    def identity(row):
        return tuple(row[k] for k in fields)

    if len(rows) != 32 or sorted(map(identity, rows)) != sorted(map(identity, plan)):
        raise ValueError("Проверьте dataset.csv. Список карточек и имён WAV должен совпадать с plan.csv")
    speakers = sorted({r["speaker_id"] for r in rows})
    answers = {}
    for speaker in speakers:
        form = inbox / f"{speaker}.txt"
        if form.is_file():
            ids = {r["clip_id"] for r in rows if r["speaker_id"] == speaker}
            answers.update(read_answers(form, ids))
    if not answers:
        raise ValueError("Поместите заполненные S01.txt … S06.txt и записи в inbox. Можно по одному участнику.")

    pending = []
    sources = [f for f in inbox.iterdir() if f.is_file() and
               f.suffix.lower() in {".wav", ".m4a", ".aac", ".mp3", ".ogg", ".opus", ".flac", ".webm", ".3gp"}]
    for row in rows:
        key = row["clip_id"]
        if key not in answers:
            continue
        target = root / "audio" / f"{key}.wav"
        if target.exists() and row["transcript_manual"] == answers[key]:
            continue
        if target.exists() or row["transcript_manual"]:
            raise ValueError(f"{key} уже заполнен частично или отличается. Проверьте WAV и dataset.csv вручную.")
        matches = [p for p in sources if p.stem == key]
        if len(matches) != 1:
            raise ValueError(f"Для {key} нужен один аудиофайл в inbox. Найдено {len(matches)}.")
        pending.append((matches[0], target))
        row["transcript_manual"] = answers[key]

    if pending:
        temp = inbox / uuid4().hex
        temp.mkdir()
        try:
            for source, target in pending:
                prepare_wav(source, temp / target.name)
            with (temp / "dataset.csv").open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            (root / "audio").mkdir(exist_ok=True)
            for _, target in pending:
                (temp / target.name).rename(target)
            (temp / "dataset.csv").replace(root / "dataset.csv")
        finally:
            shutil.rmtree(temp)
    total = sum(bool(r["transcript_manual"].strip()) and (root / r["wav_path"]).is_file() for r in rows)
    print(f"Добавлено {len(pending)}. Собрано пар аудио и текста {total}/32.")
    return total


if __name__ == "__main__":
    try:
        collect(Path(__file__).resolve().parent)
    except (OSError, ValueError, csv.Error, KeyError, subprocess.CalledProcessError) as error:
        sys.exit(f"Сбор остановлен. {error}")
