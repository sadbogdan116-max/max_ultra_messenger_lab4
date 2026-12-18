# МТ-202
# Кравченко Андрей — настроил распознавание речи через Vosk.

"""Модуль локального распознавания речи с использованием русской модели Vosk."""

from __future__ import annotations

import json
import wave
from pathlib import Path
from typing import Iterable

from vosk import KaldiRecognizer, Model, SetLogLevel

from src.audit import EXPECTED_CHANNELS, EXPECTED_FRAMERATE, EXPECTED_SAMPWIDTH

DEFAULT_MODEL_DIR = Path("models") / "vosk-model-small-ru-0.22"
CHUNK_FRAMES = 4000


def validate_model_dir(model_dir: Path) -> Path:
    """Проверяет наличие распакованной модели Vosk (папки am и conf)."""
    if not model_dir.is_dir():
        raise FileNotFoundError(
            f"Папка модели Vosk не найдена: {model_dir}. "
            "Скачайте vosk-model-small-ru-0.22 и распакуйте в models/vosk-model-small-ru-0.22."
        )
    if not (model_dir / "am").is_dir() or not (model_dir / "conf").is_dir():
        raise FileNotFoundError(
            f"В папке модели Vosk {model_dir} должны присутствовать каталоги 'am' и 'conf'."
        )
    return model_dir


def load_vosk_model(model_dir: Path = DEFAULT_MODEL_DIR) -> Model:
    """Загружает локальную модель Vosk, подавляя лишний отладочный вывод."""
    SetLogLevel(-1)
    validate_model_dir(model_dir)
    return Model(str(model_dir))


def transcribe_wav(wav_path: Path, model: Model) -> str:
    """
    Распознаёт один WAV-файл (PCM 16-бит, моно, 16000 Гц).
    Для каждого файла создаётся новый KaldiRecognizer; завершённые сегменты
    объединяются по порядку произнесения вместе с финальным сегментом.
    """
    with wave.open(str(wav_path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        nframes = wf.getnframes()

        if (
            channels != EXPECTED_CHANNELS
            or sampwidth != EXPECTED_SAMPWIDTH
            or framerate != EXPECTED_FRAMERATE
            or nframes <= 0
        ):
            raise ValueError(
                f"Неподдерживаемый формат WAV '{wav_path}': "
                f"channels={channels}, sampwidth={sampwidth}, framerate={framerate}, nframes={nframes}"
            )

        recognizer = KaldiRecognizer(model, framerate)
        recognizer.SetWords(False)

        segments: list[str] = []
        while True:
            data = wf.readframes(CHUNK_FRAMES)
            if len(data) == 0:
                break
            if recognizer.AcceptWaveform(data):
                part = json.loads(recognizer.Result()).get("text", "").strip()
                if part:
                    segments.append(part)

        final_part = json.loads(recognizer.FinalResult()).get("text", "").strip()
        if final_part:
            segments.append(final_part)

    return " ".join(segments).strip()


def transcribe_batch(wav_paths: Iterable[Path], model: Model) -> list[str]:
    """Последовательно распознаёт набор WAV-файлов."""
    return [transcribe_wav(path, model) for path in wav_paths]
