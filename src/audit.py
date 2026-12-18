# МТ-202
# Антонов Александр — добавил проверку WAV, разметки и разбиения выборки.

"""Модуль аудита и валидации датасета (раздел 4, пункты 1–2 методических указаний)."""

from __future__ import annotations

import csv
import struct
import wave
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.team import CATEGORIES

EXPECTED_CHANNELS = 1
EXPECTED_SAMPWIDTH = 2  # 16 бит
EXPECTED_FRAMERATE = 16000


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    """Читает CSV в кодировке UTF-8 с BOM (utf-8-sig)."""
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, strict=True)
        if reader.fieldnames and len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError("повторяющиеся имена столбцов")
        rows = []
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"строка {reader.line_num}: неверное число полей. Проверьте запятые и кавычки")
            rows.append(row)
        return rows


def inspect_wav(wav_path: Path) -> dict[str, Any]:
    """Проверяет формат WAV PCM 16 бит, моно, 16 000 Гц и наличие кадров."""
    info: dict[str, Any] = {
        "exists": wav_path.is_file(),
        "valid": False,
        "channels": None,
        "sampwidth": None,
        "framerate": None,
        "nframes": None,
        "duration_sec": 0.0,
        "error": None,
    }
    if not info["exists"]:
        info["error"] = f"файл не найден: {wav_path.as_posix()}"
        return info

    try:
        with wave.open(str(wav_path), "rb") as wf:
            channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            nframes = wf.getnframes()
            comptype = wf.getcomptype()
            remaining = nframes * channels * sampwidth
            silent = True
            while remaining:
                chunk = wf.readframes(8192)
                if not chunk:
                    raise ValueError("данные обрезаны, кадров меньше, чем в заголовке")
                remaining -= len(chunk)
                if silent and any(chunk):
                    silent = False
    except (wave.Error, EOFError, OSError, ValueError, struct.error, ZeroDivisionError) as exc:
        info["error"] = f"ошибка чтения WAV: {exc}"
        return info

    info.update(
        {
            "channels": channels,
            "sampwidth": sampwidth,
            "framerate": framerate,
            "nframes": nframes,
            "duration_sec": round(nframes / framerate, 2) if framerate else 0.0,
        }
    )

    reasons: list[str] = []
    if comptype != "NONE":
        reasons.append(f"сжатие {comptype} (нужен PCM)")
    if channels != EXPECTED_CHANNELS:
        reasons.append(f"каналов={channels} (нужно 1)")
    if sampwidth != EXPECTED_SAMPWIDTH:
        reasons.append(f"ширина={sampwidth} байт (нужно 2)")
    if framerate != EXPECTED_FRAMERATE:
        reasons.append(f"частота={framerate} Гц (нужно 16000)")
    if nframes <= 0:
        reasons.append("нет аудиокадров (nframes=0)")

    elif silent and sampwidth == 2:
        reasons.append("все отсчёты равны нулю, проверьте микрофон")

    if reasons:
        info["error"] = "; ".join(reasons)
    else:
        info["valid"] = True
    return info


def audit_dataset(base_dir: Path) -> dict[str, Any]:
    """Выполняет полный аудит dataset.csv, plan.csv, cards.csv и WAV-файлов."""
    dataset_path = base_dir / "dataset.csv"
    plan_path = base_dir / "plan.csv"
    cards_path = base_dir / "cards.csv"

    errors: list[str] = []
    warnings: list[str] = []

    tables = {}
    for path, key, fields in [
        (dataset_path, "clip_id", "clip_id wav_path speaker_id card_id category split transcript_manual"),
        (plan_path, "clip_id", "clip_id wav_path card_id category split"),
        (cards_path, "card_id", "card_id category split scenario"),
    ]:
        try:
            rows = read_csv_rows(path)
        except (ValueError, csv.Error, OSError) as exc:
            errors.append(f"{path.name}: {exc}")
            continue
        if len(rows) != 32:
            errors.append(f"{path.name}: ожидалось 32 строки данных, получено {len(rows)}")
        missing = set(fields.split()) - set(rows[0] if rows else {})
        if missing:
            errors.append(f"{path.name}: отсутствуют поля {', '.join(sorted(missing))}. Разделитель — запятая")
            continue
        seen = set()
        for idx, row in enumerate(rows, 2):
            if row[key] in seen:
                errors.append(f"{path.name} строка {idx}: дубликат {key} {row[key]}")
            seen.add(row[key])
            for field in fields.split():
                if field != "transcript_manual" and row[field] != row[field].strip():
                    errors.append(f"{path.name} строка {idx}: лишние пробелы в {field}")
        tables[path] = rows
    if errors:
        return {"ok": False, "errors": errors, "warnings": warnings, "summary": {}, "wav_details": {}}

    dataset_rows, plan_rows, cards_rows = tables[dataset_path], tables[plan_path], tables[cards_path]
    cards_by_id = {row["card_id"]: row for row in cards_rows}
    plan_by_clip = {row["clip_id"]: row for row in plan_rows}

    seen_clips: set[str] = set()
    seen_wavs: set[str] = set()
    split_cards: dict[str, set[str]] = {"train": set(), "test": set()}
    class_counts: dict[str, Counter[str]] = {
        "train": Counter(),
        "test": Counter(),
    }
    speaker_counts: dict[str, dict[str, int]] = defaultdict(
        lambda: {"train": 0, "test": 0, "total": 0}
    )
    wav_details: dict[str, dict[str, Any]] = {}

    for idx, row in enumerate(dataset_rows, start=2):
        clip_id = (row.get("clip_id") or "").strip()
        wav_rel = (row.get("wav_path") or "").strip()
        speaker_id = (row.get("speaker_id") or "").strip()
        card_id = (row.get("card_id") or "").strip()
        category = (row.get("category") or "").strip()
        split = (row.get("split") or "").strip()
        transcript = (row.get("transcript_manual") or "").strip()

        if not clip_id:
            errors.append(f"dataset.csv строка {idx}: пустой clip_id")
        elif clip_id in seen_clips:
            errors.append(f"dataset.csv строка {idx}: дубликат clip_id '{clip_id}'")
        seen_clips.add(clip_id)

        if not wav_rel:
            errors.append(f"dataset.csv строка {idx} ({clip_id}): пустой wav_path")
        elif wav_rel in seen_wavs:
            errors.append(f"dataset.csv строка {idx}: дубликат wav_path '{wav_rel}'")
        seen_wavs.add(wav_rel)

        plan_row = plan_by_clip.get(clip_id)
        if plan_row is None:
            errors.append(f"dataset.csv строка {idx}: clip_id '{clip_id}' отсутствует в plan.csv")
        else:
            for col in ("wav_path", "card_id", "category", "split"):
                if (row.get(col) or "").strip() != (plan_row.get(col) or "").strip():
                    errors.append(
                        f"dataset.csv строка {idx} ({clip_id}): поле '{col}'='{row.get(col)}' "
                        f"не совпадает с plan.csv ('{plan_row.get(col)}')"
                    )

        card_row = cards_by_id.get(card_id)
        if card_row is None:
            errors.append(f"dataset.csv строка {idx} ({clip_id}): card_id '{card_id}' не найден в cards.csv")
        else:
            if category != card_row["category"].strip():
                errors.append(
                    f"dataset.csv строка {idx} ({clip_id}): категория '{category}' "
                    f"не совпадает с cards.csv ('{card_row['category']}')"
                )
            if split != card_row["split"].strip():
                errors.append(
                    f"dataset.csv строка {idx} ({clip_id}): split '{split}' "
                    f"не совпадает с cards.csv ('{card_row['split']}')"
                )

        if card_id in split_cards.get(split, set()):
            errors.append(f"dataset.csv строка {idx}: дубликат карточки {card_id}")
        if not speaker_id:
            errors.append(f"dataset.csv строка {idx} ({clip_id}): не заполнен speaker_id")
        else:
            speaker_counts[speaker_id]["total"] += 1
            if split in ("train", "test"):
                speaker_counts[speaker_id][split] += 1

        if not transcript:
            errors.append(f"dataset.csv строка {idx} ({clip_id}): пустой transcript_manual")

        if split in ("train", "test"):
            split_cards[split].add(card_id)
            class_counts[split][category] += 1
        else:
            errors.append(f"dataset.csv строка {idx} ({clip_id}): некорректный split '{split}'")

        wav_info = inspect_wav(base_dir / wav_rel) if wav_rel else {"valid": False, "error": "пустой путь"}
        wav_details[clip_id] = wav_info
        if not wav_info["valid"]:
            errors.append(
                f"dataset.csv строка {idx} ({clip_id}), файл '{wav_rel}': {wav_info['error']}"
            )
        elif not 5 <= wav_info["duration_sec"] <= 20:
            warnings.append(f"{clip_id}: проверьте длительность, ориентир 5–20 с ({wav_info['duration_sec']} с)")

    # Проверка баланса классов: по 4 записи на категорию в train и test
    for split_name in ("train", "test"):
        for cat in CATEGORIES:
            cnt = class_counts[split_name][cat]
            if cnt != 4:
                errors.append(
                    f"Баланс классов ({split_name}): категория '{cat}' содержит {cnt} записей вместо 4"
                )

    # Проверка отсутствия общих карточек между train и test
    overlap_cards = split_cards["train"] & split_cards["test"]
    if overlap_cards:
        errors.append(
            f"Обнаружены общие карточки между train и test: {', '.join(sorted(overlap_cards))}"
        )

    train_speakers = {s for s, c in speaker_counts.items() if c["train"] > 0}
    test_speakers = {s for s, c in speaker_counts.items() if c["test"] > 0}
    unseen_test_speakers = sorted(test_speakers - train_speakers)

    summary = {
        "total_rows": len(dataset_rows),
        "train_count": sum(class_counts["train"].values()),
        "test_count": sum(class_counts["test"].values()),
        "valid_wav_count": sum(1 for v in wav_details.values() if v.get("valid")),
        "class_counts": {
            "train": {cat: class_counts["train"][cat] for cat in CATEGORIES},
            "test": {cat: class_counts["test"][cat] for cat in CATEGORIES},
        },
        "speakers_count": len(speaker_counts),
        "speaker_counts": dict(sorted(speaker_counts.items())),
        "overlap_cards": sorted(overlap_cards),
        "all_test_speakers_in_train": len(unseen_test_speakers) == 0,
        "unseen_test_speakers": unseen_test_speakers,
        "checks": {
            "plan_match": len(dataset_rows) == len(plan_rows) and not any("plan.csv" in e for e in errors),
            "cards_match": not any("cards.csv" in e for e in errors),
            "unique_ids_and_paths": not any("дубликат" in e for e in errors),
            "speakers_filled": not any("speaker_id" in e for e in errors),
            "transcripts_filled": not any("transcript_manual" in e for e in errors),
            "wav_format_valid": all(v.get("valid") for v in wav_details.values()) and len(wav_details) == 32,
            "class_balance_4x4": all(class_counts[s][c] == 4 for s in ("train", "test") for c in CATEGORIES),
            "no_card_leakage": len(overlap_cards) == 0,
        },
    }

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "summary": summary,
        "wav_details": wav_details,
    }
