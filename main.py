# МТ-202
# Соболев Вадим — добавил запуск эксперимента и режим проверки данных.

"""Главная CLI-точка входа для аудита, распознавания Vosk и парной оценки."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.audit import audit_dataset

DEFAULT_MODEL_DIR = Path("models/vosk-model-small-ru-0.22")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ЛР № 4 (Вариант 05): аудит датасета, Vosk ASR и парная классификация."
    )
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=Path("."),
        help="Корневая директория с dataset.csv, plan.csv, cards.csv и audio/ (по умолчанию: .)",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=DEFAULT_MODEL_DIR,
        help=f"Путь к распакованной модели Vosk (по умолчанию: {DEFAULT_MODEL_DIR})",
    )
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="Выполнить только проверку датасета и формата WAV без запуска ASR и классификатора.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    base_dir = args.base_dir.resolve()
    model_dir = args.model_dir if args.model_dir.is_absolute() else (base_dir / args.model_dir)

    if args.audit_only:
        res = audit_dataset(base_dir)
        s = res["summary"]
        print(f"Аудит: {'УСПЕШНО' if res['ok'] else 'ОШИБКИ'}")
        if s:
            print(f"Строк: {s['total_rows']} (train={s['train_count']}, test={s['test_count']})")
            print(f"Валидных WAV: {s['valid_wav_count']}/{s['total_rows']}")
            print(f"Дикторов: {s['speakers_count']}")
        for warn in res["warnings"]:
            print(f"[WARN] {warn}")
        for err in res["errors"]:
            print(f"[ERR]  {err}")
        return 0 if res["ok"] else 1

    try:
        from src.pipeline import run_full_experiment
        payload = run_full_experiment(base_dir=base_dir, model_dir=model_dir)
    except Exception as exc:
        print(f"[ОШИБКА] {exc}", file=sys.stderr)
        return 1

    m = payload["metrics"]
    print("=== ЛР № 4 — Эксперимент завершён ===")
    print(f"Macro-F1 (manual): {m['macro_f1_manual']:.4f}")
    print(f"Macro-F1 (ASR):    {m['macro_f1_asr']:.4f}")
    print(f"Разница (ASR-man): {m['macro_f1_diff']:+.4f}")
    print(f"Смен класса:       {m['class_changes']}")
    print(f"Пустых ASR:        {m['empty_asr']}")
    print("Созданы файлы: predictions.csv, confusion_manual.csv, confusion_asr.csv, report.txt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
