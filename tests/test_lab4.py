# МТ-202
# Исмаилов Богдан — написал тесты для проверки данных и классификатора.

"""Автоматические тесты корректности аудита, нормализации, моделей и артефактов ЛР № 4."""

from __future__ import annotations

import csv
import unittest
import shutil
import wave
from unittest.mock import patch
from uuid import uuid4
from pathlib import Path

from collect import collect
from src.audit import audit_dataset, inspect_wav, read_csv_rows
from src.pipeline import normalize_text, train_dispatcher, run_full_experiment
from src.asr_vosk import transcribe_wav
from src.team import CATEGORIES, TEAM_MEMBERS

BASE_DIR = Path(__file__).resolve().parent.parent


class TestLab4Pipeline(unittest.TestCase):
    def setUp(self):
        self.root = BASE_DIR / (".test-" + uuid4().hex)
        self.root.mkdir()
        self.addCleanup(shutil.rmtree, self.root)
        for file in ("plan.csv", "cards.csv"):
            shutil.copy(BASE_DIR / file, self.root)
        rows = read_csv_rows(self.root / "plan.csv")
        speakers = {r["clip_id"]: r["speaker_id"] for r in read_csv_rows(BASE_DIR / "dataset.csv")}
        for row in rows:
            row["speaker_id"] = speakers[row["clip_id"]]
        with (self.root / "dataset.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        inbox = self.root / "inbox"
        inbox.mkdir()
        for form in (BASE_DIR / "recording").glob("S*.txt"):
            lines = form.read_text(encoding="utf-8-sig").splitlines()
            for i, line in enumerate(lines):
                if line.startswith("V05-"):
                    clip = line.split()[0]
                    text = clip.split("-")[1] + ", тест"
                    if "-B" in clip:
                        text += " тольконапроверке"
                    lines[i] += " " + text
                    with wave.open(str(inbox / (clip + ".wav")), "wb") as wav:
                        wav.setparams((1, 2, 16000, 0, "NONE", ""))
                        wav.writeframes(bytes([1, 0, 255, 255]) * 40000)
            (inbox / form.name).write_text("\n".join(lines), encoding="utf-8")
        with patch("builtins.print"):
            self.assertEqual(collect(self.root), 32)

    def test_import_is_idempotent(self):
        with patch("builtins.print"):
            self.assertEqual(collect(self.root), 32)
        rows = read_csv_rows(self.root / "dataset.csv")
        self.assertEqual(rows[0]["transcript_manual"], "account, тест")
        self.assertEqual(len(list((self.root / "audio").glob("*.wav"))), 32)

    def test_truncated_wav(self):
        wav = next((self.root / "audio").glob("*.wav"))
        wav.write_bytes(wav.read_bytes()[:-100])
        self.assertFalse(inspect_wav(wav)["valid"])
        self.assertIn(wav.name, " ".join(audit_dataset(self.root)["errors"]))

    def test_malformed_csv(self):
        (self.root / "dataset.csv").write_text("clip_id;wav_path\nа;b", encoding="utf-8")
        result = audit_dataset(self.root)
        self.assertFalse(result["ok"])
        self.assertIn("dataset.csv", result["errors"][0])

    def test_asr_segments_and_fresh_recognizer(self):
        wav = next((self.root / "audio").glob("*.wav"))
        with patch("src.asr_vosk.KaldiRecognizer") as recognizer:
            rec = recognizer.return_value
            rec.AcceptWaveform.side_effect = ([True, True] + [False] * 18) * 2
            rec.Result.side_effect = ['{"text":"раз"}', '{"text":"два"}'] * 2
            rec.FinalResult.return_value = '{"text":"три"}'
            for _ in range(2):
                self.assertEqual(transcribe_wav(wav, object()), "раз два три")
            self.assertEqual(recognizer.call_count, 2)

    def test_normalization_rules(self) -> None:
        self.assertEqual(normalize_text("Привет,  Wi-Fi не работает!"), "привет wi fi не работает")
        self.assertEqual(normalize_text(""), "")
        self.assertEqual(normalize_text("...___!!!"), "")

    def test_audit_passes_on_project(self) -> None:
        res = audit_dataset(self.root)
        self.assertTrue(res["ok"], msg=f"Ошибки аудита: {res['errors']}")
        self.assertEqual(res["summary"]["train_count"], 16)
        self.assertEqual(res["summary"]["test_count"], 16)
        self.assertEqual(res["summary"]["valid_wav_count"], 32)
        self.assertEqual(res["summary"]["overlap_cards"], [])

    def test_classifier_trains_only_on_train(self) -> None:
        rows = read_csv_rows(self.root / "dataset.csv")
        dispatcher = train_dispatcher(rows)
        self.assertEqual(dispatcher.train_size, 16)
        self.assertNotIn("тольконапроверке", dispatcher.vectorizer.vocabulary_)
        details = dispatcher.predict_with_details("Принтер мнёт бумагу и не печатает")
        self.assertIn(details["prediction"], CATEGORIES)
        self.assertAlmostEqual(sum(details["probabilities"].values()), 1.0, places=3)

    def test_required_output_artifacts_exist_and_match_templates(self) -> None:
        with patch("src.pipeline.load_vosk_model"), patch("src.pipeline.transcribe_wav", return_value="") as asr:
            result = run_full_experiment(self.root)
        self.assertEqual(asr.call_count, 16)
        self.assertEqual(result["metrics"]["empty_asr"], 16)
        self.assertEqual(result["metrics"]["macro_f1_manual"], 1.0)
        self.assertEqual(result["metrics"]["macro_f1_asr"], 0.1)
        self.assertEqual(result["metrics"]["macro_f1_diff"], -0.9)
        self.assertEqual(result["metrics"]["class_changes"], 12)
        self.assertEqual(result["report_text"].count("Клип "), 3)
        for member in TEAM_MEMBERS:
            self.assertIn(f"  {member['name']} ({member['speaker_id']})", result["report_text"].splitlines())
        pred_path = self.root / "predictions.csv"
        cm_man_path = self.root / "confusion_manual.csv"
        cm_asr_path = self.root / "confusion_asr.csv"
        report_path = self.root / "report.txt"

        for p in (pred_path, cm_man_path, cm_asr_path, report_path):
            self.assertTrue(p.is_file(), msg=f"Не найден файл: {p.name}")

        pred_rows = read_csv_rows(pred_path)
        self.assertEqual(len(pred_rows), 16)
        self.assertTrue(all(r["transcript_asr"] == "" for r in pred_rows))
        self.assertEqual(
            list(pred_rows[0].keys()),
            ["clip_id", "category", "transcript_manual", "transcript_asr", "pred_manual", "pred_asr"],
        )

        for cm_path in (cm_man_path, cm_asr_path):
            with cm_path.open("r", encoding="utf-8-sig", newline="") as f:
                matrix_rows = list(csv.reader(f))
            self.assertEqual(matrix_rows[0], ["true_category", *CATEGORIES])
            self.assertEqual([r[0] for r in matrix_rows[1:]], CATEGORIES)
            total = sum(int(cell) for r in matrix_rows[1:] for cell in r[1:])
            self.assertEqual(total, 16)


if __name__ == "__main__":
    unittest.main()
