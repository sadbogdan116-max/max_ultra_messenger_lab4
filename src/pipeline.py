# МТ-202
# Давлатов Мансур — реализовал классификацию и расчёт macro-F1.

"""Модуль нормализации, обучения классификатора, парного эксперимента и отчётности."""

from __future__ import annotations

import csv
import platform
import re
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score

from src.asr_vosk import DEFAULT_MODEL_DIR, load_vosk_model, transcribe_wav
from src.audit import audit_dataset, read_csv_rows
from src.team import (
    CATEGORIES,
    CATEGORY_LABELS,
    GROUP_NAME,
    TEAM_MEMBERS,
    VARIANT_ID,
    VARIANT_TITLE,
)

# Зафиксированные до проверки на test настройки TF-IDF и логистической регрессии
TFIDF_PARAMS = {
    "ngram_range": (1, 2),
    "sublinear_tf": True,
    "min_df": 1,
}
LOGREG_PARAMS = {
    "C": 5.0,
    "max_iter": 1000,
    "random_state": 42,
}


def normalize_text(text: str) -> str:
    """
    Единообразная нормализация текста:
    1) приведение к нижнему регистру;
    2) замена пунктуации и подчёркиваний на пробелы;
    3) схлопывание лишних пробелов.
    Пустая строка остаётся пустой строкой.
    """
    if not text:
        return ""
    lowered = text.lower()
    cleaned = re.sub(r"[^\w\s]|_", " ", lowered)
    return re.sub(r"\s+", " ", cleaned).strip()


@dataclass
class TrainedDispatcher:
    """Обученный классификатор заявок на базе TF-IDF + LogisticRegression."""

    vectorizer: TfidfVectorizer
    classifier: LogisticRegression
    train_size: int

    def predict_with_details(self, raw_text: str) -> dict[str, Any]:
        """Возвращает нормализованный текст, предсказанный класс, вероятности и ключевые токены."""
        norm = normalize_text(raw_text)
        vec = self.vectorizer.transform([norm])
        pred = str(self.classifier.predict(vec)[0])
        probs_arr = self.classifier.predict_proba(vec)[0]
        classes = list(self.classifier.classes_)
        probabilities = {cls: round(float(prob), 4) for cls, prob in zip(classes, probs_arr)}

        # Топ-6 признаков (n-грамм), повлиявших на выбор предсказанного класса
        feature_names = self.vectorizer.get_feature_names_out()
        class_idx = classes.index(pred)
        coef_row = self.classifier.coef_[class_idx]
        nonzero_indices = vec.nonzero()[1]

        contributions = []
        for col_idx in nonzero_indices:
            tfidf_val = float(vec[0, col_idx])
            weight = float(coef_row[col_idx])
            score = tfidf_val * weight
            contributions.append(
                {
                    "token": str(feature_names[col_idx]),
                    "tfidf": round(tfidf_val, 4),
                    "coef": round(weight, 4),
                    "contribution": round(score, 4),
                }
            )
        contributions.sort(key=lambda item: abs(item["contribution"]), reverse=True)

        return {
            "normalized": norm,
            "prediction": pred,
            "probabilities": {c: probabilities.get(c, 0.0) for c in CATEGORIES},
            "top_features": contributions[:6],
        }


def train_dispatcher(dataset_rows: list[dict[str, str]]) -> TrainedDispatcher:
    """Обучает TF-IDF и логистическую регрессию строго на ручных расшифровках train."""
    train_rows = [r for r in dataset_rows if r["split"] == "train"]
    x_train = [normalize_text(r["transcript_manual"]) for r in train_rows]
    y_train = [r["category"] for r in train_rows]

    vectorizer = TfidfVectorizer(**TFIDF_PARAMS)
    x_matrix = vectorizer.fit_transform(x_train)

    classifier = LogisticRegression(**LOGREG_PARAMS)
    classifier.fit(x_matrix, y_train)

    return TrainedDispatcher(
        vectorizer=vectorizer,
        classifier=classifier,
        train_size=len(train_rows),
    )


def write_confusion_csv(path: Path, matrix: list[list[int]]) -> None:
    """Сохраняет матрицу ошибок строго по шаблону Матрица_ошибок_шаблон.csv."""
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["true_category", *CATEGORIES])
        for label, row_vals in zip(CATEGORIES, matrix):
            writer.writerow([label, *[int(v) for v in row_vals]])


def write_predictions_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Сохраняет predictions.csv строго по шаблону Шаблоны/predictions.csv."""
    fieldnames = [
        "clip_id",
        "category",
        "transcript_manual",
        "transcript_asr",
        "pred_manual",
        "pred_asr",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in fieldnames})


def select_three_clips_for_analysis(test_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Выбирает 3 клипа для разбора (раздел 4, п. 7):
    сначала ошибки (pred_manual != category или pred_asr != category) или смены класса,
    затем при нехватке — клипы с сохранившимся предсказанием.
    """
    changed_or_err = [
        r
        for r in test_results
        if r["changed"] or r["pred_manual"] != r["category"] or r["pred_asr"] != r["category"]
    ]
    # Приоритет: сначала те, где сменился класс после ASR, потом ошибки ручного текста
    changed_or_err.sort(
        key=lambda r: (
            0 if r["changed"] else 1,
            0 if r["pred_asr"] != r["category"] else 1,
            r["clip_id"],
        )
    )
    selected = changed_or_err[:3]
    if len(selected) < 3:
        used_ids = {r["clip_id"] for r in selected}
        rest = [r for r in test_results if r["clip_id"] not in used_ids]
        selected.extend(rest[: 3 - len(selected)])
    return selected


def describe_confusion_errors(matrix: list[list[int]], title: str) -> str:
    """Формирует текстовое пояснение к наиболее частым ошибкам по матрице."""
    mistakes: list[tuple[int, str, str]] = []
    for i, true_cat in enumerate(CATEGORIES):
        for j, pred_cat in enumerate(CATEGORIES):
            if i != j and matrix[i][j] > 0:
                mistakes.append((int(matrix[i][j]), true_cat, pred_cat))
    mistakes.sort(reverse=True)
    if not mistakes:
        return f"{title}: все 16 тестовых заявок классифицированы без ошибок."
    peak = mistakes[0][0]
    most_frequent = [f"{a} → {b}" for n, a, b in mistakes if n == peak]
    if peak == 1:
        return f"{title}. Все ошибочные пары классов встретились по одному разу."
    return (f"{title}. Чаще всего модель путала классы в направлении "
            f"{', '.join(most_frequent)}. Число случаев на каждую такую пару — {peak}.")


def format_matrix_text(matrix: list[list[int]]) -> str:
    """Форматирует матрицу ошибок в читаемую таблицу для report.txt."""
    corner = "true\\pred"
    header = f"{corner:<12}" + "".join(f"{c:<10}" for c in CATEGORIES)
    lines = [header]
    for label, row in zip(CATEGORIES, matrix):
        lines.append(f"{label:<12}" + "".join(f"{int(val):<10}" for val in row))
    return "\n".join(line.rstrip() for line in lines)


def explain_features(clip, vectorizer, training_terms):
    """Сравниваем только признаки из обучающего словаря, не меняя предсказания."""
    analyze = vectorizer.build_analyzer()
    manual = set(analyze(clip["norm_manual"])) & vectorizer.vocabulary_.keys()
    automatic = set(analyze(clip["norm_asr"])) & vectorizer.vocabulary_.keys()
    lines = []
    if manual == automatic:
        lines.append("Состав признаков из словаря обучения остался прежним.")
    for terms, action in [(manual - automatic, "Только в ручном тексте"), (automatic - manual, "Только у Vosk")]:
        if terms:
            lines.append(f"{action} из словаря обучения — " + ", ".join(f"«{t}»" for t in sorted(terms)) + ".")
    for label, key in [("Ручной текст", "manual_details"), ("Vosk", "asr_details")]:
        detail = clip[key]
        support = next((f for f in detail["top_features"] if f["contribution"] > 0), None)
        if support:
            word = support["token"]
            examples = [cid for cid, terms in training_terms.items() if word in terms]
            lines.append(f"{label}. Наибольший положительный вклад в оценку {detail['prediction']} "
                         f"дал признак «{word}». В обучении он встречался в {', '.join(examples)}.")
    return "\n  ".join(lines)


def build_report_text(
    audit_res: dict[str, Any],
    metrics: dict[str, Any],
    test_results: list[dict[str, Any]],
    selected_three: list[dict[str, Any]],
    model_name: str,
) -> str:
    """Генерирует текстовый отчёт report.txt по структуре Шаблоны/report.txt."""
    summary = audit_res["summary"]
    speaker_lines = [
        f"  {spk:<16}{cnt['train']:>6}{cnt['test']:>6}{cnt['total']:>7}"
        for spk, cnt in summary.get("speaker_counts", {}).items()
    ]
    checks = summary.get("checks", {})
    checks_lines = [
        f"  - Соответствие plan.csv: {'OK' if checks.get('plan_match') else 'ОШИБКА'}",
        f"  - Соответствие cards.csv: {'OK' if checks.get('cards_match') else 'ОШИБКА'}",
        f"  - Уникальность clip_id и wav_path: {'OK' if checks.get('unique_ids_and_paths') else 'ОШИБКА'}",
        f"  - Заполненность speaker_id и transcript_manual: {'OK' if checks.get('speakers_filled') and checks.get('transcripts_filled') else 'ОШИБКА'}",
        f"  - Формат WAV (PCM 16-бит, моно, 16000 Гц): {'OK' if checks.get('wav_format_valid') else 'ОШИБКА'}",
        f"  - Баланс 4x4 по классам: {'OK' if checks.get('class_balance_4x4') else 'ОШИБКА'}",
        f"  - Отсутствие общих карточек в train/test: {'OK' if checks.get('no_card_leakage') else 'ОШИБКА'}",
    ]

    manual_errs = [r for r in test_results if r["pred_manual"] != r["category"]]
    asr_only_errs = [
        r for r in test_results if r["pred_manual"] == r["category"] and r["pred_asr"] != r["category"]
    ]
    changed_clips = [r for r in test_results if r["changed"]]

    clip_blocks: list[str] = []
    for idx, clip in enumerate(selected_three, start=1):
        man_tokens = ", ".join(
            f"{f['token']} ({f['contribution']:+.3f})" for f in clip["manual_details"]["top_features"][:4]
        ) or "нет весомых совпадений в словаре train"
        asr_tokens = ", ".join(
            f"{f['token']} ({f['contribution']:+.3f})" for f in clip["asr_details"]["top_features"][:4]
        ) or "нет весомых совпадений в словаре train"
        man_words = set(clip["norm_manual"].split())
        asr_words = set(clip["norm_asr"].split())
        lost_words = sorted(man_words - asr_words)
        extra_words = sorted(asr_words - man_words)
        diff_note = (
            f"Только в ручном тексте — {', '.join(lost_words) or 'нет'}. "
            f"Только в ASR — {', '.join(extra_words) or 'нет'}."
        )
        if not clip["asr_details"]["top_features"]:
            explanation = "В тексте Vosk нет признаков из словаря train. Решение определяется свободными членами модели."
        elif clip["changed"]:
            explanation = "После распознавания изменился класс. " + (
                "На тексте Vosk классификатор выбрал верную категорию." if clip["pred_asr"] == clip["category"]
                else "Ручной текст классифицирован верно, автоматический ошибочно."
                if clip["pred_manual"] == clip["category"] else "Оба предсказания ошибочны."
            )
        else:
            explanation = "Модель сохранила " + ("верный класс." if clip["pred_manual"] == clip["category"] else "ошибочный класс.")
        clip_blocks.append(
            f"Клип {idx}: {clip['clip_id']} (диктор {clip['speaker_id']})\n"
            f"  Истинный класс: {clip['category']} ({CATEGORY_LABELS[clip['category']]})\n"
            f"  Ручной текст:        {clip['transcript_manual']}\n"
            f"  Автоматический (ASR): {clip['transcript_asr'] or '<ПУСТО>'}\n"
            f"  Предсказание (ручной): {clip['pred_manual']} | Предсказание (ASR): {clip['pred_asr']}\n"
            f"  Ключевые n-граммы (ручной): {man_tokens}\n"
            f"  Ключевые n-граммы (ASR):    {asr_tokens}\n"
            f"  Различия словарей:      {diff_note}\n"
            f"  {clip['feature_evidence']}\n"
            f"  {explanation}\n"
        )

    if summary.get("all_test_speakers_in_train"):
        speaker_conclusion = (
            "Все дикторы из тестовой выборки также присутствовали в обучающей выборке train. "
            "Следовательно, по данному эксперименту нельзя делать вывод о качестве распознавания и классификации "
            "на совершенно новых голосах, не представленных в обучении."
        )
    else:
        speaker_conclusion = (
            f"В тесте присутствуют дикторы, не входившие в train: {', '.join(summary.get('unseen_test_speakers', []))}. "
            "Это позволяет частично оценить переносимость модели на новые голоса."
        )

    manual_err_note = (
        "На ручном тексте ошибок не возникло (16/16 верных предсказаний)."
        if not manual_errs
        else "На ручном тексте ошибки возникли на клипах: "
        + ", ".join(f"{r['clip_id']} ({r['category']} -> {r['pred_manual']})" for r in manual_errs)
        + "."
    )
    asr_err_note = (
        "После распознавания Vosk новых ошибок по сравнению с ручным текстом не появилось."
        if not asr_only_errs
        else "После распознавания Vosk появились дополнительные ошибки на клипах: "
        + ", ".join(f"{r['clip_id']} ({r['category']} -> {r['pred_asr']})" for r in asr_only_errs)
        + "."
    )
    changed_note = (
        "Ни одна заявка не сменила предсказанную категорию между ручным и ASR-прогоном."
        if not changed_clips
        else "Категорию после ASR сменили заявки: "
        + ", ".join(f"{r['clip_id']} ({r['pred_manual']} -> {r['pred_asr']})" for r in changed_clips)
        + "."
    )

    lines = [
        "ЛР № 4. Голосовая диспетчерская",
        f"Группа и участники: {GROUP_NAME}",
        *[f"  {m['name']} ({m['speaker_id']})" for m in TEAM_MEMBERS],
        f"Номер и название варианта: Вариант {VARIANT_ID}. {VARIANT_TITLE}",
        "",
        "1. Данные",
        f"Количество WAV: train = {summary['train_count']}, test = {summary['test_count']}, всего = {summary['total_rows']}.",
        "  Категория        train  test  всего",
        *[
            f"  {cat:<16}{summary['class_counts']['train'][cat]:>6}{summary['class_counts']['test'][cat]:>6}"
            f"{sum(summary['class_counts'][s][cat] for s in ('train', 'test')):>7}   {CATEGORY_LABELS[cat]}"
            for cat in CATEGORIES
        ],
        "",
        f"Число дикторов: {summary['speakers_count']}",
        "  Диктор           train  test  всего",
        *speaker_lines,
        "",
        "Результаты проверок аудита:",
        *checks_lines,
        *[f"  Примечание. {w}" for w in audit_res["warnings"]],
        *[f"  В записи {r['clip_id']} часть слова не слышна. Это отмечено многоточием в расшифровке. Запись включена в оценку."
          for r in test_results if "…" in r["transcript_manual"]],
        "",
        "2. Метод",
        f"Версия Python: {platform.python_version()} | scikit-learn: {version('scikit-learn')} | vosk: {version('vosk')}",
        f"Модель Vosk: {model_name}",
        "Правила нормализации: нижний регистр, замена пунктуации и '_' пробелами, схлопывание повторяющихся пробелов (пустой ASR сохраняется как '').",
        f"Настройки TF-IDF: ngram_range={TFIDF_PARAMS['ngram_range']}, sublinear_tf={TFIDF_PARAMS['sublinear_tf']}, min_df={TFIDF_PARAMS['min_df']}.",
        f"Настройки LogisticRegression: C={LOGREG_PARAMS['C']}, max_iter={LOGREG_PARAMS['max_iter']}, random_state={LOGREG_PARAMS['random_state']}.",
        "Словарь TF-IDF и логистическая регрессия обучены на 16 ручных расшифровках train. Для test применён transform() без дообучения.",
        "На вход модели поступает только текст. Формы слов сохраняются, буквы е и ё различаются.",
        "Macro-F1 считается по четырём классам с zero_division=0. В обоих прогонах использованы все тестовые WAV.",
        "",
        "3. Результаты на одних и тех же 16 клипах",
        f"Macro-F1 для ручного текста: {metrics['macro_f1_manual']:.4f}",
        f"Macro-F1 для автоматического текста: {metrics['macro_f1_asr']:.4f}",
        f"Разница (автоматический минус ручной): {metrics['macro_f1_diff']:+.4f}",
        f"Число записей со сменой категории: {metrics['class_changes']}",
        f"Число пустых автоматических расшифровок: {metrics['empty_asr']}",
        "F1 по категориям (ручной, Vosk):",
        *[f"  {cat:<10} {metrics['per_class_f1_manual'][cat]:.4f}  {metrics['per_class_f1_asr'][cat]:.4f}" for cat in CATEGORIES],
        "Строки матриц соответствуют истинным классам, столбцы — предсказанным.",
        "Матрица ошибок (ручной текст):",
        format_matrix_text(metrics["confusion_manual"]),
        describe_confusion_errors(metrics["confusion_manual"], "Пояснение (ручной текст)"),
        "",
        "Матрица ошибок (автоматический текст Vosk):",
        format_matrix_text(metrics["confusion_asr"]),
        describe_confusion_errors(metrics["confusion_asr"], "Пояснение (ASR текст)"),
        "",
        "4. Разбор трёх клипов",
        "Для каждого текста показаны признаки с наибольшим абсолютным вкладом в оценку выбранного класса.",
        "Вклад равен TF-IDF × коэффициент класса. Плюс повышает оценку, минус снижает её.",
        *clip_blocks,
        "",
        "5. Вывод",
        f"Верных ответов на ручном тексте — {16-len(manual_errs)} из 16, на тексте Vosk — "
        f"{sum(r['pred_asr'] == r['category'] for r in test_results)} из 16.",
        changed_note,
        manual_err_note,
        asr_err_note,
        f"На {len(test_results) - len(changed_clips)} из {len(test_results)} записей класс остался прежним. "
        "Изменение Macro-F1 отражает результат классификации и само по себе не измеряет точность распознавания слов.",
        speaker_conclusion,
        "",
    ]
    return "\n".join(lines)


def run_full_experiment(
    base_dir: Path,
    model_dir: Path = DEFAULT_MODEL_DIR,
) -> dict[str, Any]:
    """Запускает аудит, локальное распознавание Vosk, обучение и парную оценку."""
    audit_res = audit_dataset(base_dir)
    if not audit_res["ok"]:
        raise RuntimeError(
            "Аудит датасета не пройден:\n" + "\n".join(f" - {e}" for e in audit_res["errors"])
        )

    dataset_rows = read_csv_rows(base_dir / "dataset.csv")

    model = load_vosk_model(model_dir)
    dispatcher = train_dispatcher(dataset_rows)

    test_rows = [r for r in dataset_rows if r["split"] == "test"]
    test_results: list[dict[str, Any]] = []

    for row in test_rows:
        wav_file = base_dir / row["wav_path"]
        raw_asr = transcribe_wav(wav_file, model)

        man_details = dispatcher.predict_with_details(row["transcript_manual"])
        asr_details = dispatcher.predict_with_details(raw_asr)

        test_results.append(
            {
                "clip_id": row["clip_id"],
                "wav_path": row["wav_path"],
                "speaker_id": row["speaker_id"],
                "card_id": row["card_id"],
                "category": row["category"],
                "transcript_manual": row["transcript_manual"],
                "transcript_asr": raw_asr,
                "norm_manual": man_details["normalized"],
                "norm_asr": asr_details["normalized"],
                "pred_manual": man_details["prediction"],
                "pred_asr": asr_details["prediction"],
                "changed": man_details["prediction"] != asr_details["prediction"],
                "manual_details": man_details,
                "asr_details": asr_details,
                "wav_info": audit_res["wav_details"].get(row["clip_id"], {}),
            }
        )

    y_true = [r["category"] for r in test_results]
    y_manual = [r["pred_manual"] for r in test_results]
    y_asr = [r["pred_asr"] for r in test_results]

    macro_f1_manual = float(
        f1_score(y_true, y_manual, labels=CATEGORIES, average="macro", zero_division=0)
    )
    macro_f1_asr = float(
        f1_score(y_true, y_asr, labels=CATEGORIES, average="macro", zero_division=0)
    )
    per_class_manual = [
        float(v)
        for v in f1_score(y_true, y_manual, labels=CATEGORIES, average=None, zero_division=0)
    ]
    per_class_asr = [
        float(v)
        for v in f1_score(y_true, y_asr, labels=CATEGORIES, average=None, zero_division=0)
    ]

    cm_manual = confusion_matrix(y_true, y_manual, labels=CATEGORIES).tolist()
    cm_asr = confusion_matrix(y_true, y_asr, labels=CATEGORIES).tolist()

    class_changes = sum(1 for r in test_results if r["changed"])
    empty_asr = sum(1 for r in test_results if not r["transcript_asr"].strip())
    acc_manual = sum(1 for r in test_results if r["pred_manual"] == r["category"]) / len(test_results)
    acc_asr = sum(1 for r in test_results if r["pred_asr"] == r["category"]) / len(test_results)

    metrics = {
        "macro_f1_manual": round(macro_f1_manual, 4),
        "macro_f1_asr": round(macro_f1_asr, 4),
        "macro_f1_diff": round(macro_f1_asr - macro_f1_manual, 4),
        "accuracy_manual": round(acc_manual, 4),
        "accuracy_asr": round(acc_asr, 4),
        "per_class_f1_manual": {c: round(v, 4) for c, v in zip(CATEGORIES, per_class_manual)},
        "per_class_f1_asr": {c: round(v, 4) for c, v in zip(CATEGORIES, per_class_asr)},
        "class_changes": class_changes,
        "empty_asr": empty_asr,
        "confusion_manual": cm_manual,
        "confusion_asr": cm_asr,
    }

    selected_three = select_three_clips_for_analysis(test_results)
    analyze = dispatcher.vectorizer.build_analyzer()
    training_terms = {
        row["clip_id"]: set(analyze(normalize_text(row["transcript_manual"])))
        for row in dataset_rows if row["split"] == "train"
    }
    for clip in selected_three:
        clip["feature_evidence"] = explain_features(clip, dispatcher.vectorizer, training_terms)

    # Сохранение обязательных артефактов сдачи в корень проекта
    write_predictions_csv(base_dir / "predictions.csv", test_results)
    write_confusion_csv(base_dir / "confusion_manual.csv", cm_manual)
    write_confusion_csv(base_dir / "confusion_asr.csv", cm_asr)

    report_text = build_report_text(
        audit_res=audit_res,
        metrics=metrics,
        test_results=test_results,
        selected_three=selected_three,
        model_name=model_dir.name,
    )
    (base_dir / "report.txt").write_text(report_text, encoding="utf-8")

    return {"metrics": metrics, "test_results": test_results, "report_text": report_text}
