# Арканова Ксения МТ-201
# Оценка качества, матрицы ошибок и генерация отчёта
# Скрипт сравнивает классификатор на ручных и автоматических (Vosk) расшифровках,
# считает macro-F1, строит confusion-матрицы и формирует текстовый отчёт.
import sys
from collections import Counter, defaultdict
import sklearn
from sklearn.metrics import confusion_matrix, f1_score
from audit import audit
from config import ENC, LR_PARAMS, ROOT, TFIDF_PARAMS, class_order, read_csv, write_csv
from model import train_and_predict


def evaluate():
    # Сначала проверяем корректность датасета через audit — если есть ошибки, выходим
    errors, warnings, ds = audit(verbose=False)
    if errors:
        print("Датасет не прошёл проверку, сначала исправьте:")
        print("\n".join("  " + e for e in errors[:20]))
        sys.exit(1)

    asr_path = ROOT / "asr_raw.csv"
    if not asr_path.exists():
        sys.exit("Нет asr_raw.csv. Сначала выполните: python main.py recognize --model ...")

    asr = {r["clip_id"]: r["transcript_asr_raw"] for r in read_csv(asr_path)}
    train = [r for r in ds if r["split"] == "train"]
    test = [r for r in ds if r["split"] == "test"]
    # Проверяем, что для всех тестовых клипов есть ASR-расшифровка
    missing = [r["clip_id"] for r in test if r["clip_id"] not in asr]
    if missing:
        sys.exit(f"В asr_raw.csv нет test-клипов: {missing}")

    order = class_order()
    y = [r["category"] for r in test]
    man, auto, p_man, p_asr = train_and_predict(train, test, asr)

    f_man = f1_score(y, p_man, labels=order, average="macro", zero_division=0)
    f_asr = f1_score(y, p_asr, labels=order, average="macro", zero_division=0)
    changed = sum(a != b for a, b in zip(p_man, p_asr))
    empty = sum(1 for t in auto if t == "")

    # Сохраняем подробную таблицу предсказаний для ручного разбора
    write_csv(
        ROOT / "predictions.csv",
        ["clip_id", "category", "transcript_manual", "transcript_asr", "pred_manual", "pred_asr"],
        [[r["clip_id"], r["category"], m, a, pm, pa] for r, m, a, pm, pa in zip(test, man, auto, p_man, p_asr)],
    )

    cms = {}
    for name, pred in (("manual", p_man), ("asr", p_asr)):
        cm = confusion_matrix(y, pred, labels=order)
        cms[name] = cm
        write_csv(
            ROOT / f"confusion_{name}.csv",
            ["true_category"] + order,
            [[c] + list(map(int, row)) for c, row in zip(order, cm)],
        )
    # Формируем текстовый отчёт и выводим ключевые цифры в консоль
    write_report(ds, train, test, order, y, man, auto, p_man, p_asr, cms, f_man, f_asr, changed, empty, sklearn.__version__)
    print(f"macro-F1 ручной:  {f_man:.4f}\nmacro-F1 ASR:     {f_asr:.4f}\nРазница (ASR-ручной): {f_asr - f_man:+.4f}")
    print(f"Смена категории: {changed}   Пустых ASR: {empty}")
    print("Записаны: predictions.csv, confusion_manual.csv, confusion_asr.csv, report.txt")


def vosk_version():
    try:
        from importlib.metadata import version
        return version("vosk")
    except Exception:
        return "?"


def cm_text(cm, order):
    head = f"{'истина \\ предсказано':22s}" + "".join(f"{c:>9s}" for c in order)
    lines = [head] + [f"{c:22s}" + "".join(f"{v:9d}" for v in row) for c, row in zip(order, cm)]
    return "\n".join(lines)


def top_errors(y, pred):
    c = Counter((t, p) for t, p in zip(y, pred) if t != p)
    return ", ".join(f"{t}->{p} ({n})" for (t, p), n in c.most_common(3)) or "ошибок нет"


def write_report(ds, train, test, order, y, man, auto, p_man, p_asr, cms, f_man, f_asr, changed, empty, skv):
    names = {r["category"]: r["category_name"] for r in read_csv(ROOT / "cards.csv")}
    cnt = Counter((r["category"], r["split"]) for r in ds)
    spk = defaultdict(Counter)
    for r in ds:
        spk[r["speaker_id"]][r["split"]] += 1
    train_spk = {r["speaker_id"] for r in train}
    test_spk = {r["speaker_id"] for r in test}
    unseen = sorted(test_spk - train_spk)

    L = []
    a = L.append
    a("ЛР № 4. Голосовая диспетчерская")
    a("Группа и участники: <ЗАПОЛНИТЕ>")
    a("Номер и название варианта: 04. Бронирование гостиниц\n")
    a("1. Данные")
    a(f"WAV: train {len(train)}, test {len(test)}.")
    a("Записей по классам (train / test):")
    for c in order:
        a(f"  {c} ({names[c]}): {cnt[(c,'train')]} / {cnt[(c,'test')]}")
    a("Дикторы (train / test): " + "; ".join(f"{s}: {spk[s]['train']} / {spk[s]['test']}" for s in sorted(spk)) + f". Всего дикторов: {len(spk)}.")
    a("Проверки (python main.py audit): структура и совпадение с plan.csv/cards.csv, коды дикторов, уникальность clip_id и wav_path, "
      "наличие и формат WAV (PCM 16 бит, моно, 16000 Гц), заполненность расшифровок, баланс 4+4 на класс, "
      "отсутствие общих карточек в train и test — ошибок не найдено.\n")
    a("2. Метод")
    a(f"Python {sys.version.split()[0]}; scikit-learn {skv}; Vosk {vosk_version()}; модель vosk-model-small-ru-0.22.")
    a("Нормализация (одинаковая для ручного и автоматического текста): нижний регистр, пунктуация -> пробел, лишние пробелы убраны; пустой текст Vosk остаётся пустым.")
    a(f"TF-IDF: {TFIDF_PARAMS}. Логистическая регрессия: {LR_PARAMS}.")
    a("TF-IDF и классификатор обучены только на ручных расшифровках train (16 записей); на test применён тот же TF-IDF без повторного обучения.\n")
    a("3. Результаты на одних и тех же 16 клипах")
    a(f"Macro-F1 для ручного текста: {f_man:.4f}")
    a(f"Macro-F1 для автоматического текста: {f_asr:.4f}")
    a(f"Разница (автоматический минус ручной): {f_asr - f_man:+.4f}")
    a(f"Число записей со сменой категории: {changed}")
    a(f"Число пустых автоматических расшифровок: {empty}")
    a("Матрица ошибок, ручной текст (строки — истинные классы, столбцы — предсказанные):")
    a(cm_text(cms["manual"], order))
    a("Матрица ошибок, автоматический текст:")
    a(cm_text(cms["asr"], order))
    a(f"Наиболее частые ошибки: ручной текст — {top_errors(y, p_man)}; автоматический — {top_errors(y, p_asr)}.")
    a("Пояснение: <ДОПИШИТЕ, почему путаются именно эти классы>\n")

    idx = list(range(len(test)))
    prio = lambda i: (0 if p_man[i] != p_asr[i] else 1 if (p_man[i] != y[i] or p_asr[i] != y[i]) else 2)
    chosen = sorted(idx, key=lambda i: (prio(i), i))[:3]
    a("4. Разбор трёх клипов")
    for i in chosen:
        r = test[i]
        diff_m = sorted(set(man[i].split()) - set(auto[i].split()))
        diff_a = sorted(set(auto[i].split()) - set(man[i].split()))
        a(f"- {r['clip_id']}: истинный класс {y[i]}")
        a(f"  ручной текст: {man[i]!r}")
        a(f"  автоматический текст: {auto[i]!r}")
        a(f"  предсказание по ручному: {p_man[i]}; по автоматическому: {p_asr[i]}")
        a(f"  слова только в ручном: {diff_m}; только в автоматическом: {diff_a}")
        a("  Какие слова могли повлиять на решение: <ДОПИШИТЕ>")

    a("\n5. Вывод")
    changed_ids = [test[i]["clip_id"] + f" ({p_man[i]}->{p_asr[i]})" for i in idx if p_man[i] != p_asr[i]]
    manual_err = [test[i]["clip_id"] + f" ({y[i]}->{p_man[i]})" for i in idx if p_man[i] != y[i]]
    a(f"Сменили категорию после распознавания: {', '.join(changed_ids) or 'нет'}.")
    a(f"Ошибки уже на ручном тексте: {', '.join(manual_err) or 'нет'}.")
    if unseen:
        a(f"Голоса из test, которых не было в train: {', '.join(unseen)}.")
    else:
        a("Все голоса из test встречались в train, поэтому по этому эксперименту нельзя судить о качестве на новых голосах.")
    a("Выводы: <ДОПИШИТЕ 3–5 предложений>")
    (ROOT / "report.txt").write_text("\n".join(L) + "\n", encoding=ENC)
