#Фролов Павел МТ-202
# Локальное распознавание речи Vosk

import json
import sys
import wave
from pathlib import Path
from config import ROOT, read_csv, write_csv



def recognize_wav(model, wav_path):  # функция распознавания одного WAV-файла
    from vosk import KaldiRecognizer # импорт Vosk

    with wave.open(str(wav_path), "rb") as w:  # открываем WAV в бинарном режиме
        rec = KaldiRecognizer(model, w.getframerate())  # создаём распознаватель
        parts = []                  # сюда будем складывать куски распознанного текста
        while True:                 # читаем файл
            data = w.readframes(4000) # читаем 4000 кадров
            if not data:
                break
            if rec.AcceptWaveform(data):  # отдаём распознавателю
                parts.append(json.loads(rec.Result()).get("text", ""))
                                    # берём JSON-результат, если его нет — пустуя строка
        parts.append(json.loads(rec.FinalResult()).get("text", ""))
                                    # добираем последний незакрытый фрагмент
    return " ".join(p for p in parts if p)  # склеиваем непустые куски через пробел


def recognize(model_dir):           # основная функция: распознать все тестовые файлы
    from vosk import Model, SetLogLevel  # импорт модели и настройки логов Vosk

    SetLogLevel(-1)                 # отключаем/приглушаем служебные логи Vosk
    model_dir = Path(model_dir)     # приводим путь к модели к Path
    if not (model_dir / "am").is_dir() or not (model_dir / "conf").is_dir():
                                    # проверяем, что в папке модели есть am/ и conf/
        sys.exit(f"В {model_dir} нет папок am и conf. Проверьте путь к модели.")
                                    # если нет — завершаем программу ошибкой
    model = Model(str(model_dir))   # загружаем модель Vosk из указанной папки
    rows = []                       # сюда будем собирать строки для итогового CSV
    for r in read_csv(ROOT / "dataset.csv"):  # читаем dataset.csv построчно
        if r["split"] != "test":    # если строка не из тестовой выборки пропускаем её
            continue
        text = recognize_wav(model, ROOT / r["wav_path"])
                                    # распознаём WAV по пути из строки dataset.csv
        print(f"{r['clip_id']}: {text!r}")  # печатаем id клипа и текст в repr-виде
        rows.append([r["clip_id"], text])   # добавляем пару [clip_id, текст] в rows
    write_csv(ROOT / "asr_raw.csv", ["clip_id", "transcript_asr_raw"], rows)
                                    # записываем результат в asr_raw.csv
                                    # с заголовками clip_id и transcript_asr_raw
    print(f"\nСохранено {len(rows)} строк в asr_raw.csv")
                                    # сообщаем сколько строк сохранено
