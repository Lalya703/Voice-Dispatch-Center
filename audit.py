#Корпачёва Ульяна МТ-201
#Проверка датасета и WAV-файлов
#Задача: перед тестом убедиться, что собранный датасет с записями голоса вообще корректный.
#Сверяем датасет с планом и списком карточек, проверяем сами файлики.

import wave
from collections import Counter, defaultdict
from config import ROOT, SR, class_order, read_csv

def audit(verbose=True):
    #ошибки - надо исправлять, предупреждения - простл на заметку
    errors, warnings = [], []
    err = lambda m: errors.append(m)
    plan = read_csv(ROOT / "plan.csv")
    #карточки в словарь по id, чтобы быстро искать
    cards = {r["card_id"]: r for r in read_csv(ROOT / "cards.csv")}
    ds_path = ROOT / "dataset.csv"
    #если самого датасета нет, то дальше проверять нечего
    if not ds_path.exists():
        err("dataset.csv: файл не найден")
        return finish(errors, warnings, None, verbose)
    ds = read_csv(ds_path)
    #записей должно быть ровно как в плане
    if len(ds) != len(plan):
        err(f"dataset.csv: {len(ds)} строк, в plan.csv {len(plan)}")
    plan_by_clip = {r["clip_id"]: r for r in plan}
    seen_clip, seen_wav = set(), set()
    #start=2 т.к. в csv 1 строка - заголовок, нумерация с 1
    for i, r in enumerate(ds, start=2):
        where = f"dataset.csv, строка {i} ({r.get('clip_id')})"
        #проверка на дубли
        if r["clip_id"] in seen_clip:
            err(f"{where}: повторяется clip_id")
        seen_clip.add(r["clip_id"])
        if r["wav_path"] in seen_wav:
            err(f"{where}: повторяется wav_path {r['wav_path']}")
        seen_wav.add(r["wav_path"])
        #сверка строки датасета с планом
        p = plan_by_clip.get(r["clip_id"])
        if p is None:
            err(f"{where}: нет такого clip_id в plan.csv")
        else:
            for k in ("wav_path", "card_id", "category", "split"):
                if r[k] != p[k]:
                    err(f"{where}: поле {k}='{r[k]}' не совпадает с plan.csv ('{p[k]}')")
        #сверка с карточкой по категории и разбиению
        c = cards.get(r["card_id"])
        if c is None:
            err(f"{where}: card_id {r['card_id']} нет в cards.csv")
        else:
            if r["category"] != c["category"]:
                err(f"{where}: категория не совпадает с cards.csv")
            if r["split"] != c["split"]:
                err(f"{where}: split не совпадает с cards.csv")
        #поля диктор и ручная расшифровка
        if not r["speaker_id"].strip():
            err(f"{where}: не заполнен speaker_id")
        if not r["transcript_manual"].strip():
            err(f"{where}: пустая transcript_manual")
        #дальше проверяем сам wav-файл
        wp = ROOT / r["wav_path"]
        if not wp.exists():
            err(f"{where}: нет файла {r['wav_path']}")
        else:
            try:
                with wave.open(str(wp), "rb") as w:
                    #формат моно, 16 бит, частота SR из конфига
                    if w.getnchannels() != 1:
                        err(f"{r['wav_path']}: каналов {w.getnchannels()}, нужен 1")
                    if w.getsampwidth() != 2:
                        err(f"{r['wav_path']}: ширина сэмпла {w.getsampwidth()}, нужно 2 байта")
                    if w.getframerate() != SR:
                        err(f"{r['wav_path']}: частота {w.getframerate()}, нужно {SR}")
                    if w.getnframes() == 0:
                        err(f"{r['wav_path']}: нет кадров")
                    else:
                        # длительность=кадры/частота; слишком короткие|длинные записи = предупреждение
                        d = w.getnframes() / w.getframerate()
                        if not 3 <= d <= 30:
                            warnings.append(f"{r['wav_path']}: длительность {d:.1f} с (ориентир 5–20 с)")
            except (wave.Error, EOFError) as e:
                #файл битый или вообщ не wav
                err(f"{r['wav_path']}: не читается как WAV PCM ({e})")
    #обратная проверка: все клипы из плана должны быть в датасете
    for cid in plan_by_clip:
        if cid not in seen_clip:
            err(f"dataset.csv: нет строки для {cid} из plan.csv")

    #в каждом классе по 4 записи в train, и в test
    cnt = Counter((r["category"], r["split"]) for r in ds)
    for cat in class_order():
        for sp in ("train", "test"):
            if cnt[(cat, sp)] != 4:
                err(f"баланс: класс {cat}, {sp}: {cnt[(cat, sp)]} записей вместо 4")
    #одна карточка не может быть сразу в train и в test
    sp_by_card = defaultdict(set)
    for r in ds:
        sp_by_card[r["card_id"]].add(r["split"])
    for cid, s in sp_by_card.items():
        if len(s) > 1:
            err(f"карточка {cid} есть и в train, и в test")
    return finish(errors, warnings, ds, verbose)

def finish(errors, warnings, ds, verbose):
    if verbose:
        for w in warnings:
            print("ПРЕДУПРЕЖДЕНИЕ:", w)
        for e in errors:
            print("ОШИБКА:", e)
        if ds is not None:
            #сколько записей в каждом классе
            print("\nЗаписей по классам (train/test):")
            c = Counter((r["category"], r["split"]) for r in ds)
            for cat in class_order():
                print(f"  {cat:8s} {c[(cat,'train')]}/{c[(cat,'test')]}")
            #и сколько записей у каждого диктора
            spk = defaultdict(Counter)
            for r in ds:
                spk[r["speaker_id"] or "(пусто)"][r["split"]] += 1
            print("Дикторы (train/test):")
            for s in sorted(spk):
                print(f"  {s}: {spk[s]['train']}/{spk[s]['test']}")
        print("\nПроверка пройдена." if not errors else f"\nНайдено ошибок: {len(errors)}")
    return errors, warnings, ds