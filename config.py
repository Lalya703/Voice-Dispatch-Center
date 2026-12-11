# Корсеева Доминика МТ_201
# Настройки и работа с CSV

import csv
from pathlib import Path

# Папка, где лежит сам скрипт. От неё будем искать все файлы,
# чтобы не зависеть от того, откуда запустили.
ROOT = Path(__file__).resolve().parent

# Кодировка с BOM — так Excel и всякие редакторы не ломают русский текст.
ENC = "utf-8-sig"

# 16 кГц — обычная частота для речи.
SR = 16000

# Все настройки фиксируем ЗАРАНЕЕ, до теста.
# Если крутить их, глядя на тест, — это уже подгонка, результат нечестный.
TFIDF_PARAMS = dict(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
LR_PARAMS = dict(C=10.0, max_iter=1000, random_state=0)


def read_csv(path):
    # Читаем CSV в список словарей: каждая строка — отдельный dict.
    # newline="" — чтоб csv не спотыкался на переводах строк.
    with open(path, encoding=ENC, newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, header, rows):
    # Пишем CSV: сначала шапка, потом строки.
    # newline="" опять же — иначе на винде вылезут пустые строки.
    with open(path, "w", encoding=ENC, newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def class_order():
    # Собираем категории в том порядке, в каком они первый раз попались в cards.csv.
    # Так порядок классов всегда одинаковый (а не как повезёт у set).
    order = []
    for r in read_csv(ROOT / "cards.csv"):
        if r["category"] not in order:
            order.append(r["category"])
    return order