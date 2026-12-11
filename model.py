# Мендогралова Софья, МТ-201
# Нормализация текста, TF-IDF и логистическая регрессия
#
# Тут вся "модельная" часть проекта: сначала чистим текст,
# потом переводим его в числа через TF-IDF и обучаем логистическую регрессию.
# Обучаем на ручных транскриптах, а проверяем и на ручных, и на ASR,
# чтобы понять, насколько сильно падает качество из-за ошибок распознавания.

import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from config import LR_PARAMS, TFIDF_PARAMS  # параметры вынесла в config.py, чтобы не искать по коду


def normalize(text):
    """Нижний регистр, пунктуация -> пробел, лишние пробелы убраны."""
    text = (text or "").lower()  # "or ''" на случай, если транскрипт пустой (None)
    text = re.sub(r"[^\w]|_", " ", text)  # \w включает "_", поэтому его убираем отдельно
    return re.sub(r"\s+", " ", text).strip()  # схлопываем подряд идущие пробелы


def train_and_predict(train, test, asr):
    # векторайзер обучаем только на train, чтобы не было утечки данных из test
    vec = TfidfVectorizer(**TFIDF_PARAMS)
    X_train = vec.fit_transform([normalize(r["transcript_manual"]) for r in train])
    clf = LogisticRegression(**LR_PARAMS).fit(X_train, [r["category"] for r in train])

    # тестовые тексты в двух вариантах: ручной транскрипт и распознанный (ASR)
    man = [normalize(r["transcript_manual"]) for r in test]
    auto = [normalize(asr[r["clip_id"]]) for r in test]

    # здесь только transform (не fit!), векторайзер уже обучен на train
    p_man = list(clf.predict(vec.transform(man)))
    p_asr = list(clf.predict(vec.transform(auto)))

    # возвращаем и тексты, и предсказания, чтобы потом посчитать метрики и разобрать ошибки
    return man, auto, p_man, p_asr
