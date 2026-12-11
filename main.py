#Богданова Владислава МТ-201
#Точка входа
"""ЛР4, вариант 04 «Бронирование гостиниц»: голосовая диспетчерская.

Команды:
  python main.py audit                         проверка dataset.csv, plan.csv, cards.csv и WAV
  python main.py recognize --model <папка>     Vosk для всех test-WAV -> asr_raw.csv
  python main.py evaluate                      обучение, два прогона, метрики, матрицы, отчёт
"""
import argparse #чтение команд с терминала
import sys

#импорт функций
from asr import recognize 
from audit import audit
from config import ROOT
from metrics import evaluate


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter) #обработка командной строки
    sub = ap.add_subparsers(dest="cmd", required=True) #включает поддержку подкоманд
    sub.add_parser("audit")
    r = sub.add_parser("recognize")
    r.add_argument("--model", default=str(ROOT / "models" / "vosk-model-small-ru-0.22"))
    sub.add_parser("evaluate")
    args = ap.parse_args()

    if args.cmd == "audit":
        sys.exit(1 if audit()[0] else 0)
    elif args.cmd == "recognize":
        recognize(args.model)
    else:
        evaluate()


if __name__ == "__main__":
    main()
