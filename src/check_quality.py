"""Автоматическая проверка качества оптимизированных вариантов (регрессионный тест).

Читает таблицу замеров results/results.csv и проверяет, что оптимизации
не испортили результат:
  * решения «транспорт / нет» совпадают с исходной версией V0 не менее чем на 99 %;
  * максимальное изменение вероятности не превышает 0,1;
  * результаты повторных прогонов одинаковы, нет некорректных значений (NaN);
  * точность снизилась относительно V0 не более чем на 1 процентный пункт.

Запуск:  python -m src.check_quality --results results/results.csv
Код возврата 1 означает, что проверка не пройдена (GitHub Actions покажет ошибку).
"""
import argparse
import csv
import sys

MIN_DECISION_AGREEMENT = 99.0   # %
MAX_PROB_DIFF = 0.1
MAX_ACCURACY_DROP = 1.0         # процентных пункта


def check(rows):
    problems = []
    ok_rows = [r for r in rows
               if not r.get("compile_error") and not r.get("error") and r.get("decision_agreement_pct")]
    if not ok_rows:
        return ["в таблице нет ни одного успешного варианта"]
    base_acc = float(ok_rows[0]["accuracy_pct"])

    for r in ok_rows:
        name = r["title"]
        if float(r["decision_agreement_pct"]) < MIN_DECISION_AGREEMENT:
            problems.append(f"{name}: совпадение решений {r['decision_agreement_pct']} % < {MIN_DECISION_AGREEMENT} %")
        if float(r["max_prob_diff"]) > MAX_PROB_DIFF:
            problems.append(f"{name}: изменение вероятности {r['max_prob_diff']} > {MAX_PROB_DIFF}")
        if r["repeat_consistent"] != "True":
            problems.append(f"{name}: результаты повторных прогонов различаются")
        if r["has_nan"] != "False":
            problems.append(f"{name}: обнаружены некорректные значения (NaN)")
        if base_acc - float(r["accuracy_pct"]) > MAX_ACCURACY_DROP:
            problems.append(f"{name}: точность упала с {base_acc} до {r['accuracy_pct']} %")
    return problems


def main():
    p = argparse.ArgumentParser(description="Проверка качества оптимизированных вариантов")
    p.add_argument("--results", default="results/results.csv")
    args = p.parse_args()

    with open(args.results, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    problems = check(rows)
    print(f"Проверено вариантов: {len(rows)}")
    if problems:
        print("ПРОВЕРКА НЕ ПРОЙДЕНА:")
        for line in problems:
            print("  -", line)
        sys.exit(1)
    print("Проверка пройдена: оптимизации не ухудшили качество результата.")


if __name__ == "__main__":
    main()
