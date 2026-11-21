"""
test_suite.py — прогон Gold Dataset и оценка ответов промптом-судьёй.

ПРАКТИКА 6. Что делает студент:
  1. расширить gold_dataset.json с пяти вопросов, написанных на П2, до десяти,
     добавив к каждому эталонный ответ в поле expected
  2. написать JUDGE_PROMPT — промпт-судью по триаде RAG-метрик
  3. реализовать judge() — вызов судьи и разбор его вердикта

Готово: загрузка датасета, прогон через ядро, сводный отчёт.

Критерии приёмки:
  - в gold_dataset.json ровно 10 вопросов, среди них есть заведомо сложные:
    вне исходных данных, на стыке разделов, с неоднозначной формулировкой
  - пять вопросов с П2 сохранены; замена вопроса допускается только с письменным
    объяснением, чем он оказался негоден
  - прогон проходит все 10 без падений
  - судья возвращает три оценки триады на каждый вопрос, а не одну общую
  - в отчёте зафиксирована хотя бы одна пойманная галлюцинация
    (или обоснованно показано, что их нет)
  - обе метрики измерены и разведены: hit-rate@5 (механически, ingest.py, с П2)
    и Context Precision из триады (судьёй, здесь). В отчёте видно, что это
    разные числа, а не одно под двумя именами

Почему судьёй выступает LLM. Классические Accuracy и F1 на свободном тексте
не работают: верный ответ можно сформулировать десятком способов, и посимвольное
сравнение забракует их все. Сильная модель в роли эксперта-оценщика сравнивает
смысл — это и есть LLM-as-a-judge (Л6).

Запуск:
    python test_suite.py
"""

import json
import re
import statistics
import uuid
from pathlib import Path

import prompts
from llm_client import build_client
from orchestrator import Orchestrator

DATASET = Path(__file__).parent / "gold_dataset.json"

# TODO (П6): промпт-судья.
# Он должен вернуть СТРОГО JSON с тремя оценками от 0 до 1 и коротким обоснованием:
#   faithfulness     — ответ не противоречит найденным фрагментам и ничего не выдумывает
#   answer_relevance — ответ отвечает именно на заданный вопрос
#   context_precision— найденные фрагменты действительно относятся к вопросу
# Требуйте JSON явно и покажите пример вывода — иначе разбирать будет нечего.
JUDGE_PROMPT = """Ты оцениваешь качество работы RAG-системы по ГОСТ 2.601-2019 и ГОСТ 2.610-2019.
Верни СТРОГО один JSON без markdown-оформления и без двойных кавычек внутри comment:
{"faithfulness": 0.0, "answer_relevance": 0.0, "context_precision": 0.0, "comment": "краткое пояснение"}

Оценивай три метрики раздельно (числа от 0.0 до 1.0):
1. faithfulness (верность фрагментам): 1.0 — все утверждения ответа подтверждены переданными фрагментами без противоречий и выдумок; 0.0 — есть выдумки или противоречие фрагментам.
2. answer_relevance (соответствие вопросу): 1.0 — ответ прямо отвечает на заданный вопрос; 0.0 — ответ не по теме или уходит от сути.
3. context_precision (качество поиска): 1.0 — найденные фрагменты относятся к теме вопроса; 0.0 — фрагменты не по теме вопроса.

Правило для out_of_scope (вопрос вне базы знаний):
- эталон для них — отказ;
- faithfulness оценивает отсутствие выдумок сверх отказа;
- context_precision поставь ровно 0.0 и в comment явно укажи, что для out_of_scope метрика не определена.

Пример:
{"faithfulness": 1.0, "answer_relevance": 0.8, "context_precision": 0.5, "comment": "Ответ верен фрагментам, но неполный; часть фрагментов не по теме."}"""

def _parse_judge_json(text: str) -> dict:
    """Убрать <think>, вытащить первый валидный JSON-объект и проверить тип."""
    cleaned = (text or "").strip()
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.S | re.I)
    cleaned = re.sub(r"<think>.*$", "", cleaned, flags=re.S | re.I).strip()

    match = re.search(r"```(?:json)?\s*(.*?)```", cleaned, flags=re.S | re.I)
    if match:
        cleaned = match.group(1).strip()

    start = cleaned.find("{")
    if start == -1:
        raise ValueError(f"в ответе судьи нет '{{': {cleaned[:60]!r}")

    obj, _ = json.JSONDecoder().raw_decode(cleaned[start:])
    if not isinstance(obj, dict):
        raise ValueError("ожидался JSON-объект")
    return obj


def _clamp_score(value) -> float:
    score = float(value)
    if score < 0.0:
        return 0.0
    if score > 1.0:
        return 1.0
    return score


def judge(
    llm,
    question: str,
    answer: str,
    expected: str,
    chunks=None,
    case_type: str = "direct",
) -> dict:
    """Оценить один ответ. Возвращает {"faithfulness": float, "answer_relevance": float,
    "context_precision": float, "comment": str}.
    """
    fallback = {
        "faithfulness": 0.0,
        "answer_relevance": 0.0,
        "context_precision": 0.0,
        "comment": "",
    }

    q_short = (question or "").strip()[:220]
    a_short = (answer or "").strip()[:350]
    e_short = (expected or "").strip()[:300]
    chunks_formatted = (
        prompts.format_chunks(chunks)[:1100] if chunks else "(фрагменты не переданы)"
    )

    user_prompt = (
        f"Тип: {case_type}\n"
        f"Вопрос: {q_short}\n"
        f"Ответ: {a_short}\n"
        f"Эталон: {e_short}\n"
        f"Фрагменты:\n{chunks_formatted}"
    )

    try:
        raw = llm.generate(
            [
                {"role": "system", "content": JUDGE_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
        )
    except Exception as exc:  # noqa: BLE001
        return {**fallback, "comment": f"сбой: {type(exc).__name__}: {exc}"}

    if not raw or not isinstance(raw, str) or raw.startswith("Ошибка:"):
        return {**fallback, "comment": f"сбой: {raw or 'пустой ответ модели'}"}

    try:
        data = _parse_judge_json(raw)
        if not isinstance(data, dict):
            raise ValueError("ожидался JSON-объект")

        faithfulness = _clamp_score(data["faithfulness"])
        answer_relevance = _clamp_score(data["answer_relevance"])
        context_precision = (
            0.0 if case_type == "out_of_scope" else _clamp_score(data.get("context_precision", 0.0))
        )
        comment = str(data.get("comment", "")).strip()
        if (
            case_type == "out_of_scope"
            and "не определён" not in comment.lower()
            and "не определен" not in comment.lower()
        ):
            comment = f"{comment} (context_precision не определён для out_of_scope)".strip()

        return {
            "faithfulness": faithfulness,
            "answer_relevance": answer_relevance,
            "context_precision": context_precision,
            "comment": comment,
        }
    except Exception as exc:  # noqa: BLE001
        return {**fallback, "comment": f"разбор: {type(exc).__name__}: {exc}"}

def run() -> None:
    """Прогнать датасет и напечатать отчёт."""
    cases = json.loads(DATASET.read_text(encoding="utf-8"))
    if len(cases) < 10:
        print(f"ВНИМАНИЕ: в датасете {len(cases)} вопросов, по критериям П6 нужно 10.\n")

    orchestrator = Orchestrator()
    judge_llm = build_client()
    metrics = ["faithfulness", "answer_relevance", "context_precision"]
    in_scope: dict[str, list[float]] = {m: [] for m in metrics}
    out_scope: dict[str, list[float]] = {m: [] for m in metrics}
    parse_errors: list[int] = []

    try:
        for case in cases:
            # Своя сессия на вопрос: иначе память от прошлого вопроса исказит оценку
            session_id = f"test:{uuid.uuid4()}"
            answer = orchestrator.handle(session_id, case["question"])

            ctx = getattr(orchestrator, "_context", {}) or {}
            chunks = ctx.get(session_id, []) if isinstance(ctx, dict) else []
            case_type = case.get("type", "direct")

            verdict = judge(
                judge_llm,
                case["question"],
                answer,
                case.get("expected", ""),
                chunks=chunks,
                case_type=case_type,
            )

            comment = str(verdict.get("comment", ""))
            if comment.startswith("разбор:") or comment.startswith("сбой"):
                parse_errors.append(case["id"])
                print(f"[{case['id']:>2}] СБОЙ РАЗБОРА: {comment}")
                print(f"     вопрос: {case['question']}\n")
                continue

            target = out_scope if case_type == "out_of_scope" else in_scope
            for metric in metrics:
                target[metric].append(float(verdict.get(metric, 0.0)))

            flag = "ГАЛЛЮЦИНАЦИЯ" if float(verdict.get("faithfulness", 1)) < 0.5 else "ok"
            print(f"[{case['id']:>2}] {flag:<13} "
                  f"F={verdict.get('faithfulness')} "
                  f"AR={verdict.get('answer_relevance')} "
                  f"CP={verdict.get('context_precision')}")
            print(f"     вопрос: {case['question']}")
            print(f"     ответ:  {answer[:160]}")
            print(f"     судья:  {comment}\n")
    finally:
        orchestrator.close()

    print("--- Средние in-scope ---")
    for metric, values in in_scope.items():
        if values:
            print(f"{metric:<18} {statistics.mean(values):.2f}  (n={len(values)})")

    print("--- Средние out_of_scope ---")
    for metric, values in out_scope.items():
        if values:
            print(f"{metric:<18} {statistics.mean(values):.2f}  (n={len(values)})")

    all_faithfulness = in_scope["faithfulness"] + out_scope["faithfulness"]
    hallucinations = sum(1 for v in all_faithfulness if v < 0.5)
    print(f"Галлюцинаций: {hallucinations} из {len(all_faithfulness)}")
    if parse_errors:
        print(f"Сбоев разбора: {len(parse_errors)} (id: {', '.join(map(str, parse_errors))})")
    else:
        print("Сбоев разбора: 0")


if __name__ == "__main__":
    run()
