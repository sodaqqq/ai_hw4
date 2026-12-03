"""Prompt builders for all prompting strategies (strictly leak-free, train_fold only)."""

from __future__ import annotations

import random
from typing import Any

import pandas as pd

from src.split import classify_answer_type

STRATEGIES = (
    "zero_shot",
    "cot",
    "few_shot",
    "tool_use",
    "tool_use_fewshot",
)

FORMAT_RULES_UK = (
    "Правила формату фінальної відповіді:\n"
    "- Тільки число без одиниць вимірювання, слів і пробілів усередині числа (наприклад: 1220, а не 1 220).\n"
    "- Десятковий дріб пиши через крапку без зайвих нулів наприкінці (наприклад: 17.7, а не 17,7 чи 17.70).\n"
    "- Звичайний дріб пиши у нескоротному вигляді a/b (наприклад: 9/10).\n"
)


class FewShotBank:
    """Deterministic, skill-matched few-shot example selector backed strictly by train_fold."""

    def __init__(self, train_df: pd.DataFrame, seed: int = 42) -> None:
        self.by_skill: dict[str, list[dict[str, str]]] = {}
        rng = random.Random(seed)

        for skill, grp in train_df.groupby("skill"):
            # Group by answer_type first so mixed skills (e.g. D-MUL10, F-MIXED) expose all formats
            by_type: dict[str, list[dict[str, str]]] = {}
            for _, row in grp.iterrows():
                atype = classify_answer_type(row["answer"])
                by_type.setdefault(atype, []).append(
                    {
                        "id": str(row["id"]),
                        "skill": str(row["skill"]),
                        "skill_title": str(row["skill_title"]),
                        "statement": str(row["statement"]),
                        "answer": str(row["answer"]),
                        "ans_type": atype,
                    }
                )
            for lst in by_type.values():
                rng.shuffle(lst)

            # Interleave answer types round-robin for maximum format diversity in top-k
            interleaved: list[dict[str, str]] = []
            type_keys = sorted(by_type.keys())
            max_len = max(len(v) for v in by_type.values())
            for i in range(max_len):
                for tk in type_keys:
                    if i < len(by_type[tk]):
                        interleaved.append(by_type[tk][i])
            self.by_skill[str(skill)] = interleaved

    def get_examples(self, skill: str, k: int = 4, exclude_id: str | None = None) -> list[dict[str, str]]:
        pool = self.by_skill.get(str(skill), [])
        out = [ex for ex in pool if ex["id"] != exclude_id]
        return out[:k]


def build_prompt(
    strategy: str,
    row: dict[str, Any] | pd.Series,
    few_shot_bank: FewShotBank | None = None,
    k_shot: int = 4,
) -> list[dict[str, str]]:
    """Build a chat message list compatible with both Gemma-3-4B-IT and MamayLM-4B.

    System instructions are merged into the user turn so chat formatting is 100% identical
    across tokenizer configs without relying on custom system-role Jinja branches.
    """
    skill = str(row["skill"])
    skill_title = str(row["skill_title"])
    statement = str(row["statement"])
    row_id = str(row.get("id", ""))

    if strategy == "zero_shot":
        content = (
            "Ти — уважний вчитель математики 5 класу. Розв'яжи задачу і запиши ЛИШЕ фінальну числову відповідь.\n"
            f"{FORMAT_RULES_UK}"
            "Формат виводу: один рядок вигляду `Відповідь: <число>` без пояснень.\n\n"
            f"Тема: {skill_title}\n"
            f"Задача: {statement}"
        )

    elif strategy == "cot":
        content = (
            "Ти — уважний вчитель математики 5 класу. Розв'яжи задачу покроково українською мовою, "
            "уважно перевір усі обчислення, одиниці вимірювання та формат відповіді.\n"
            f"{FORMAT_RULES_UK}"
            "Наприкінці обов'язково виведи окремий рядок `Відповідь: <число>`.\n\n"
            f"Тема: {skill_title}\n"
            f"Задача: {statement}"
        )

    elif strategy == "few_shot":
        if few_shot_bank is None:
            raise ValueError("few_shot strategy requires a FewShotBank built from train_fold.")
        examples = few_shot_bank.get_examples(skill, k=k_shot, exclude_id=row_id)
        ex_blocks = []
        for idx, ex in enumerate(examples, 1):
            ex_blocks.append(f"Приклад {idx}:\nЗадача: {ex['statement']}\nВідповідь: {ex['answer']}")
        ex_text = "\n\n".join(ex_blocks)

        content = (
            "Ти — уважний вчитель математики 5 класу. Подивися на приклади задач цієї ж теми "
            "та формат їхніх відповідей. Потім розв'яжи нову задачу покроково, уважно перевір обчислення "
            "й дотримайся такого самого формату відповіді.\n"
            f"{FORMAT_RULES_UK}"
            "Наприкінці обов'язково виведи окремий рядок `Відповідь: <число>`.\n\n"
            f"Тема: {skill_title}\n\n"
            f"{ex_text}\n\n"
            f"Нова задача:\nЗадача: {statement}"
        )

    elif strategy == "tool_use":
        content = (
            "Ти — уважний вчитель математики 5 класу, який використовує Python для точних обчислень.\n"
            "Спочатку напиши короткий план розв'язання (1–2 речення українською), а потім напиши "
            "один блок коду ```python ... ```, який обчислює і друкує за допомогою `print(...)` "
            "ЛИШЕ фінальну числову відповідь.\n\n"
            "Доступні вбудовані інструменти у Python (вже імпортовані):\n"
            "- `Decimal('...')` — використовуй для точних обчислень із десятковими дробами (у коді пиши крапку замість коми!).\n"
            "- `Fraction(a, b)` — використовуй, коли відповідь має бути звичайним нескоротним дробом a/b.\n"
            "- `gcd(a, b)`, `lcm(a, b)`, `isqrt(n)` — НСД, НСК, цілий квадратний корінь.\n"
            "- `round_half_up(n, place)` — шкільне округлення до розряду `place` (`10` для десятків, `100` для сотень, "
            "`1000` для тисяч, `1` для цілих; наприклад: `round_half_up(592, 100)` -> `600`, "
            "`round_half_up(6745, 10)` -> `6750`). НЕ використовуй звичайний `round()`!\n"
            "- Для степенів використовуй `**` (наприклад, 8³ це `8**3`).\n"
            f"{FORMAT_RULES_UK}\n"
            "Приклад оформлення:\n"
            "План: Знайдемо добуток швидкості та часу.\n"
            "```python\n"
            "v = 27\n"
            "t = 2\n"
            "print(v * t)\n"
            "```\n\n"
            f"Тема: {skill_title}\n"
            f"Задача: {statement}"
        )

    elif strategy == "tool_use_fewshot":
        if few_shot_bank is None:
            raise ValueError("tool_use_fewshot strategy requires a FewShotBank built from train_fold.")
        examples = few_shot_bank.get_examples(skill, k=k_shot, exclude_id=row_id)
        ex_blocks = [f"- Задача: {ex['statement']} -> Відповідь: {ex['answer']}" for ex in examples]
        ex_text = "\n".join(ex_blocks)

        content = (
            "Ти — уважний вчитель математики 5 класу, який використовує Python для точних обчислень.\n"
            "Зверни особливу увагу на формат відповідей у прикладах цієї теми (коли відповідь є цілим числом, "
            "десятковим дробом через `Decimal`, а коли звичайним дробом через `Fraction`).\n"
            "Спочатку напиши короткий план (1–2 речення українською), а потім один блок ```python ... ```, "
            "який друкує через `print(...)` ЛИШЕ фінальну відповідь у точному канонічному форматі.\n\n"
            "Доступні вбудовані інструменти у Python (вже імпортовані): "
            "`Decimal`, `Fraction`, `gcd`, `lcm`, `isqrt`, `round_half_up(n, place)` "
            "(де `place` — розряд: `10`, `100`, `1000` або `1`; наприклад, `round_half_up(592, 100)` -> `600`).\n"
            f"{FORMAT_RULES_UK}\n"
            f"Тема: {skill_title}\n"
            f"Приклади цієї теми (зверни увагу на формат відповіді):\n{ex_text}\n\n"
            f"Нова задача:\n{statement}"
        )

    else:
        raise ValueError(f"Unknown strategy: {strategy!r}. Expected one of {STRATEGIES}")

    return [{"role": "user", "content": content}]
