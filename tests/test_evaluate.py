"""Evaluation scoring + aggregation tests (no model, no network). Run: pytest -q"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from evaluate import evaluate, scored  # noqa: E402


def test_scored_wholeword_and_numeric():
    assert scored("The answer is George Orwell.", "Orwell") is True
    assert scored("Winston is a character", "ohm") is False      # no false 'w' hits
    assert scored("published in 1949", "1949") is True
    assert scored("about 1,949 pages", "1949") is True           # comma-insensitive numeric
    assert scored("it was 1948", "1949") is False


class _StubAgent:
    """Returns scripted (draft, final) per question to exercise the aggregator."""
    def __init__(self, table):
        self.table = table

    def run(self, question):
        draft, final = self.table[question]
        return {"question": question, "draft_answer": draft, "final_answer": final,
                "corrections": "x" if draft != final else ""}


def test_evaluate_counts_fixed_and_broken():
    data = [
        {"question": "q1", "answer": "1949"},  # draft wrong -> final right (fixed)
        {"question": "q2", "answer": "Paris"},  # both right
        {"question": "q3", "answer": "Jupiter"},  # draft right -> final wrong (broke)
    ]
    agent = _StubAgent({
        "q1": ("1948", "1949"),
        "q2": ("Paris", "Paris"),
        "q3": ("Jupiter", "Saturn"),
    })
    s = evaluate(agent, data)
    assert s["draft_accuracy"] == round(2 / 3, 4)
    assert s["final_accuracy"] == round(2 / 3, 4)
    assert s["fixed_by_socratic"] == 1
    assert s["broken_by_socratic"] == 1
    assert s["answers_changed"] == 2
