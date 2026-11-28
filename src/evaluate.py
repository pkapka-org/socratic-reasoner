# Measure whether the web-grounded Socratic layer helps: run the agent over a
# labeled set and compare DRAFT answer accuracy vs FINAL (post-Socratic) accuracy,
# plus how many answers changed. Scoring is whole-word / numeric match.

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def scored(answer: str, expected: str) -> bool:
    answer = (answer or "").lower()
    exp = str(expected).strip().lower()
    # numeric expected -> accept any number equal within tolerance
    if re.fullmatch(r"-?\d+(?:\.\d+)?", exp):
        for n in re.findall(r"-?\d+(?:\.\d+)?", answer.replace(",", "")):
            if abs(float(n) - float(exp)) < 1e-6:
                return True
        return False
    return re.search(r"\b" + re.escape(exp) + r"\b", answer) is not None


def load_dataset(path: Optional[str] = None) -> List[Dict[str, str]]:
    path = path or str(PROJECT_ROOT / "data" / "questions.json")
    return json.loads(Path(path).read_text(encoding="utf-8"))


def evaluate(agent, dataset: List[Dict[str, str]], limit: Optional[int] = None) -> Dict[str, Any]:
    rows = dataset[:limit] if limit else dataset
    records, draft_hits, final_hits, changed, fixed, broke = [], 0, 0, 0, 0, 0
    for i, row in enumerate(rows, 1):
        res = agent.run(row["question"])
        d_ok = scored(res["draft_answer"], row["answer"])
        f_ok = scored(res["final_answer"], row["answer"])
        draft_hits += d_ok
        final_hits += f_ok
        did_change = res["draft_answer"].strip() != res["final_answer"].strip()
        changed += did_change
        if not d_ok and f_ok:
            fixed += 1
        if d_ok and not f_ok:
            broke += 1
        records.append({"question": row["question"], "expected": row["answer"],
                        "draft": res["draft_answer"], "final": res["final_answer"],
                        "draft_ok": d_ok, "final_ok": f_ok,
                        "corrections": res.get("corrections", "")})
        print(f"[{i}/{len(rows)}] draft={'Y' if d_ok else 'n'} final={'Y' if f_ok else 'n'}"
              f"{' *fixed*' if (not d_ok and f_ok) else ''}", flush=True)
    n = len(rows) or 1
    return {
        "n": len(rows),
        "draft_accuracy": round(draft_hits / n, 4),
        "final_accuracy": round(final_hits / n, 4),
        "absolute_gain": round((final_hits - draft_hits) / n, 4),
        "answers_changed": changed,
        "fixed_by_socratic": fixed,
        "broken_by_socratic": broke,
        "records": records,
    }


if __name__ == "__main__":
    import argparse
    import sys
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    from agent import SocraticReasoner
    from llm import make_client

    p = argparse.ArgumentParser(description="Draft-vs-final evaluation of the Socratic agent")
    p.add_argument("--backend", default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args()

    agent = SocraticReasoner(make_client(args.backend, args.model))
    summary = evaluate(agent, load_dataset(), limit=args.limit)
    out = PROJECT_ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / "eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nSUMMARY:", json.dumps({k: v for k, v in summary.items() if k != "records"}, indent=2))
