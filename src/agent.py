# Socratic Reasoner: a scratchpad reasoning agent whose auto-Socratic layer uses
# the web as a documented source-lookup to correct BOTH facts and reasoning, so an
# existing model answers in a more up-to-date and better-generalized way.
#
# Flow:  draft -> derive lookup queries -> fetch cited sources -> Socratic
#        questions (factual + reasoning) answered from sources -> revised answer
#        with an explicit list of corrections. Everything is logged to a scratchpad.

from __future__ import annotations

import argparse
import json
import re
from typing import Any, Dict, List, Optional

from llm import LLMClient, make_client
from websearch import CombinedProvider, Source, SourceProvider

DRAFT = (
    "Question: {q}\n\n"
    "Think step by step, then give your answer. End with a line:\nFINAL: <answer>")

QUERIES = (
    "You will fact-check and pressure-test this draft answer.\n\n"
    "Question: {q}\nDraft:\n{draft}\n\n"
    "List 2-4 short web-search queries that would surface sources to verify the key "
    "facts and assumptions. Reply with ONLY a JSON array of strings.")

SOCRATIC = (
    "You are a Socratic critic. Here is a draft answer and numbered sources.\n\n"
    "Question: {q}\nDraft:\n{draft}\n\nSources:\n{sources}\n\n"
    "Ask 2-4 probing questions that (a) check specific factual claims against the "
    "sources and (b) attack hidden assumptions or logical leaps in the reasoning. "
    "Reply with ONLY a JSON array of question strings.")

ANSWER = (
    "Answer this check using ONLY the numbered sources; cite them as [n]. If the "
    "sources do not settle it, say so.\n\nQuestion: {q}\nSources:\n{sources}\n\n"
    "Check: {check}\nAnswer:")

REVISE = (
    "Revise the draft answer using the Socratic checks and sources below. Correct any "
    "factual errors and tighten the reasoning; keep claims the sources support.\n\n"
    "Question: {q}\nDraft:\n{draft}\n\nSocratic checks:\n{checks}\n\nSources:\n{sources}\n\n"
    "Reply as:\nFINAL: <revised answer>\nCORRECTIONS: <one line on what changed vs the "
    "draft, or 'none'>")


def _json_list(text: str) -> List[str]:
    """Extract a JSON array of strings from model output; tolerant of surrounding prose."""
    start, end = text.find("["), text.rfind("]")
    if 0 <= start < end:
        try:
            arr = json.loads(text[start:end + 1])
            return [str(x).strip() for x in arr if str(x).strip()]
        except (ValueError, TypeError):
            pass
    # fallback: bullet/numbered lines
    lines = [re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", ln).strip()
             for ln in text.splitlines() if ln.strip()]
    return [ln for ln in lines if len(ln) > 3][:4]


def _final_line(text: str) -> str:
    m = re.search(r"FINAL:\s*(.+)", text, re.IGNORECASE | re.DOTALL)
    return (m.group(1).strip() if m else text.strip()).split("CORRECTIONS:")[0].strip()


def _corrections_line(text: str) -> str:
    m = re.search(r"CORRECTIONS:\s*(.+)", text, re.IGNORECASE | re.DOTALL)
    return m.group(1).strip() if m else ""


def _render_sources(sources: List[Source]) -> str:
    return "\n".join(f"[{i}] {s.title}: {s.snippet}" for i, s in enumerate(sources, 1)) \
        or "(no sources found)"


class SocraticReasoner:
    def __init__(self, llm: LLMClient, sources: Optional[SourceProvider] = None,
                 max_queries: int = 3, max_questions: int = 4, per_query: int = 2):
        self.llm = llm
        self.sources = sources if sources is not None else CombinedProvider()
        self.max_queries = max_queries
        self.max_questions = max_questions
        self.per_query = per_query

    def run(self, question: str) -> Dict[str, Any]:
        scratch: List[Dict[str, str]] = []

        def log(stage, content):
            scratch.append({"stage": stage, "content": content})

        draft = self.llm.generate(DRAFT.format(q=question))
        draft_answer = _final_line(draft)
        log("draft", draft)

        queries = _json_list(self.llm.generate(QUERIES.format(q=question, draft=draft)))[:self.max_queries]
        if not queries:
            queries = [question]
        log("queries", json.dumps(queries))

        sources: List[Source] = []
        seen = set()
        for q in queries:
            for s in self.sources.search(q, self.per_query):
                if s.url not in seen:
                    seen.add(s.url)
                    sources.append(s)
        src_block = _render_sources(sources)
        log("sources", src_block)

        questions = _json_list(
            self.llm.generate(SOCRATIC.format(q=question, draft=draft, sources=src_block))
        )[:self.max_questions]
        log("socratic_questions", json.dumps(questions))

        checks = []
        for chk in questions:
            ans = self.llm.generate(ANSWER.format(q=question, sources=src_block, check=chk))
            checks.append({"question": chk, "answer": ans.strip()})
            log("socratic_answer", f"Q: {chk}\nA: {ans.strip()}")

        checks_block = "\n".join(f"- {c['question']}\n  -> {c['answer']}" for c in checks) or "(none)"
        revised = self.llm.generate(
            REVISE.format(q=question, draft=draft, checks=checks_block, sources=src_block))
        final_answer = _final_line(revised)
        corrections = _corrections_line(revised)
        log("revision", revised)

        return {
            "question": question,
            "draft_answer": draft_answer,
            "final_answer": final_answer,
            "corrections": corrections,
            "queries": queries,
            "sources": [s.to_dict() for s in sources],
            "socratic": checks,
            "scratchpad": scratch,
        }


def transcript(result: Dict[str, Any]) -> str:
    lines = [f"Q: {result['question']}", "", f"Draft answer:  {result['draft_answer']}", ""]
    lines.append(f"Lookup queries: {result['queries']}")
    lines.append(f"Sources ({len(result['sources'])}):")
    for i, s in enumerate(result["sources"], 1):
        lines.append(f"  [{i}] {s['title']}  <{s['url']}>")
    lines.append("")
    lines.append("Socratic checks:")
    for c in result["socratic"]:
        lines.append(f"  ? {c['question']}")
        lines.append(f"    -> {c['answer']}")
    lines.append("")
    lines.append(f"CORRECTIONS: {result['corrections'] or 'none'}")
    lines.append(f"FINAL ANSWER: {result['final_answer']}")
    return "\n".join(lines)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Socratic, web-grounded reasoning agent")
    p.add_argument("question", nargs="?", default="Who wrote the novel 1984 and when was it published?")
    p.add_argument("--backend", default=None, help="ollama | transformers | echo (default: ollama)")
    p.add_argument("--model", default=None)
    p.add_argument("--offline", action="store_true", help="no web lookup (sources = none)")
    p.add_argument("--json", action="store_true")
    args = p.parse_args(argv)

    sources = None
    if args.offline:
        from websearch import StaticProvider
        sources = StaticProvider()
    agent = SocraticReasoner(make_client(args.backend, args.model), sources=sources)
    result = agent.run(args.question)
    print(json.dumps(result, indent=2) if args.json else transcript(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
