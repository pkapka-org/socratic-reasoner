"""Agent orchestration tests - no network, no model. Run: pytest -q"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from agent import (SocraticReasoner, _corrections_line, _final_line, _json_list,  # noqa: E402
                   transcript)
from llm import ScriptedClient  # noqa: E402
from websearch import Source, StaticProvider  # noqa: E402

# Replies are consumed in call order:
# 1 draft, 2 queries, 3 socratic questions, 4..n answers, last revise.
REPLIES = [
    "Orwell wrote it.\nFINAL: George Orwell, published 1948",          # draft (wrong year)
    '["1984 novel author", "1984 novel publication year"]',            # queries
    '["Is the author correct per the sources?", "Is the year right?"]',  # socratic qs
    "Yes, George Orwell [1].",                                          # answer 1
    "The source says 1949, not 1948 [1].",                             # answer 2
    "FINAL: George Orwell, published in 1949.\nCORRECTIONS: year 1948 -> 1949",  # revise
]
SOURCES = StaticProvider(default=[
    Source("Nineteen Eighty-Four",
           "https://en.wikipedia.org/wiki/Nineteen_Eighty-Four",
           "a dystopian novel by George Orwell, published in June 1949.")])


def run():
    llm = ScriptedClient(REPLIES)
    agent = SocraticReasoner(llm, sources=SOURCES, per_query=2)
    return agent.run("Who wrote 1984 and when was it published?"), llm


def test_web_layer_corrects_a_fact():
    res, _ = run()
    assert "1948" in res["draft_answer"]       # draft was wrong
    assert "1949" in res["final_answer"]        # corrected after web-grounded Socratic check
    assert "1949" in res["corrections"]


def test_sources_and_socratic_recorded():
    res, _ = run()
    assert len(res["sources"]) == 1
    assert res["sources"][0]["url"].endswith("Nineteen_Eighty-Four")
    assert len(res["socratic"]) == 2
    assert all(c["answer"] for c in res["socratic"])


def test_scratchpad_has_all_stages():
    res, _ = run()
    stages = [s["stage"] for s in res["scratchpad"]]
    for st in ("draft", "queries", "sources", "socratic_questions", "revision"):
        assert st in stages


def test_call_order_and_count():
    _, llm = run()
    # 3 setup calls + 2 answers + 1 revise = 6
    assert len(llm.calls) == 6


def test_offline_still_produces_answer():
    llm = ScriptedClient(REPLIES)
    agent = SocraticReasoner(llm, sources=StaticProvider())  # no sources
    res = agent.run("anything")
    assert res["final_answer"]
    assert res["sources"] == []


def test_transcript_renders():
    res, _ = run()
    t = transcript(res)
    assert "FINAL ANSWER:" in t and "Socratic checks:" in t


def test_json_list_parsing():
    assert _json_list('prefix ["a", "b"] suffix') == ["a", "b"]
    assert _json_list("1. first item\n2. second item") == ["first item", "second item"]


def test_final_and_corrections_parsing():
    txt = "FINAL: the answer\nCORRECTIONS: fixed x"
    assert _final_line(txt) == "the answer"
    assert _corrections_line(txt) == "fixed x"
