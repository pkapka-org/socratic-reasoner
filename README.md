# Socratic Reasoner

A reasoning agent that gives an existing model a **scratchpad**, a **web source-lookup**,
and an **auto-Socratic layer** — so it answers in a more up-to-date and better-grounded
way **without any fine-tuning**. The web acts as a secondary lookup into *documented,
cited sources*; the Socratic layer uses those sources to challenge and correct **both the
facts and the reasoning** of a first-draft answer.

No model is trained here — this orchestrates a model you already have (local or API)
with tools. That is deliberate: it keeps the project entirely clear of model-building and
makes every step inspectable.

## How it works

```
question
  -> DRAFT        model reasons on a scratchpad, commits a first answer
  -> LOOKUP       model proposes search queries; we fetch cited web sources
  -> SOCRATIC     model asks probing questions: factual claims (checked vs sources)
                  AND hidden assumptions / logical leaps
  -> ANSWER       each question answered using ONLY the numbered sources, cited [n]
  -> REVISE       answer rewritten; factual errors fixed, reasoning tightened,
                  with an explicit list of what changed
```

Every stage is appended to a scratchpad you can read back. Sources are keyless:
Wikipedia (search + intro extract) with a DuckDuckGo fallback.

## Run

```bash
cd socratic_reasoner
pip install -r requirements.txt           # stdlib only at runtime; pytest for tests
python src/agent.py "Who wrote 1984 and when was it published?" --backend ollama --model qwen2.5:7b
python src/agent.py "..." --offline       # skip the web (sources = none) to see the raw loop
```

The model backend is pluggable (`src/llm.py`): `ollama`, `transformers`, or `echo`
(tests). Any `callable(prompt) -> str` works.

## Does the web-grounded Socratic layer actually help?

`src/evaluate.py` runs the agent over a labeled question set and compares **draft** vs
**final** accuracy, and counts how many answers the layer *fixed* vs *broke*:

```bash
python src/evaluate.py --backend transformers --model Qwen/Qwen2.5-1.5B-Instruct
```

<!-- RESULTS:START -->
Measured on Kaggle (`Qwen2.5-1.5B-Instruct` + live Wikipedia) over 14 factual questions:

| metric | value |
|---|---|
| draft accuracy | 0.929 |
| final accuracy | 0.857 |
| fixed by Socratic layer | 0 |
| broken by Socratic layer | 1 |

Honest read: on this set the layer **did not help — it slightly hurt** (one answer
over-revised). The reason is diagnostic, not a bug: the 1.5B base was already right on
13/14 easy, timeless facts, so there was almost nothing to fix and every revision is pure
downside risk. The design targets the opposite regime — a weaker base model, or
questions that are ambiguous, multi-hop, or time-sensitive (where retrieval adds facts
the model lacks). The harness reports fixed-vs-broke precisely so this trade-off is
visible rather than hidden; a fair evaluation needs a harder, retrieval-sensitive set.
<!-- RESULTS:END -->

## Tests

```bash
pip install pytest && pytest -q        # 14 tests
```

Deterministic and offline: a `ScriptedClient` feeds per-step model replies and a
`StaticProvider` feeds mock sources, including a scenario where a wrong date in the draft
is corrected by a web-grounded Socratic check. One live Wikipedia test skips cleanly
with no network.

## Honest limits

- **Web content is untrusted.** Sources are given to the model as reference material to
  check against, never as instructions; still, a hostile page could try to mislead
  (prompt injection). A production version would sanitize and cross-check sources.
- The agent is only as good as the retrieval — niche questions may return thin sources,
  and the Socratic layer can occasionally *break* a right answer (the eval reports that
  count honestly).
- Quality scales with the backing model; a small model limits how well the Socratic
  questions and revisions are formed.
