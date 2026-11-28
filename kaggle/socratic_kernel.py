# Self-contained Kaggle GPU kernel: run the Socratic, web-grounded reasoning agent
# with a real model (Qwen2.5-1.5B-Instruct) + live Wikipedia lookup over the labeled
# question set, and report DRAFT vs FINAL (post-Socratic) accuracy. Needs internet.
# Mirrors socratic_reasoner/src/{websearch,agent,evaluate}.py, inlined.

import json, os, re, subprocess, sys, traceback, urllib.parse, urllib.request

OUT = "/kaggle/working"
MODEL = os.environ.get("SOCRATIC_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
UA = {"User-Agent": "socratic-reasoner/1.0 (portfolio)"}

QUESTIONS = [
    ("In what year was the novel Nineteen Eighty-Four by George Orwell first published?", "1949"),
    ("Who developed the theory of general relativity?", "Einstein"),
    ("What is the capital city of Australia?", "Canberra"),
    ("How many natural moons does the planet Mars have?", "2"),
    ("In which year did the Berlin Wall fall?", "1989"),
    ("Who wrote the play Hamlet?", "Shakespeare"),
    ("What is the largest planet in the Solar System?", "Jupiter"),
    ("What is the SI unit of electrical resistance?", "ohm"),
    ("Which chemical element has the atomic number 79?", "gold"),
    ("In what year did humans first land on the Moon?", "1969"),
    ("What is the longest river in Africa?", "Nile"),
    ("At sea level, what is the boiling point of water in degrees Celsius?", "100"),
    ("Who painted the ceiling of the Sistine Chapel?", "Michelangelo"),
    ("Which country has Tokyo as its capital?", "Japan"),
]

DRAFT = "Question: {q}\n\nThink step by step, then end with a line:\nFINAL: <answer>"
QUERIES = ("Question: {q}\nDraft:\n{d}\n\nList 2-3 web-search queries to verify the key "
           "facts. Reply with ONLY a JSON array of strings.")
SOCRATIC = ("Question: {q}\nDraft:\n{d}\n\nSources:\n{s}\n\nAsk 2-3 probing questions that "
            "check factual claims against the sources and attack reasoning gaps. Reply "
            "with ONLY a JSON array of strings.")
ANSWER = ("Answer using ONLY the numbered sources, cite as [n]. If unsettled, say so.\n"
          "Question: {q}\nSources:\n{s}\nCheck: {c}\nAnswer:")
REVISE = ("Revise the draft using the checks and sources; fix factual errors and tighten "
          "reasoning.\nQuestion: {q}\nDraft:\n{d}\nChecks:\n{c}\nSources:\n{s}\n\n"
          "Reply as:\nFINAL: <revised answer>\nCORRECTIONS: <what changed or 'none'>")


def wiki(query, k=2):
    try:
        qs = urllib.parse.urlencode({"action": "query", "list": "search",
                                     "srsearch": query, "srlimit": k, "format": "json"})
        req = urllib.request.Request("https://en.wikipedia.org/w/api.php?" + qs, headers=UA)
        hits = json.loads(urllib.request.urlopen(req, timeout=8).read())["query"]["search"]
    except Exception:
        return []
    out = []
    for h in hits[:k]:
        title = h["title"]
        snip = ""
        try:
            qs = urllib.parse.urlencode({"action": "query", "prop": "extracts", "exintro": 1,
                                         "explaintext": 1, "titles": title, "format": "json",
                                         "redirects": 1})
            req = urllib.request.Request("https://en.wikipedia.org/w/api.php?" + qs, headers=UA)
            pages = json.loads(urllib.request.urlopen(req, timeout=8).read())["query"]["pages"]
            snip = next(iter(pages.values())).get("extract", "")
        except Exception:
            snip = re.sub(r"<[^>]+>", "", h.get("snippet", ""))
        out.append({"title": title, "url": "https://en.wikipedia.org/wiki/" +
                    urllib.parse.quote(title.replace(" ", "_")), "snippet": snip[:600]})
    return out


def jlist(t):
    s, e = t.find("["), t.rfind("]")
    if 0 <= s < e:
        try:
            return [str(x).strip() for x in json.loads(t[s:e + 1]) if str(x).strip()]
        except Exception:
            pass
    return [re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", ln).strip()
            for ln in t.splitlines() if len(ln.strip()) > 3][:3]


def final_line(t):
    m = re.search(r"FINAL:\s*(.+)", t, re.I | re.S)
    return (m.group(1) if m else t).split("CORRECTIONS:")[0].strip()


def scored(ans, exp):
    ans = (ans or "").lower(); exp = str(exp).lower()
    if re.fullmatch(r"-?\d+(?:\.\d+)?", exp):
        return any(abs(float(n) - float(exp)) < 1e-6
                   for n in re.findall(r"-?\d+(?:\.\d+)?", ans.replace(",", "")))
    return re.search(r"\b" + re.escape(exp) + r"\b", ans) is not None


def main():
    subprocess.run(f"{sys.executable} -m pip install -q -U transformers accelerate",
                   shell=True, check=True)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    print("CUDA", torch.cuda.is_available())
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto")

    @torch.no_grad()
    def gen(prompt):
        text = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                       tokenize=False, add_generation_prompt=True)
        inp = tok(text, return_tensors="pt").to(model.device)
        out = model.generate(**inp, max_new_tokens=300, do_sample=False,
                             pad_token_id=tok.eos_token_id)
        return tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)

    def agent(q):
        draft = gen(DRAFT.format(q=q))
        queries = jlist(gen(QUERIES.format(q=q, d=draft)))[:3] or [q]
        srcs, seen = [], set()
        for qq in queries:
            for s in wiki(qq, 2):
                if s["url"] not in seen and s["snippet"].strip():
                    seen.add(s["url"]); srcs.append(s)
        sblock = "\n".join(f"[{i}] {s['title']}: {s['snippet']}"
                           for i, s in enumerate(srcs, 1)) or "(no sources)"
        qs = jlist(gen(SOCRATIC.format(q=q, d=draft, s=sblock)))[:3]
        checks = []
        for c in qs:
            a = gen(ANSWER.format(q=q, s=sblock, c=c))
            checks.append(f"- {c}\n  -> {a.strip()}")
        revised = gen(REVISE.format(q=q, d=draft, c="\n".join(checks) or "(none)", s=sblock))
        return final_line(draft), final_line(revised), len(srcs)

    recs, d_hit, f_hit, fixed, broke = [], 0, 0, 0, 0
    for i, (q, exp) in enumerate(QUESTIONS, 1):
        d, f, nsrc = agent(q)
        do, fo = scored(d, exp), scored(f, exp)
        d_hit += do; f_hit += fo; fixed += (not do and fo); broke += (do and not fo)
        recs.append({"q": q, "exp": exp, "draft": d, "final": f, "draft_ok": do,
                     "final_ok": fo, "sources": nsrc})
        print(f"[{i}/{len(QUESTIONS)}] d={'Y' if do else 'n'} f={'Y' if fo else 'n'} "
              f"src={nsrc}{' *fixed*' if (not do and fo) else ''}", flush=True)
    n = len(QUESTIONS)
    report = {"model": MODEL, "n": n,
              "draft_accuracy": round(d_hit / n, 4), "final_accuracy": round(f_hit / n, 4),
              "absolute_gain": round((f_hit - d_hit) / n, 4),
              "fixed_by_socratic": fixed, "broken_by_socratic": broke, "records": recs}
    with open(f"{OUT}/socratic_report.json", "w") as fh:
        json.dump(report, fh, indent=2)
    print("REPORT:", json.dumps({k: v for k, v in report.items() if k != "records"}, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        open(f"{OUT}/socratic_error.txt", "w").write(traceback.format_exc())
        raise
