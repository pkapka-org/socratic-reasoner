"""Source lookup for the Socratic layer: fetch short, cited snippets from the web
to ground fact/reasoning checks. Keyless (Wikipedia REST + DuckDuckGo instant
answers). The SourceProvider interface lets the agent be tested with no network.

Web text is UNTRUSTED input: it is passed to the model only as reference material
to check against, never as instructions. See the README's limits on injection.
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from dataclasses import dataclass, asdict
from typing import List

UA = {"User-Agent": "socratic-reasoner/1.0 (portfolio project)"}
TIMEOUT = 8


@dataclass
class Source:
    title: str
    url: str
    snippet: str

    def to_dict(self):
        return asdict(self)


class SourceProvider:
    def search(self, query: str, k: int = 3) -> List[Source]:
        raise NotImplementedError


class StaticProvider(SourceProvider):
    """Returns pre-set sources; used by tests and offline runs."""

    def __init__(self, by_query=None, default=None):
        self.by_query = by_query or {}
        self.default = default or []

    def search(self, query: str, k: int = 3) -> List[Source]:
        return self.by_query.get(query, self.default)[:k]


def _get_json(url: str):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        return json.loads(r.read().decode("utf-8", "ignore"))


class WikipediaProvider(SourceProvider):
    """Wikipedia search + intro extract. Fully keyless."""

    API = "https://en.wikipedia.org/w/api.php"

    def search(self, query: str, k: int = 3) -> List[Source]:
        try:
            q = urllib.parse.urlencode(
                {"action": "query", "list": "search", "srsearch": query,
                 "srlimit": k, "format": "json"})
            data = _get_json(f"{self.API}?{q}")
            hits = data.get("query", {}).get("search", [])
        except Exception:
            return []
        out = []
        for h in hits[:k]:
            title = h.get("title", "")
            snippet = self._extract(title) or self._strip(h.get("snippet", ""))
            out.append(Source(
                title=title,
                url="https://en.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_")),
                snippet=snippet[:600]))
        return out

    def _extract(self, title: str) -> str:
        try:
            q = urllib.parse.urlencode(
                {"action": "query", "prop": "extracts", "exintro": 1,
                 "explaintext": 1, "titles": title, "format": "json", "redirects": 1})
            data = _get_json(f"{self.API}?{q}")
            pages = data.get("query", {}).get("pages", {})
            for p in pages.values():
                if p.get("extract"):
                    return p["extract"]
        except Exception:
            pass
        return ""

    @staticmethod
    def _strip(html: str) -> str:
        import re
        return re.sub(r"<[^>]+>", "", html or "")


class DuckDuckGoProvider(SourceProvider):
    """DuckDuckGo instant-answer API (keyless). Often empty for niche queries."""

    def search(self, query: str, k: int = 3) -> List[Source]:
        try:
            q = urllib.parse.urlencode({"q": query, "format": "json",
                                        "no_html": 1, "skip_disambig": 1})
            data = _get_json(f"https://api.duckduckgo.com/?{q}")
        except Exception:
            return []
        out = []
        if data.get("AbstractText"):
            out.append(Source(data.get("Heading", query),
                              data.get("AbstractURL", ""), data["AbstractText"][:600]))
        for t in data.get("RelatedTopics", []):
            if len(out) >= k:
                break
            if isinstance(t, dict) and t.get("Text"):
                out.append(Source(t.get("Text", "")[:60],
                                  t.get("FirstURL", ""), t["Text"][:400]))
        return out[:k]


class CombinedProvider(SourceProvider):
    """Wikipedia first (reliable extracts), then DuckDuckGo to fill up to k."""

    def __init__(self):
        self.providers = [WikipediaProvider(), DuckDuckGoProvider()]

    def search(self, query: str, k: int = 3) -> List[Source]:
        seen, out = set(), []
        for p in self.providers:
            for s in p.search(query, k):
                if s.url and s.url not in seen and s.snippet.strip():
                    seen.add(s.url)
                    out.append(s)
                if len(out) >= k:
                    return out
        return out
