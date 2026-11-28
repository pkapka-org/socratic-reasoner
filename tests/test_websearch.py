"""Source-provider tests. The network-dependent check skips cleanly offline."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from websearch import (CombinedProvider, Source, StaticProvider,  # noqa: E402
                       WikipediaProvider)


def test_static_provider_by_query_and_default():
    p = StaticProvider(by_query={"x": [Source("T", "u", "s")]},
                       default=[Source("D", "du", "ds")])
    assert p.search("x")[0].title == "T"
    assert p.search("other")[0].title == "D"
    assert p.search("other", k=0) == []


def test_wikipedia_strip_tags():
    assert WikipediaProvider._strip('<span class="x">George <b>Orwell</b></span>') == "George Orwell"


def test_combined_dedups_by_url(monkeypatch):
    dup = Source("A", "http://same", "snippet one")
    dup2 = Source("B", "http://same", "snippet two")
    uniq = Source("C", "http://other", "snippet three")
    c = CombinedProvider()
    c.providers = [StaticProvider(default=[dup]), StaticProvider(default=[dup2, uniq])]
    out = c.search("q", k=5)
    urls = [s.url for s in out]
    assert urls == ["http://same", "http://other"]  # second dup dropped


def test_wikipedia_live_optional():
    """Live sanity check; skips if there is no network."""
    import pytest
    try:
        res = WikipediaProvider().search("George Orwell", k=2)
    except Exception:
        pytest.skip("network unavailable")
    if not res:
        pytest.skip("wikipedia returned nothing")
    assert any("orwell" in (s.title + s.snippet).lower() for s in res)
    assert res[0].url.startswith("https://en.wikipedia.org/wiki/")
