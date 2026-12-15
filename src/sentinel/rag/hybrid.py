"""Hybrid policy search: keyword (BM25) and vector rankings merged by Reciprocal Rank Fusion.

Vector search matches meaning but misses exact identifiers such as category codes
(misc_net); BM25 matches exact terms but misses paraphrases. RRF merges the two rankings
by position only, so their different score scales never need to be compared.

Evaluated on 157 real agent queries (scripts/compare_retrieval.py), it retrieved fewer
expected policies than vector search alone (151 vs 163 of 192), so the agent does not use it.
"""

import math
import re
from collections import Counter
from pathlib import Path

from sentinel.rag.index import retrieve_policies
from sentinel.rag.policies import Policy

RRF_K = 60  # the usual constant from the original RRF paper
BM25_K1, BM25_B = 1.5, 0.75  # the usual BM25 defaults
TOKEN = re.compile(r"[a-z0-9_]+")


def tokenize(text: str) -> list[str]:
    """Lowercase words, keeping codes such as misc_net whole."""
    return TOKEN.findall(text.lower())


def bm25_ranking(query: str, documents: dict[str, str]) -> list[str]:
    """Every document ID, ordered by BM25 score for the query, best first."""
    tokens = {doc_id: tokenize(text) for doc_id, text in documents.items()}
    n = len(tokens)
    avg_len = sum(len(t) for t in tokens.values()) / n
    doc_freq = Counter(term for t in tokens.values() for term in set(t))
    query_terms = set(tokenize(query))
    scores = {}
    for doc_id, doc_tokens in tokens.items():
        counts = Counter(doc_tokens)
        length_norm = 1 - BM25_B + BM25_B * len(doc_tokens) / avg_len
        score = 0.0
        for term in query_terms & counts.keys():
            idf = math.log(1 + (n - doc_freq[term] + 0.5) / (doc_freq[term] + 0.5))
            tf = counts[term]
            score += idf * tf * (BM25_K1 + 1) / (tf + BM25_K1 * length_norm)
        scores[doc_id] = score
    return sorted(scores, key=lambda doc_id: (-scores[doc_id], doc_id))


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = RRF_K) -> list[str]:
    """Merge rankings: each item scores 1 / (k + rank) in every list it appears in."""
    scores: Counter = Counter()
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] += 1 / (k + rank)
    return sorted(scores, key=lambda item: (-scores[item], item))


def hybrid_retrieve(case: str, index_dir: Path, policies: list[Policy], k: int = 3) -> list[dict]:
    """The k policies ranked best by vector and keyword search together."""
    by_id = {p.policy_id: p for p in policies}
    vector = [r["policy_id"] for r in retrieve_policies(case, index_dir, k=len(policies))]
    keyword = bm25_ranking(case, {p.policy_id: f"{p.title}. {p.text}" for p in policies})
    merged = reciprocal_rank_fusion([vector, keyword])[:k]
    return [
        {"policy_id": pid, "title": by_id[pid].title, "text": by_id[pid].text} for pid in merged
    ]
