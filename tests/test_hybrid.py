"""Hybrid search: BM25 finds exact codes, RRF merges rankings by position."""

from sentinel.rag.hybrid import bm25_ranking, reciprocal_rank_fusion, tokenize

DOCS = {
    "POL-003": "Unusual amount for the customer. Five times the average requires review.",
    "POL-007": "Night-time online spending. Online purchases above 200 USD at night.",
    "POL-008": "High-risk categories. shopping_net, misc_net and grocery_pos have more fraud.",
}


def test_tokenize_keeps_category_codes_whole():
    assert "misc_net" in tokenize("Online misc_net purchase")


def test_bm25_ranks_the_exact_category_code_first():
    assert bm25_ranking("misc_net order", DOCS)[0] == "POL-008"


def test_bm25_returns_every_document():
    assert sorted(bm25_ranking("nothing matches here", DOCS)) == sorted(DOCS)


def test_rrf_prefers_an_item_ranked_well_by_both():
    # b is 2nd and 1st; a is 1st and 3rd; c is 3rd and 2nd.
    assert reciprocal_rank_fusion([["a", "b", "c"], ["b", "c", "a"]])[0] == "b"


def test_rrf_keeps_an_item_found_by_one_list_only():
    assert "z" in reciprocal_rank_fusion([["a", "b"], ["z"]])
