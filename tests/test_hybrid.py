import math

from src.retrieval.hybrid import _weight_query_terms


def test_filters_generic_and_absent_terms():
    terms, weights, distinctive = _weight_query_terms(
        {"diffusion", "coefficient", "affect", "unknown"},
        {
            "diffusion": 2,
            "coefficient": 1,
            "affect": 8,
        },
        10,
    )

    assert terms == {"diffusion", "coefficient"}
    assert "affect" not in terms
    assert "unknown" not in terms

    assert weights["coefficient"] > weights["diffusion"]
    assert distinctive == {"coefficient", "diffusion"}


def test_falls_back_to_generic_terms_when_no_specific_terms_exist():
    terms, weights, distinctive = _weight_query_terms(
        {"affect", "increase"},
        {"affect": 4, "increase": 6},
        10,
    )

    assert terms == {"affect", "increase"}
    assert set(weights) == terms
    assert len(distinctive) == 2


def test_falls_back_to_absent_terms_when_no_terms_exist_in_corpus():
    terms, weights, distinctive = _weight_query_terms(
        {"unseen"},
        {},
        10,
    )

    assert terms == {"unseen"}
    assert weights["unseen"] == math.log(11) + 1
    assert distinctive == {"unseen"}


def test_empty_query_terms_return_empty_results():
    terms, weights, distinctive = _weight_query_terms(
        set(),
        {},
        10,
    )

    assert terms == set()
    assert weights == {}
    assert distinctive == set()
