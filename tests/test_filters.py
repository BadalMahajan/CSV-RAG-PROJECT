from src.filters import filter_rows
from src.query_parser import QueryFilters


def test_work_mode_uses_its_own_column(rows):
    # Bug 3: "remote" lives in Remote/Hybrid/Onsite, not in Location.
    assert filter_rows(rows, QueryFilters(work_modes=("remote",))) == [0, 3]


def test_onsite_matches_hyphenated_value(rows):
    assert filter_rows(rows, QueryFilters(work_modes=("onsite",))) == [1, 4]


def test_all_filters_must_hold(rows):
    f = QueryFilters(work_modes=("remote",), titles=("product manager",), skills=("kubernetes",))
    assert filter_rows(rows, f) == [0]


def test_no_match_returns_empty_not_everything(rows):
    # Bug 4: the old code fell back to all rows here.
    assert filter_rows(rows, QueryFilters(titles=("airline pilot",))) == []


def test_skill_match_is_exact_per_skill(rows):
    # "java" must not match a row that only lists "javascript"-like text.
    rows[2]["Skills Required"] = "JavaScript"
    assert filter_rows(rows, QueryFilters(skills=("java",))) == []
