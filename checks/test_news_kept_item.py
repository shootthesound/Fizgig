"""A News item with keep_until stays on the Start tab's card until that day, however many newer items arrive."""
from fizgig.web import news


def _with(items, fn):
    old = news.NEWS
    news.NEWS = items
    try:
        return fn()
    finally:
        news.NEWS = old


def test_a_kept_item_is_not_pushed_off_by_newer_ones():
    items = [{"title": f"new {i}"} for i in range(4)] + [{"title": "kept", "keep_until": "2027-01-01"}, {"title": "old"}]
    titles = [n["title"] for n in _with(items, lambda: news.shown(today="2026-12-20"))]
    assert titles == ["new 0", "new 1", "kept"]


def test_after_its_day_the_newest_three_show():
    items = [{"title": f"new {i}"} for i in range(4)] + [{"title": "kept", "keep_until": "2027-01-01"}]
    titles = [n["title"] for n in _with(items, lambda: news.shown(today="2027-01-01"))]
    assert titles == ["new 0", "new 1", "new 2"]


def test_the_b300_item_is_kept_until_january():
    b300 = [n for n in news.NEWS if "B300" in n["title"]]
    assert b300 and b300[0]["keep_until"] == "2027-01-01"
    assert b300[0] in news.shown(today="2026-12-31")
