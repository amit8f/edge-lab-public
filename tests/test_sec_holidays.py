"""EDGAR holidays: no index request, an empty index (no network)."""
import pytest

from core import sec


def test_federal_holidays_on_market_days():
    assert sec.edgar_holiday("2026-10-12")           # Columbus Day: market open, EDGAR closed
    assert sec.edgar_holiday("2026-11-11")           # Veterans Day
    assert not sec.edgar_holiday("2026-10-13")


def test_executive_order_closures():
    # EDGAR closed 2025-12-24..26; the 24th's index request got 403 and stalled SP1's scan every night
    assert sec.edgar_holiday("2025-12-24") and sec.edgar_holiday("2025-12-26")
    assert sec.edgar_holiday("2025-01-09")
    assert sec.edgar_holiday("2026-12-24") and not sec.edgar_holiday("2026-12-23")
    assert not sec.edgar_holiday("2025-12-23") and not sec.edgar_holiday("2025-12-29")


def test_holiday_index_is_empty_without_a_request(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("no request on a holiday")
    monkeypatch.setattr(sec, "get", boom)
    idx = sec.daily_form_index("2026-10-12")
    assert len(idx) == 0 and list(idx.columns) == ["form", "company", "cik", "filed", "file"]
    with pytest.raises(AssertionError):
        sec.daily_form_index("2026-10-13")
