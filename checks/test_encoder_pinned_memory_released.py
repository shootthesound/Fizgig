"""Dropping a text encoder hands back the page-locked system memory it was streamed from (H3 on a card under 27 GB: 15 GB
stayed held for the whole run)."""
import pytest

torch = pytest.importorskip("torch")
from fizgig.families import driver


def test_page_locked_memory_is_handed_back(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append("card"))
    monkeypatch.setattr(torch._C, "_host_emptyCache", lambda: calls.append("system"), raising=False)

    class D(driver.FamilyDriver):
        def unload_text_encoder(self, te):
            calls.append("unload")

    D().unload_text_encoder(object())
    assert calls == ["unload", "card", "system"]


def test_a_torch_without_it_still_releases(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.delattr(torch._C, "_host_emptyCache", raising=False)
    driver.release_memory()
