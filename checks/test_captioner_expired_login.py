"""A captioner's first-use download survives an expired Hugging Face login (#474): the saved login is sent even for
a public repo and gets a 401, so the download is tried once more without it, as every other Fizgig download is."""
import huggingface_hub
import pytest

from fizgig import captioners
from fizgig.utils import hf_public


class _Expired(Exception):
    def __init__(self):
        super().__init__('OAuth token has expired: "exp" claim timestamp check failed')


@pytest.fixture
def expired_login(monkeypatch):
    calls = []

    def fake(**kw):
        calls.append(kw)
        if kw.get("token") is not False:
            raise _Expired()
        return "ok"

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download",
                        lambda *a, **kw: (_ for _ in ()).throw(FileNotFoundError("not cached"))
                        if kw.get("local_files_only") else fake(**kw))
    monkeypatch.setattr(hf_public, "_sent_token", lambda kw: kw.get("token") is not False)
    monkeypatch.setattr(hf_public, "_noted", True)
    return calls


def test_a_captioner_downloads_without_the_expired_login(expired_login):
    desc = captioners.get("joycaption_beta_one")
    files = {"repo": desc.files.repo, "revision": desc.files.revision}
    captioners.Captioner.fetch(desc, files)
    assert [c.get("token") for c in expired_login] == [None, False]
    assert expired_login[-1]["repo_id"] == desc.files.repo and expired_login[-1]["revision"] == desc.files.revision


def test_the_tagger_downloads_without_the_expired_login(expired_login):
    from fizgig.captioners import wd_tagger
    desc = captioners.get("wd_eva02_large_v3")
    assert wd_tagger._fetch({"repo": desc.files.repo, "revision": desc.files.revision}, "model.onnx") == "ok"
    assert expired_login[-1].get("token") is False


def test_another_error_is_not_swallowed(monkeypatch):
    def boom(**kw):
        raise OSError("No space left on device")
    monkeypatch.setattr(huggingface_hub, "snapshot_download", boom)
    desc = captioners.get("joycaption_beta_one")
    with pytest.raises(OSError):
        captioners.Captioner.fetch(desc, {"repo": desc.files.repo, "revision": desc.files.revision})
