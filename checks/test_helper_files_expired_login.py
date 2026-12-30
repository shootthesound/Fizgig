"""A tokenizer, processor or config fetched on a model's first use survives an expired Hugging Face login (#474): the
Hub refuses the saved login even for a public repo, and transformers then says the repo doesn't exist, so the fetch is
tried once more without the login, as every other Fizgig download is."""
import pytest

pytest.importorskip("huggingface_hub")
import huggingface_hub

from fizgig.utils import hf_cache, hf_public


def _expired():
    # as transformers raises it: its own message, the Hub's refusal as the cause
    e = OSError("some/repo is not a local folder and is not a valid model identifier")
    e.__cause__ = RuntimeError('OAuth token has expired: "exp" claim timestamp check failed')
    return e


class Tokenizer:
    calls = []

    @classmethod
    def from_pretrained(cls, repo, **kw):
        cls.calls.append(kw)
        if kw.get("local_files_only"):
            raise OSError("not cached")
        if kw.get("token") is not False:
            raise _expired()
        return (repo, kw)

    @classmethod
    def from_single_file(cls, path, config=None, **kw):
        return cls.from_pretrained(config, **kw)


@pytest.fixture(autouse=True)
def refused_login(monkeypatch):
    Tokenizer.calls = []
    monkeypatch.setattr(hf_cache, "cached_snapshot_dir", lambda repo, revision=None: None)
    monkeypatch.setattr(hf_public, "_sent_token", lambda kw: (kw or {}).get("token") is not False)
    monkeypatch.setattr(hf_public, "_noted", True)

    def hub(*a, **kw):
        if kw.get("local_files_only"):
            raise FileNotFoundError("not cached")
        if kw.get("token") is not False:
            raise _expired()
        return "file"
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", hub)


def test_the_shared_loader_tries_again_without_the_login():
    repo, kw = hf_cache.from_pretrained_cache_first(Tokenizer, "some/repo", subfolder="tokenizer")
    assert repo == "some/repo" and kw == {"subfolder": "tokenizer", "token": False}


def test_the_try_without_the_login_sends_no_login_at_all(monkeypatch):
    """transformers doesn't pass token=False on to every request it makes, so the saved login is switched off for the
    whole try, and back on after it."""
    from huggingface_hub import constants
    from huggingface_hub.utils import build_hf_headers
    monkeypatch.setattr(constants, "HF_HUB_DISABLE_IMPLICIT_TOKEN", False)
    monkeypatch.setattr("huggingface_hub.utils._headers.get_token", lambda: "hf_expired")

    class Forgetful(Tokenizer):
        @classmethod
        def from_pretrained(cls, repo, **kw):
            if "authorization" in build_hf_headers():          # a request made without the caller's token
                raise _expired()
            return repo
    assert hf_cache.from_pretrained_cache_first(Forgetful, "some/repo") == "some/repo"
    assert build_hf_headers()["authorization"] == "Bearer hf_expired"


def test_a_single_file_models_config_too():
    repo, kw = hf_cache.single_file_cache_first(Tokenizer, "vae.safetensors", "some/repo", torch_dtype="x")
    assert repo == "some/repo" and kw == {"torch_dtype": "x", "token": False}


def test_the_likeness_models_too():
    face_utils = pytest.importorskip("fizgig.face_utils")
    repo, kw = face_utils._hf_pretrained(Tokenizer, "some/repo", "abc")
    assert repo == "some/repo" and kw == {"revision": "abc", "token": False}


def test_vimoos_glyph_files_too():
    text = pytest.importorskip("fizgig.vimoo.text")
    assert text._glyph_asset("assets/color_idx.json") == "file"


def test_another_failure_is_reported_as_it_was():
    class Broken(Tokenizer):
        @classmethod
        def from_pretrained(cls, repo, **kw):
            raise OSError("No space left on device")
    with pytest.raises(OSError, match="No space left"):
        hf_cache.from_pretrained_cache_first(Broken, "some/repo")
