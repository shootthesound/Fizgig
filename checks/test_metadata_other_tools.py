"""#487: the tags and trigger phrase typed for a LoRA are also saved where LoRA Manager and the web viewers look (kohya's
ss_tag_frequency), and the model's name in ss_base_model_version."""
import inspect
import json
import time

import pytest
import torch
from safetensors.torch import save_file

from fizgig.families import train as T
from fizgig.training import metadata as M
from fizgig.utils import st_meta
from fizgig.web import server

TAGS = '(Common Tags) a woman, small "stud" earrings, // (Clothes 01): blue t-shirt, a woman,, caf\u00e9'
WORDS = ["filipin4", "(Common Tags) a woman", 'small "stud" earrings', "// (Clothes 01): blue t-shirt", "a woman", "caf\u00e9"]


def _md(arch="krea2", **kw):
    return M.add_other_tools_fields(M.build_metadata(None, arch, time.time(), title="t", **kw))


def _as_lora_manager_reads(md):
    """Its extract_trained_words: the first folder's words, most frequent first."""
    data = json.loads(md["ss_tag_frequency"])
    return [w for w, _n in sorted(data[list(data)[0]].items(), key=lambda x: x[1], reverse=True)]


def test_typed_tags_and_the_trigger_are_in_the_list_other_tools_read():
    md = _md(tags=TAGS, trigger_phrase="filipin4")
    assert _as_lora_manager_reads(md) == WORDS
    assert md["modelspec.tags"] == TAGS and md["ss_base_model_version"] == "Krea-2"


def test_nothing_typed_adds_no_tag_list():
    assert "ss_tag_frequency" not in _md()


def test_sdxl_goes_by_the_name_tools_know():
    assert _md("sdxl")["ss_base_model_version"] == "sdxl_base_v1-0"


@pytest.mark.parametrize("theirs", ['{"10_cat": {"cat": 12}}', "not json"])
def test_another_trainers_own_tag_list_and_model_name_stay(theirs):
    md = {"ss_tag_frequency": theirs, "ss_base_model_version": "flux1", "modelspec.tags": "x",
          "modelspec.architecture": "flux-1-dev/lora"}
    assert M.add_other_tools_fields(dict(md)) == md


def test_the_trainers_save_writes_them():
    assert "return add_other_tools_fields(md)" in inspect.getsource(T.train_family)


def _save(path, meta):
    """The Metadata tab's Save, as the page sends it."""
    import io

    class H(server.Handler):
        def __init__(self):
            body = json.dumps({"path": str(path), "meta": meta}).encode()
            self.path, self.rfile, self.out = "/api/metadata/save", io.BytesIO(body), None
            self.headers = {"Content-Length": str(len(body)), "Content-Type": "application/json", "Host": "127.0.0.1:8080",
                            "X-Fizgig-Token": server.TOKEN}
            self.client_address, self.command, self.request_version = ("127.0.0.1", 1), "POST", "HTTP/1.1"

        def json(self, obj, code=200):
            self.out = obj
    h = H()
    h.do_POST()
    return h.out


def test_the_metadata_tab_gives_an_older_lora_the_list_and_keeps_it_in_step(tmp_path):
    p = tmp_path / "old.safetensors"
    save_file({"a": torch.zeros(2)}, str(p), {"modelspec.tags": "red, blue", "modelspec.architecture": "Krea-2/lora"})
    assert _save(p, st_meta.read_metadata(p)).get("ok")
    md = st_meta.read_metadata(p)
    assert _as_lora_manager_reads(md) == ["red", "blue"] and md["ss_base_model_version"] == "Krea-2"
    _save(p, {**md, "modelspec.tags": "green"})
    assert _as_lora_manager_reads(st_meta.read_metadata(p)) == ["green"]
    _save(p, {**st_meta.read_metadata(p), "modelspec.tags": ""})
    assert "ss_tag_frequency" not in st_meta.read_metadata(p)
