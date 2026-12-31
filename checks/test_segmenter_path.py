"""Make masks opens its person finder when Fizgig sits in a folder with an accent or Chinese letters: on Windows the
library can't open such a path itself, so the file's bytes are handed to it."""
import os
import sys
import types

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from fizgig.dataset import automask  # noqa: E402


class _Interpreter:
    """The library as it is on a Windows PC with code page 1252."""

    def __init__(self, model_path=None, model_content=None):
        if model_path is not None and not str(model_path).isascii():
            raise ValueError(f"Could not open '{model_path}'.The model allocation is null/empty")
        self.content = model_content if model_content is not None else open(model_path, "rb").read()

    def allocate_tensors(self):
        pass

    def get_input_details(self):
        return [{"index": 0, "shape": (1, 256, 256, 3)}]

    def get_output_details(self):
        return [{"index": 1}]


def test_the_model_opens_from_a_folder_with_an_accent(tmp_path, monkeypatch):
    lib = types.ModuleType("ai_edge_litert")
    lib.interpreter = types.ModuleType("ai_edge_litert.interpreter")
    lib.interpreter.Interpreter = _Interpreter
    monkeypatch.setitem(sys.modules, "ai_edge_litert", lib)
    monkeypatch.setitem(sys.modules, "ai_edge_litert.interpreter", lib.interpreter)
    for folder in ("plain", "é写"):
        (tmp_path / folder).mkdir()
        p = tmp_path / folder / "m.tflite"
        p.write_bytes(b"the model")
        seg = automask.Segmenter(str(p))
        assert seg.it.content == b"the model" and (seg.h, seg.w) == (256, 256)
