"""--skip_existing in the text stage re-encodes a caption that changed since its cache was written (#423)."""
import os
from types import SimpleNamespace

import torch
from safetensors.torch import save_file

from fizgig.scripts import cache_text


class _DS:
    def __init__(self, items):
        self.items = items

    def retrieve_text_encoder_output_cache_batches(self, workers):
        yield self.items


def test_skip_existing_reencodes_an_edited_caption(tmp_path):
    items = []
    for name, cached, now in (("a", "a clip, rolls left", "a clip, rolls right"), ("b", "a clip", "a clip")):
        p = os.path.join(tmp_path, f"{name}_te.safetensors")
        save_file({"x": torch.zeros(1)}, p, metadata={"caption1": cached})
        items.append(SimpleNamespace(text_encoder_output_cache_path=p, caption=now, item_key=name))
    items.append(SimpleNamespace(text_encoder_output_cache_path=os.path.join(tmp_path, "c_te.safetensors"),
                                 caption="new", item_key="c"))
    files = [{os.path.normpath(it.text_encoder_output_cache_path) for it in items[:2]}]
    encoded = []
    args = SimpleNamespace(skip_existing=True, batch_size=None, num_workers=1)
    cache_text.process_batches(args, [_DS(items)], files, [set()], lambda b: encoded.extend(i.item_key for i in b))
    assert sorted(encoded) == ["a", "c"]
