"""A model whose caption tokens share the picture's sequence costs memory by caption length (#472): Auto counts the
dataset's longest cached caption past what the description's figures cover, and plans as before under that."""
import inspect

import torch
from safetensors.torch import save_file

from fizgig.dataset import compact_text
from fizgig.families import quant, train
from fizgig.families.registry import get


def _cache(path, tokens, compact):
    mask = torch.zeros(512, dtype=torch.bool)
    mask[:tokens] = True
    sd = {"cond__hidden_states": torch.randn(512, 8), "cond__attention_mask": mask}
    if compact:
        compact_text.save(sd, str(path), {"caption1": "x"})
    else:
        save_file(sd, str(path), {"caption1": "x"})
    return str(path)


def test_the_longest_caption_is_read_from_full_and_compact_caches(tmp_path):
    paths = [_cache(tmp_path / "a.safetensors", 120, True), _cache(tmp_path / "b.safetensors", 399, True),
             _cache(tmp_path / "c.safetensors", 250, False), str(tmp_path / "missing.safetensors")]
    assert quant.longest_caption_tokens(paths) == 399
    assert quant.longest_caption_tokens([]) == 0


def test_krea_2_carries_the_measured_figure():
    assert get("krea2").caption_memory == (300, 0.41, 0.61)


def test_captions_the_figures_cover_add_nothing():
    desc = get("krea2")
    for tokens in (0, 80, 129, 300):
        assert quant.caption_extra_gb(desc, tokens, "lokr") == 0.0
        assert quant.caption_extra_gb(desc, tokens, "lora") == 0.0


def test_longer_captions_add_the_measured_rate():
    desc = get("krea2")
    assert abs(quant.caption_extra_gb(desc, 400, "lokr") - 0.61) < 1e-6
    assert abs(quant.caption_extra_gb(desc, 500, "lora") - 0.82) < 1e-6
    assert quant.caption_extra_gb(desc, 477, "LoKR") > quant.caption_extra_gb(desc, 477, "lora")


def test_a_family_without_the_figure_counts_nothing():
    for key in ("klein", "zimage", "sdxl"):
        assert quant.caption_extra_gb(get(key), 512, "lokr") == 0.0


def test_the_plan_swaps_more_blocks_for_long_captions_and_none_for_ordinary_ones():
    desc = get("krea2")
    drv = desc.load_driver()
    kw = dict(free_gb=16.0, megapixels=1.0)
    ordinary = quant.plan(desc, drv, "int8", -1, adapter_gb=quant.caption_extra_gb(desc, 129, "lora"), **kw)
    plain = quant.plan(desc, drv, "int8", -1, **kw)
    long = quant.plan(desc, drv, "int8", -1, adapter_gb=quant.caption_extra_gb(desc, 500, "lora"), **kw)
    assert ordinary == plain
    assert long[1] > plain[1]


def test_the_trainer_counts_it_and_warns_when_nothing_in_the_plan_can_move():
    src = inspect.getsource(train)
    assert "quant.longest_caption_tokens(_text_cache_paths(group))" in src
    assert "quant.caption_extra_gb(desc, caption_tokens, network_type)" in src
    assert "shorten the longest captions (Bilingual about doubles them)" in " ".join(src.replace('"', "").split())
