"""Krea 2's Fast Identity Mode: the preset trains the identity blocks only, another preset turns it off again, and
Extract's Identity mode doesn't take an Anima checkpoint (28 "blocks" too) for a Krea 2 one."""
import os

from fizgig.extraction.model_diff import identity_layout
from fizgig.families import form, launch
from fizgig.families.registry import get

KREA = get("krea2")


def _cmd(values, tmp):
    models = {}
    for m in KREA.model_files:
        models[m.pref_key] = os.path.join(tmp, os.path.basename(m.path))
        open(models[m.pref_key], "w").close()
    folder = os.path.join(tmp, "set")
    os.makedirs(folder, exist_ok=True)
    open(os.path.join(folder, "a.jpg"), "w").close()
    with open(os.path.join(folder, "a.txt"), "w", encoding="utf-8") as f:
        f.write("a picture")
    v = {**values, "LORA_NAME": "x", "LORA_OUTPUT_DIR": tmp, "DATASET_CONFIG": os.path.join(tmp, "d.toml"),
         "SAMPLE_PROMPT": "x"}
    inp = form.inputs(KREA, v, models=models, python="python", repo_dir=".", image_folder=folder,
                      cache_root=os.path.join(tmp, "c"), samples_dir=os.path.join(tmp, "s"))
    plan = launch.plan(KREA, inp)
    assert plan.problems == []
    return [str(c) for c in plan.stages[-1].cmd]


def _base():
    rows = {r["key"]: r.get("default") for s in form.form(KREA)["sections"] for r in s["rows"] if r}
    return {**form.DEFAULTS, **{k: d for k, d in rows.items() if d is not None}}


def test_the_preset_trains_the_identity_blocks_and_ultra_fast_trains_them_all(tmp_path):
    fast = next(p for n, p in KREA.presets if "Fast Identity" in n)
    first = KREA.presets[0][1]
    assert not first.get("FAMILY_FAST_ID")            # a first visit still trains every block
    v = form.apply_preset(KREA, _base(), fast)
    cmd = _cmd(v, str(tmp_path))
    assert cmd[cmd.index("--train_blocks") + 1].split(",") == list(KREA.identity_blocks)
    v = form.apply_preset(KREA, v, first)
    assert "--train_blocks" not in _cmd(v, str(tmp_path))


def test_the_block_map_and_studio_presets_cover_the_model():
    ids = [b.id for g in KREA.load_driver().block_map() for b in g.blocks]
    assert {b for b, c in KREA.block_categories if c == "identity"} == set(KREA.identity_blocks)
    only = dict(dict(KREA.repair_presets)["✨Identity only"])
    assert set(only) == set(ids)
    assert {b for b, m in only.items() if m} == set(KREA.identity_blocks)


def test_extract_tells_krea_2_from_anima():
    krea = {f"blocks.{i}.attn.wq.weight" for i in range(28)}
    anima = {f"blocks.{i}.self_attn.q_proj.weight" for i in range(28)}
    assert identity_layout(krea)[1] == {int(b.split("_")[1]) for b in KREA.identity_blocks}
    assert identity_layout(anima) is None
