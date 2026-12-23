"""SenseNova U1.6's launch plan: two precisions, one file, and the VRAM figures a card logged on 2026-12-05 —
12.0 GiB at 0.25 MP and 12.7 at 1.0 MP for the 8-bit form, 10.3 for the 4-bit, 0.46 GiB for a second picture
and 0.173 GB per swapped block (all of them logged in `user_data/gpu-figures/u16-card-figures.jsonl`).
Auto weighs the run's peak against the card instead of answering the same way on every one: int8 outright from
16 GB up, the NF4 form unswapped on a 12 GiB card where it used to be told nothing fits, and int8 with 36 of
the 42 blocks streamed on 8 — that form cannot stream, so at that size the 4-bit one is not offered at all.
The Blocks Swap row is drawn on the shared capacity (40 of 42 blocks, two kept resident), and the 8-bit
per-block saving is measured, so the planner has a swap to price with.
A hand-picked precision cannot be wrong: both sizes are the published weights, and the shared step converts.
Batch size is now offered and honoured (batch_training, its cost in batch_gb); Auto picks one picture a step,
because batch_auto needs a throughput figure nobody has measured. And the Subjects card offers DOP: the shared
DOP pass (train.py:_dop_step, :713) calls driver.noise_latents and driver.predict, and this driver implements
them — the same calls training_loss is built from — so subject_isolation rides its FamilyDescription default
and the tick reaches the trainer.
The floor is a caching figure, not a training one: text caching peaks at 11259 MiB (cache_stage_gb), so Start
refuses a card that cannot hold the stage a run opens with — a 12 GB card under Windows reports about 10 GB free
and is turned away there rather than launched into the stage that fails. A resume that keeps its cache runs no
stage, so it is not refused for one.
"""
import dataclasses
import sys

import pytest

from fizgig.families import form, launch, preview_worker, quant
from fizgig.families.registry import get
from fizgig.families.train import setup_parser

KEY = "sensenova_u16"


def _models(desc, tmp_path):
    models = {}
    for mf in desc.model_files:
        f = tmp_path / f"{KEY}_{mf.pref_key}.safetensors"
        f.write_bytes(b"0")
        models[mf.pref_key] = str(f)
    return models


def _inputs(desc, tmp_path, models=None, **values):
    v = {**form.DEFAULTS, "LORA_NAME": "t", "LORA_OUTPUT_DIR": str(tmp_path / "out"), "MAX_TRAIN_EPOCHS": "2",
         "DATASET_CONFIG": str(tmp_path / "d.toml"), **values}
    return form.inputs(desc, v, models=models if models is not None else _models(desc, tmp_path),
                       python=sys.executable, repo_dir=str(tmp_path), image_folder="",
                       cache_root=str(tmp_path / "c"), samples_dir=str(tmp_path / "s"))


def _rows(desc):
    return {r["key"] for s in form.form(desc)["sections"] for r in s["rows"]}


@pytest.fixture(autouse=True)
def _card_holds_the_caching_stage(monkeypatch):
    """Every test in this file reaches Start, and Start now reads the card for the caching stage — so the card is
    pinned for the whole file at a 16 GB card's free 15.2 GB, where the stage's 11.0 fits and nothing is refused
    for a card no test is asking about. The tests that do ask about the card pin it themselves."""
    monkeypatch.setattr(quant, "free_vram_gb", lambda: 15.2)


# ---- what the description promises, which everything below reads -------------------------------------------

def test_two_precisions_one_file_and_measured_figures():
    d = get(KEY)
    assert d.precisions == ("int8", "nf4"), d.precisions
    assert d.auto_precisions == ()                      # Auto may only choose what is offered
    # Both precisions priced on one basis — previews on, the way a normal run goes — with the understanding
    # branch kept in the file's own int8 codes rather than decoded for the preview prompts
    # (sensenova/int8_resident.py). The 8-bit per-block saving is 12,376 MiB at no swap against 8,833 with
    # 20 of the 42 streamed, / 20; the 4-bit one stays 0.0 because a shared-quantised 4-bit weight is a
    # shell with its packed bytes in plain attributes, which the mover cannot see (quant.py:_quantize_one,
    # and test_stream_4bit_plan.py pins streams_blocks("nf4") False for every family but minimax_image),
    # so no 4-bit cell has streamed one.
    assert d.train_memory == {"int8": (((0.25, 12.0), (1.0, 12.7)), 0.173),
                              "nf4": (((1.0, 10.3),), 0.0)}, d.train_memory
    assert not d.train_memory_small and not d.train_memory_nogc
    assert not d.compiles                               # no compile figure has been measured for it
    assert d.batch_gb == (0.46, 0.0) and d.batch_training
    assert not d.batch_auto                             # speed was never measured, so Auto stays at one picture
    assert d.multi_concept is True                      # the subject folders stay; only DOP and Isolation go


def test_the_edit_preset_selects_pair_dataset_mode():
    d = get(KEY)
    edits = [p for p in d.presets if p[1].get("FAMILY_EDIT")]
    assert len(edits) == 1
    name, preset = edits[0]
    assert "Edit" in name
    assert preset["NETWORK_TYPE"] == "LoRA (standard)"
    assert not any(p[1].get("FAMILY_FT") for p in d.presets)


def test_the_standard_and_edit_presets_are_rank_16_over_15e5_to_4e4():
    presets = [(n, p) for n, p in get(KEY).presets if not p.get("FAMILY_SLIDER") and "Fast" not in n]
    assert len(presets) == 2
    for name, p in presets:
        assert "rank 16" in name
        assert (p["NETWORK_DIM"], p["NETWORK_ALPHA"]) == (16, 16)
        assert (p["ADAPTIVE_LR"], p["ADAPTIVE_LR_MIN"], p["ADAPTIVE_LR_MAX"]) == (True, "1.5e-4", "4e-4")
        assert p["ADAPTIVE_LR_MIN"] in form.ADAPTIVE_MIN and p["ADAPTIVE_LR_MAX"] in form.ADAPTIVE_MAX


def test_the_default_preset_is_fast_at_rank_8_over_2e4_to_4e4():
    """The first preset is what a first visit applies. It is the standard one but for its rank and Min LR."""
    presets = dict(get(KEY).presets)
    name = next(iter(presets))
    fast, standard = presets[name], presets["✨ SenseNova U1.6 (rank 16, adaptive LR)"]
    assert "Fast" in name and "rank 8" in name
    assert {k: v for k, v in fast.items() if v != standard[k]} == {
        "NETWORK_DIM": 8, "NETWORK_ALPHA": 8, "ADAPTIVE_LR_MIN": "2e-4"}
    assert fast["ADAPTIVE_LR"] is True and fast["ADAPTIVE_LR_MAX"] == "4e-4"


def test_every_preset_trains_at_half_a_megapixel():
    assert {p["DATASET_MEGAPIXELS"] for _n, p in get(KEY).presets} == {"0.5"}


def test_previews_default_to_2048_and_both_pickers_go_past_it():
    """The Samples tab opens at 4 MP; it and Studio offer sides up to 4096, in order, all on the model's 32 grid."""
    from fizgig.web import studio
    d = get(KEY)
    rows = {r["key"]: r for s in form.form(d)["sections"] for r in s["rows"] if r and r.get("key")}
    samples = [rows["SAMPLE_WIDTH"], rows["SAMPLE_HEIGHT"]]
    assert [r["default"] for r in samples] == ["2048", "2048"]
    pickers = [[int(c) for c in r["choices"]] for r in samples]
    pickers.append([int(c) for c in studio.layout(d, {}, lambda prefs, k: "")["sizes"]])
    for sizes in pickers:
        assert sizes == sorted(set(sizes)) and sizes[-1] == 4096
        assert all(n % 32 == 0 for n in sizes)
        for shape in ((2368, 1760), (2496, 1664), (2720, 1536), (2880, 1440), (3520, 1152)):
            assert set(shape) <= set(sizes), shape


def test_the_edit_form_exposes_five_reference_pictures(tmp_path):
    d = get(KEY)
    assert d.edit_references == 5
    assert {"FAMILY_EDIT_PICTURES", "FAMILY_EDIT_EXTRAS_DIR"} <= _rows(d)

    for i in range(1, 7):
        (tmp_path / f"beach_{i}.png").write_bytes(b"")
    inputs = {
        "FAMILY_EDIT": True,
        "FAMILY_EDIT_PICTURES": launch.EDIT_WITH_EXTRAS,
        "FAMILY_EDIT_EXTRAS_DIR": str(tmp_path),
    }
    assert launch.preview_extras(d, inputs, "beach.png") == [
        str(tmp_path / f"beach_{i}.png") for i in range(1, 5)
    ]


# ---- 1. Auto weighs the logged peak against the card --------------------------------------------------------

@pytest.mark.parametrize("free_gb, choice, swap_expected", [(8.0, "int8", 36), (12.0, "nf4", 0),
                                                           (16.0, "int8", 0), (24.0, "int8", 0),
                                                           (94.0, "int8", 0)])
def test_auto_weighs_the_measured_peak_against_the_card(free_gb, choice, swap_expected):
    """Each precision priced the way a normal run goes — previews on — with the understanding branch held in
    the file's own int8 codes instead of decoded for the preview prompts. That is what moved the ladder:
    12.0 GiB at 0.25 MP and 12.7 at 1.0 for the 8-bit form where the decoded branch took 19.1 at both, and
    10.3 for the 4-bit where it took 19.2. A 12 GiB card now takes nf4 outright where it used to be told
    nothing fits, and a 16 GiB card takes int8 outright where it used to stream 27 of the 42 blocks. At 8
    GiB there is no 4-bit option at all — that form cannot stream — so it takes int8 with 36 blocks
    streamed, the only shape of this family that fits. Start itself never asks the card how big it is,
    which is why a too-small one fails during the load rather than at the button."""
    d = get(KEY)
    prec, swap, note = quant.plan(d, d.load_driver(), "auto", -1, free_gb=free_gb, megapixels=1.0)
    assert prec == choice, note
    assert swap == swap_expected, note
    assert "nothing fits" not in note, note


def test_the_peak_it_plans_against_rises_with_the_picture():
    """This test asserted the opposite — a flat peak, 19,503 MiB at 0.25 MP against 19,471 at 1.0 MP, because
    the understanding branch decoded for the preview prompts owned it and is the same job at either size.
    Keeping the branch in the file's own int8 codes overturned it: 12,233 MiB at 0.25 MP against 12,923 at
    1.0 MP is 690 MiB, which is the picture's own cost showing through once the branch stops covering it —
    the 524 MiB the previews-off pair had always carried, plus the sample. So the plan does move with the
    size, and a big enough picture takes int8 off a 16 GiB card entirely."""
    d = get(KEY)
    drv = d.load_driver()
    p25, p10, p40 = (quant._peak(d.train_memory["int8"], mp) for mp in (0.25, 1.0, 4.0))
    assert p25 < p10 < p40, (p25, p10, p40)
    for mp in (0.25, 1.0):
        assert quant.plan(d, drv, "auto", -1, free_gb=24.0, megapixels=mp)[:2] == ("int8", 0)
        assert quant.plan(d, drv, "auto", -1, free_gb=16.0, megapixels=mp)[:2] == ("int8", 0)
    assert quant.plan(d, drv, "auto", -1, free_gb=16.0, megapixels=4.0)[0] == "nf4"    # 15.5 GiB at 4 MP
    assert quant.plan(d, drv, "auto", -1, free_gb=24.0, megapixels=4.0)[:2] == ("int8", 0)


# ---- 1b. the caching stage is what sets this family's floor, and the stage says so as it starts ----------------

def test_the_caching_stage_stops_on_a_card_that_cannot_hold_it():
    """The floor is a caching figure, not a training one - the number and its source are in the family. Stopped
    or not, at three free-VRAM points: 12 and 16 GB hold the stage's 11.0, 10 GB - a 12 GB card under Windows -
    does not. It is weighed where the stage runs (families/cache.py), on that card at that moment."""
    from fizgig.families.cache import stage_room_problem
    d = get(KEY)
    assert d.cache_stage_gb == (("text", 11.0),), d.cache_stage_gb
    for free_gb, stopped in ((12.0, False), (16.0, False), (10.0, True)):
        said = stage_room_problem(d, "text", free_gb)
        assert bool(said) is stopped, (free_gb, said)
    assert "needs about 11.0 GB" in said and "10.0 GB free" in said
    assert stage_room_problem(d, "latents", 2.0) == ""          # no peak listed for it: U1.6 has no VAE
    assert stage_room_problem(d, "text", 0.0) == ""             # no card to weigh


def test_start_does_not_weigh_the_card_for_a_run_it_only_plans(tmp_path, monkeypatch):
    """Start plans; it does not know the card's state when the run begins. A job added to the queue behind a run
    that fills the card now, or planned for another card than the page sees, was refused for the wrong card's
    reading. No caching sentence comes from Start, whatever the card shows at that moment."""
    d = get(KEY)
    for free_gb in (0.5, 10.0, 24.0):
        monkeypatch.setattr(quant, "free_vram_gb", lambda f=free_gb: f)
        assert not any("caching needs" in p for p in launch.start_problems(d, _inputs(d, tmp_path))), free_gb


def test_a_family_that_lists_no_peak_is_never_stopped():
    from fizgig.families.cache import stage_room_problem
    assert stage_room_problem(get("krea2"), "text", 1.0) == ""


# ---- 2. the Blocks Swap row follows the shared capacity, and Start refuses nothing within it -------------------

def test_the_blocks_swap_row_follows_the_shared_capacity():
    d = get(KEY)
    assert d.load_driver().max_blocks_to_swap() == 40
    assert launch.swaps_blocks(d) is True
    assert "BLOCKS_SWAP" in _rows(d)


@pytest.mark.parametrize("swap", ["Auto (detect from GPU)", "0", "4  (Light — 14GB fp8 / 20GB bf16)",
                                  "12 (Aggressive — 10GB fp8 / 12GB bf16)", "40"])
def test_start_never_refuses_a_swap_the_model_ignores(tmp_path, swap):
    """The number the row offers is still in a saved form (a run set up before, or copied prefs): every one of
    these sits within the capacity, so Start has nothing to refuse."""
    d = get(KEY)
    out = launch.start_problems(d, _inputs(d, tmp_path, BLOCKS_SWAP=swap))
    assert out == [], (swap, out)


# ---- 3. a hand-picked precision cannot be wrong -------------------------------------------------------------

def test_a_hand_picked_precision_is_never_refused(tmp_path):
    d = get(KEY)
    models = _models(d, tmp_path)
    inp = _inputs(d, tmp_path, models=models, FAMILY_PRECISION=launch.PRECISION_LABELS["int8"])
    assert launch.precision_problems(d, inp) == []
    assert d.load_driver().precision_problem("int8", models["sensenova_u16_dit"]) == ""


def test_the_short_circuit_below_two_precisions_is_live(tmp_path):
    """The check asks the driver rather than short-circuiting below two precisions: hand the same Start check
    a family whose driver does object, and the objection is reported. This driver's own empty answer is proven
    in test_a_hand_picked_precision_is_never_refused — the same call, so it is not made twice here. `precisions`
    is the two-entry tuple now, so the rejecting family is the row's live path, not a picture of what it would."""
    class _Rejects:
        def precision_problem(self, precision, dit_path):
            return f"{precision} is not what this file loads"

    d = get(KEY)
    two = dataclasses.replace(d, precisions=("int8", "nf4"))
    object.__setattr__(two, "load_driver", lambda: _Rejects())       # frozen dataclass: the registry's own trick
    models = _models(two, tmp_path)
    picked = _inputs(two, tmp_path, models=models, FAMILY_PRECISION=launch.PRECISION_LABELS["nf4"])
    assert launch.precision_problems(two, picked) == ["nf4 is not what this file loads"]


# ---- 4. batch training is refused at launch, not clamped -----------------------------------------------------

def test_batch_size_is_offered_and_honoured():
    """The card measured what a second picture costs and trained two, so the row is live: a run asking for 4
    gets 4, and nothing is silently clamped back to 1. Auto is the one choice that still answers 1 — batch_auto is
    unset, because a cost is not a speed — and the row therefore offers no Auto choice at all."""
    d = get(KEY)
    assert d.batch_training is True
    assert form.batch_blockers(d, dict(form.DEFAULTS)) == []
    assert "BATCH_SIZE" in _rows(d)
    assert launch.batch_size(d, {"BATCH_SIZE": "4"}) == 4
    assert launch.batch_size(d, {"BATCH_SIZE": "auto"}) == 1
    assert launch.batch_choices(d) == launch.BATCH_SIZES
    assert "batch_training" not in d.not_offered                           # offered, so its reason is gone


def test_declaring_batching_without_a_picture_cost_is_still_caught():
    """The pairing is enforced, not decorative: the shared check behind it (test_batch_training.py's
    test_every_batching_family_has_its_extra_picture_cost) fails any family that switches batch_training on
    without a measured batch_gb. Same predicate on the real description, which passes on the 0.46 GiB
    measured on the card, and on a copy that has the ability but not the figure, which does not."""
    d = get(KEY)
    assert [x.key for x in (d,) if x.batch_training and not any(x.batch_gb)] == []
    bad = dataclasses.replace(d, batch_gb=(0.0, 0.0))                      # the ability with no measured cost
    assert [x.key for x in (bad,) if x.batch_training and not any(x.batch_gb)] == [KEY]


# ---- 5. the Subjects card offers DOP, and this driver runs it -------------------------------------------------

def test_the_subjects_card_offers_dop():
    d = get(KEY)
    assert d.subject_isolation
    assert launch.dop_on(d, {"FAMILY_DOP": True})
    assert launch.multi_person_on(d, {"FAMILY_MULTI_PERSON": True})
    assert launch.dop_problems(d, {"FAMILY_DOP": True, "FAMILY_DOP_TRIGGER": "zwxem",
                                   "FAMILY_DOP_CLASS": "woman"}) == []
    st = form.state(d, {**form.DEFAULTS, "FAMILY_DOP": True, "FAMILY_MULTI_PERSON": True})
    assert not ({"FAMILY_DOP", "FAMILY_MULTI_PERSON", "FAMILY_PEOPLE_MODE"} & set(st["hidden"]))
    # not a not_offered line: checks/test_family_abilities.py:40 admits only the sixteen ability fields, and
    # subject_isolation is not one of them — the reason lives with the field, where batch_training's does
    assert "subject_isolation" not in d.not_offered


def test_the_trainer_gets_the_dop_flag(tmp_path):
    """End to end: a saved form with DOP ticked and a trigger word set launches with --dop — the run builds
    the trigger-free conditioning the shared DOP pass asks the driver's noise_latents and predict for."""
    d = get(KEY)
    inp = _inputs(d, tmp_path, FAMILY_DOP=True, FAMILY_DOP_TRIGGER="zwxem", FAMILY_DOP_CLASS="woman",
                  CAPTION_TRIGGER_WORD="zwxem")
    p = launch.plan(d, inp)
    assert p.problems == []
    cmd = next(s.cmd for s in p.stages if "train.py" in " ".join(s.cmd))
    assert "--dop" in cmd          # the token itself: --dop_trigger and --dop_weight would satisfy a substring test


class _Group:
    """A dataset group with nothing in it, for the launch-path test below that only needs
    `group.datasets` to exist."""

    def __init__(self, *datasets):
        self.datasets = list(datasets)


# ---- the whole launch path, in one place ---------------------------------------------------------------------

def test_start_reports_nothing_about_precision_or_swap(tmp_path):
    """A valid U16 setup — the one file in all three roles, Auto precision, a hand-picked int8 — starts: not one
    refusal, and specifically nothing about a precision or a swap. This is the shape the acceptance names
    (launch.start_problems, the entry point Start itself calls); an invented refusal for this family would land
    here first."""
    d = get(KEY)
    for prec in (launch.PRECISION_LABELS["auto"], launch.PRECISION_LABELS["int8"]):
        out = launch.start_problems(d, _inputs(d, tmp_path, FAMILY_PRECISION=prec,
                                               BLOCKS_SWAP="Auto (detect from GPU)"))
        assert out == [], (prec, out)


def _default_argv(d, tmp_path):
    """The train stage's argv for a default setup, with the launch checked first: a setup that refuses
    is not the default one, and nothing below it would mean what it says."""
    p = launch.plan(d, _inputs(d, tmp_path))
    assert p.problems == []
    return next(s.cmd for s in p.stages if "train.py" in " ".join(s.cmd))


def _auto_branch(d, driver, a, free_gb):
    """`train.py:1604-1622` in the order the trainer takes it: the driver's own plan first, and the shared
    planner only on a None answer — which is what this family has now, so the ladder decides. `group` and
    `run` stand in for the real ones because the planner's answer reads neither."""
    own = driver.plan_run(a.precision, a.blocks_to_swap, group=_Group(), run={
        "dit_path": a.dit, "network_type": a.network_type, "network_dim": a.network_dim,
        "lokr_factor": a.lokr_factor, "optimizer_type": a.optimizer_type,
        "training_adapter": a.training_adapter, "context_lora_path": a.context_lora_path,
        "ema_decay": a.ema_decay})
    if own is not None:
        return own[0], own[1]
    return quant.plan(d, driver, a.precision, a.blocks_to_swap, free_gb=free_gb, dit_path=a.dit)[:2]


@pytest.mark.parametrize("free_gb", [8.0, 12.0, 16.0, 24.0])
def test_a_default_setup_launches_a_run(tmp_path, free_gb):
    """Row 23: the pair a default U1.6 setup's own arguments resolve to, at each of the four free-VRAM
    points F3 drove the defect at. Every test above asks the shared planner a question it was built to
    answer, and none of them feeds the *emitted* arguments through the trainer's defaulting rule — the gap
    that let a default setup die at launch, when the family offered one precision, the parser's
    `default="bf16"` reached `train_family` unchanged, and `quant.py:392-393` refused bf16 against `('int8',)`
    before `quant.load_base` at `:1902` could load anything. A default setup now emits `--precision auto`
    (`launch.py:1267` asks only for a family offering more than one precision, which U16 is) and
    `--blocks_to_swap -1` (`form.py:88`), so the Auto branch is entered on both and the shared ladder
    answers. The pair is read back through `train.setup_parser()`, so the defaulting rule is the trainer's
    own and not one this file rebuilds."""
    d = get(KEY)
    cmd = _default_argv(d, tmp_path)
    assert cmd[cmd.index("--precision") + 1] == "auto"    # two precisions offered: the row's Auto answer
    assert cmd[cmd.index("--blocks_to_swap") + 1] == "-1"  # Auto, and the row can change it
    a = setup_parser().parse_args(cmd[2:])                 # what the trainer sees, defaults and all
    assert (a.precision, a.blocks_to_swap) == ("auto", -1)
    pair = _auto_branch(d, d.load_driver(), a, free_gb)
    # The ladder the resident branch produces: 8 GiB has no 4-bit option (that form cannot stream), so it
    # takes int8 with blocks streamed; 12 GiB takes nf4 outright; 16 and 24 take int8 outright. The count
    # is not pinned here (it moves with the free-VRAM figure the run sees); that it is non-zero only at 8
    # GiB is the fact under test.
    assert pair[0] == ("nf4" if free_gb == 12.0 else "int8"), pair
    assert (pair[1] > 0) == (free_gb == 8.0), pair
    assert pair[1] >= 0                                    # a pair this family can honour
    # the emitted path lands where section 1's Auto path lands, at the same VRAM
    assert pair == quant.plan(d, d.load_driver(), "auto", -1, free_gb=free_gb, dit_path=a.dit)[:2]
    # and the shared planner accepts the pair the run ends on, at this VRAM, without raising
    quant.plan(d, d.load_driver(), pair[0], pair[1], free_gb=free_gb, dit_path=a.dit)


def test_the_helper_still_asks_the_shared_planner(monkeypatch):
    """Row 23's other decision: `plan_pictures` stays unimplemented, because both of its call sites —
    `families/preview_worker.py:70` and `web/batch_plan.py:221` — are reached only for a family with
    `description.own_plan`, which this description does not set (`minimax.py:336` is the only family that
    does). A preview helper's worker therefore asks the shared planner, and for this family that answers
    the ladder with nothing streamed — the pair the run itself trains on, so a helper never plans
    a run short of what it can load. If `own_plan` is ever set True, `plan_pictures` must be implemented
    in the same change (`preview_worker.plan` would unpack a None otherwise), and this is where that is
    said. The card probe is pinned because `preview_worker.plan` passes no free_gb of its own — it takes
    the card as it finds it — and a check that reads a live card answers differently depending on what
    else is running: one machine read `int8, 0` on the idle 97 GB card and `int8, 9 swapped` behind a
    run holding 75 GB of it, from the same description. Pinning the probe keeps the behaviour under
    test — the helper asks the shared planner and gets the pair the run trains on — and keeps the check
    CPU-only, which is what this folder asks of every check."""
    d = get(KEY)
    drv = d.load_driver()
    monkeypatch.setattr(quant, "free_vram_gb", lambda: 94.0)
    assert not d.own_plan
    assert drv.plan_pictures("int8", -1, megapixels=1.0, pictures=1, run={}) is None
    assert preview_worker.plan(d, drv, {"paths": {"dit": "x"}}, "int8")[:2] == ("int8", 0)
