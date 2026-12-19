"""Each preview shows the prompt it was made with: a round's prompts are recorded (with its start time) before its
pictures appear, so a Sample now after a prompt edit, sharing its epoch with the epoch's own previews, shows its own."""
import ast, datetime, json, logging, os, re, shutil, subprocess, sys
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from fizgig.web import server  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..", "src", "fizgig")
TRAIN = os.path.join(ROOT, "families", "train.py")
APP = os.path.join(ROOT, "web", "static", "app.js")


def _trainer_fn(name, dt=datetime):
    """One function from train.py (the module needs the full training stack to import)."""
    src = open(TRAIN, encoding="utf-8").read()
    node = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == name)
    ns = {"os": os, "json": json, "datetime": dt, "logger": logging.getLogger("t")}
    exec(compile(ast.Module([node], []), TRAIN, "exec"), ns)
    return ns[name]


def _pic(run, epoch, idx, ts):
    return f"{run}_e{epoch:06d}_{idx:02d}_{ts}_{1234 + idx}.png"


def test_sample_now_after_an_edit_shows_its_own_prompt(tmp_path):
    stamps = iter(["20261025115734", "20261025120120"])

    class _DT:
        @staticmethod
        def now():
            return datetime.datetime.strptime(next(stamps), "%Y%m%d%H%M%S")
    record_round = _trainer_fn("_record_round", type("m", (), {"datetime": _DT}))
    record_prompts = _trainer_fn("_record_prompts")
    d, run = str(tmp_path), "R"
    record_prompts(d, run, 40, ["old a", "old b"])                 # epoch 40's previews (before rounds existed)
    record_round(d, run, 41, ["old a", "old b"])                   # Sample now in epoch 41, before the edit
    record_round(d, run, 41, ["new a", "old b"])                   # the epoch's own previews, after it
    record_prompts(d, run, 41, ["new a", "old b"])
    rounds = server.round_prompts(d, run)
    assert [r[:2] for r in rounds] == [[41, "20261025115734"], [41, "20261025120120"]]
    assert server.picture_prompt(rounds, _pic(run, 41, 0, "20261025115734"), 41, 0) == "old a"
    assert server.picture_prompt(rounds, _pic(run, 41, 0, "20261025120120"), 41, 0) == "new a"
    assert server.picture_prompt(rounds, _pic(run, 41, 0, "20261025120121"), 41, 0) == "new a"
    assert server.picture_prompt(rounds, _pic(run, 40, 0, "20261025112345"), 40, 0) is None   # older: as before
    assert server.picture_prompt(rounds, _pic(run, 41, 5, "20261025120120"), 41, 5) is None
    assert server.epoch_prompts(d, run) == {"40": ["old a", "old b"], "41": ["new a", "old b"]}  # "rounds" ignored


def test_round_recorded_before_the_pictures_render():
    src = open(TRAIN, encoding="utf-8").read()
    body = src[src.index("    def _previews(epoch):"):src.index("    def _make_ckpt_previews(path):")]
    rec = body.index("_record_round(sample_dir, output_name, epoch, prompts)")
    for render in ("ckpt_previews.render(", "round.json.tmp", "local = _render_previews("):
        assert rec < body.index(render)


def test_samples_api_gives_each_picture_its_prompt(tmp_path):
    d, run = str(tmp_path), "R"
    json.dump({"41": ["new a"], "rounds": [[41, "20261025115734", ["old a"]], [41, "20261025120120", ["new a"]]]},
              open(os.path.join(d, f".prompts_{run}.json"), "w"))
    for ts in ("20261025115734", "20261025120120"):
        open(os.path.join(d, _pic(run, 41, 0, ts)), "wb").write(b"x")
    got = {}

    class H:
        _epoch_loras = staticmethod(server.Handler._epoch_loras)

        def json(self, data, code=200):
            got.update(data)
    server.Handler._samples(H(), d, run)
    by = {it["name"]: it.get("prompt") for it in got["items"]}
    assert by[_pic(run, 41, 0, "20261025115734")] == "old a" and by[_pic(run, 41, 0, "20261025120120")] == "new a"


def test_gallery_uses_the_pictures_prompt_and_redraws_when_records_land():
    src = open(APP, encoding="utf-8").read()
    fig = src[src.index("function previewFigure("):src.index("function withMode(")]
    assert "it.prompt != null ? it.prompt :" in fig and "own && own[it.idx]" in fig
    assert 'it.name + "@" + it.time + "@" + (it.prompt || "")' in src
    assert "JSON.stringify(g.epoch_prompts || {})" in src
    if not shutil.which("node"):
        pytest.skip("node not installed")
    js = ("const el=(t,a,...k)=>({t,a,k});const withMode=(f)=>f;const mediaFor=()=>null;const previewLabel=()=>'';const starButton=()=>null;\n"
          + fig + "\nconst cap=(f)=>f.k[1].k[1];"
          "console.log(JSON.stringify([cap(previewFigure({idx:0,epoch:41,prompt:'mine'},['run'],null,{'41':['ep']})).a.text,"
          "cap(previewFigure({idx:0,epoch:41},['run'],null,{'41':['ep']})).a.text,"
          "cap(previewFigure({idx:0,epoch:9},['run'],null,{'41':['ep']})).a.text]))")
    assert json.loads(subprocess.check_output(["node", "-e", js], text=True)) == ["mine", "ep", "run"]


def test_trigger_placeholder_takes_the_runs_trigger_word(tmp_path):
    """{trigger} in a Samples-tab prompt becomes the run's trigger word, so a queue of runs with different trigger
    words shares one set of prompts (#455). A prompt without it is unchanged."""
    from fizgig.families import form, launch
    from fizgig.families.registry import get as get_family
    from fizgig.families.sample_prompts import with_trigger
    assert with_trigger("{trigger}, a woman in a garden", "zwxem") == "zwxem, a woman in a garden"
    assert with_trigger("a photo of {TRIGGER} at dusk", "zwxem,") == "a photo of zwxem at dusk"
    assert with_trigger("zwxem, a woman", "other") == "zwxem, a woman"
    assert with_trigger("{trigger}, a woman", "") == "a woman" and with_trigger("{trigger}, a woman", "trigger_word") == "a woman"
    assert with_trigger("{trigger}", r"a\1b") == r"a\1b"                       # the word as typed, never a pattern

    class Plan:
        files, console, dirs = [], [], []
    desc = get_family("anima")
    for trig, want in (("zwxem", "zwxem, a woman\na woman\n"), ("ohwx", "ohwx, a woman\na woman\n")):
        v = {**form.DEFAULTS, "LORA_NAME": "mine", "SAMPLE_ENABLED": True, "SAMPLE_PROMPT": "{trigger}, a woman\na woman",
             "CAPTION_TRIGGER_WORD": trig}
        st = form.inputs(desc, v, models={}, python="python", repo_dir=".", image_folder=str(tmp_path),
                         cache_root=str(tmp_path / "c"), samples_dir=str(tmp_path / "s"))
        st.update(DATASET_CONFIG=str(tmp_path / "d.toml"), LORA_OUTPUT_DIR=str(tmp_path / "out"))
        plan = Plan()
        plan.files, plan.dirs = [], []
        launch.train_command(desc, st, plan)
        assert next(body for p, body in plan.files if p.endswith("_prompts.txt")) == want


def test_every_models_prompts_hint_names_the_placeholder():
    """A model with its own text for the Prompts box's hint says {trigger} too, after its own words (#455)."""
    from fizgig.families import form
    from fizgig.families.registry import training_families
    for desc in training_families():
        row = next((r for s in form.form(desc)["sections"] for r in s["rows"] if r and r.get("key") == "SAMPLE_PROMPT"), None)
        if row is None:
            continue
        own = " ".join(t for k, t in desc.samples_text if k == "banner")
        assert row["hint"].endswith(form.TRIGGER_HINT), desc.key
        assert not own or row["hint"].startswith(own), desc.key


def test_every_models_learning_rate_box_says_what_a_big_dataset_needs():
    """The Learning Rate box's hint (#461): the presets suit small sets, and a larger one wants a lower rate."""
    from fizgig.families import form
    from fizgig.families.registry import training_families
    for desc in training_families():
        row = next((r for s in form.form(desc)["sections"] for r in s["rows"] if r and r.get("key") == "LEARNING_RATE"), None)
        assert row is None or row["hint"] == form.LR_HINT, desc.key
    assert "under 100 images" in form.LR_HINT and "1e-5" in form.LR_HINT
