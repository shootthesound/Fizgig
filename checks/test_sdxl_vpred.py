"""SDXL V-Pred checkpoints (NoobAI V-Pred): the prediction type is read from the file, the training target and the
zero-terminal-SNR schedule follow it, the sampler is Euler there, and an epsilon checkpoint is left as it was."""
import json
import struct

import pytest
import torch

from fizgig.families.registry import get
from fizgig.sdxl import driver as sdxl

EPS, V, V_ZSNR = (False, False), (True, False), (True, True)


def _file(path, *markers, meta=None):
    head = {"model.diffusion_model.x": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}
    head.update({m: {"dtype": "F32", "shape": [0], "data_offsets": [4, 4]} for m in markers})
    if meta:
        head["__metadata__"] = meta
    raw = json.dumps(head).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0" * 4)
    return str(path)


def _driver(prediction=None, file=EPS):
    d = get("sdxl").load_driver()
    d.set_options({} if prediction is None else {"prediction": prediction})
    d._file_prediction = file
    return d


def test_the_checkpoint_says_what_it_predicts(tmp_path):
    read = lambda *a, **k: sdxl.read_prediction(_file(tmp_path / "m.safetensors", *a, **k))[0]
    assert read() == EPS
    assert read("v_pred") == V
    assert read("v_pred", "ztsnr") == V_ZSNR                       # NoobAI V-Pred 1.0
    assert read(meta={"modelspec.prediction_type": "v"}) == V      # sd-scripts
    assert read(meta={"modelspec.prediction_type": "epsilon"}) == EPS
    assert read("ztsnr") == EPS                                    # epsilon can't have it: nothing to predict there
    assert sdxl.read_prediction(str(tmp_path / "none.safetensors"))[0] == EPS


def test_the_setting_overrides_the_file():
    assert _driver(file=V_ZSNR)._prediction() == V_ZSNR
    assert _driver("auto", V_ZSNR)._prediction() == V_ZSNR
    assert _driver("epsilon", V_ZSNR)._prediction() == EPS
    assert _driver("v", EPS)._prediction() == V
    assert _driver("v_zsnr", EPS)._prediction() == V_ZSNR
    with pytest.raises(ValueError):
        _driver("v_prediction")._prediction()
    opt = next(o for o in get("sdxl").options if o.key == "SDXL_PREDICTION")
    to_trainer = lambda lab: [t for t in opt.resolve(lab) if not t.startswith("aux:")]
    assert to_trainer(opt.choice_labels()[0]) == []                # Auto sends the trainer nothing
    sent = [t.partition("=")[2] for lab in opt.choice_labels()[1:] for t in to_trainer(lab)]
    assert sorted(sent) == sorted(sdxl.PREDICTIONS)


def test_load_dit_reads_it_and_a_second_checkpoint_replaces_it(tmp_path, monkeypatch):
    class Unet:
        to = eval = lambda self, *a: self
        requires_grad_ = lambda self, on: self
    monkeypatch.setattr(sdxl, "single_file_cache_first", lambda *a, **k: Unet())
    d = get("sdxl").load_driver()
    d.load_dit(_file(tmp_path / "v.safetensors", "v_pred", "ztsnr"), "cpu")
    assert d._prediction() == V_ZSNR and float(d._alphas("cpu")[-1]) == 0
    d.load_dit(_file(tmp_path / "e.safetensors"), "cpu")
    assert d._prediction() == EPS and float(d._alphas("cpu")[-1]) > 0       # the kept schedule isn't reused


@pytest.mark.parametrize("prediction", ["epsilon", "v", "v_zsnr"])
def test_training_and_sampling_use_one_schedule(prediction):
    d = _driver(prediction)
    ours, theirs = d._alphas("cpu"), d._scheduler("euler").alphas_cumprod
    assert torch.allclose(ours, theirs, rtol=1e-3, atol=1e-6)
    assert (float(ours[-1]) == 0) == (prediction == "v_zsnr")


def test_the_sampler():
    name = lambda *a: type(_driver(*a)._scheduler()).__name__
    assert name("epsilon") == name("v") == "DPMSolverMultistepScheduler"
    assert name("v_zsnr") == "EulerDiscreteScheduler"
    sch = _driver("v_zsnr")._scheduler()
    sch.set_timesteps(30)
    assert int(sch.timesteps[0]) == 999 and float(sch.sigmas[0]) > 4000     # starts from pure noise


def test_the_previews_list_names_the_sampler_used(tmp_path):
    s = get("sdxl").default_sampling()
    v, e = _file(tmp_path / "v.safetensors", "v_pred", "ztsnr"), _file(tmp_path / "e.safetensors")
    assert _driver().preview_sampler(s, v)[0] == "euler"           # before anything is loaded
    assert _driver().preview_sampler(s, e) == (s.sampler, s.scheduler)
    assert _driver("epsilon").preview_sampler(s, v) == (s.sampler, s.scheduler)


class _Perfect:
    """A UNet that knows the clean picture: from the noised input and its timestep alone it returns the exact
    epsilon or v. A perfect model has no loss in training and samples back the picture it knows."""

    def __init__(self, x0, prediction):
        self.x0, (self.v, _z) = x0, sdxl.PREDICTIONS[prediction]
        self.a = _driver(prediction)._scheduler("euler").alphas_cumprod

    def parameters(self):
        yield self.x0

    def __call__(self, x, t, **_):
        t = torch.as_tensor(t, dtype=torch.float32).reshape(-1)
        a = self.a[t.round().long()].view(-1, 1, 1, 1).float()
        noise = (x.float() - a.sqrt() * self.x0) / (1 - a).sqrt()
        return ((a.sqrt() * noise - (1 - a).sqrt() * self.x0) if self.v else noise,)


COND = {"hidden_states": torch.zeros(77, 2048), "pooled": torch.zeros(1280)}


@pytest.mark.parametrize("prediction", ["epsilon", "v", "v_zsnr"])
def test_a_perfect_model_has_no_loss_and_samples_its_picture(prediction, monkeypatch):
    monkeypatch.setattr(sdxl, "DTYPE", torch.float32)              # bf16 rounding would hide what is being checked
    x0 = torch.randn(1, 4, 8, 8, generator=torch.Generator().manual_seed(1))
    d, unet = _driver(prediction), _Perfect(x0, prediction)
    g = torch.Generator().manual_seed(2)
    # epsilon can't be told from the input at the cleanest steps (float32), v can: t >= 0.05 for both
    assert max(float(d.training_loss(unet, x0, COND, g, min_t=0.05)[0]) for _ in range(20)) < 1e-4
    assert float(d.training_loss_batch(unet, x0.repeat(3, 1, 1, 1), COND, g, min_t=0.05)[0]) < 1e-4
    out = d.generate(unet, COND, 64, 64, steps=20, seed=3)
    assert torch.allclose(out, x0, atol=0.05), float((out - x0).abs().max())


def test_the_last_step_trains_on_pure_noise_and_asks_for_the_picture():
    d = _driver("v_zsnr")
    x0 = torch.randn(1, 4, 8, 8)
    st = d.noise_latents(x0, torch.Generator().manual_seed(0), min_t=1.0, max_t=1.0)
    assert st["t"] == 999 and torch.equal(st["xt"], st["noise"])
    assert torch.allclose(d.map_target(x0, st), -x0)


def test_min_snr_stays_finite_at_zero_snr():
    d = _driver()
    d.set_options({"prediction": "v_zsnr", "min_snr": "5"})
    x0 = torch.randn(1, 4, 8, 8)
    unet = lambda x, t, **_: (torch.zeros_like(x),)
    loss, _ = d.training_loss(unet, x0, COND, torch.Generator().manual_seed(0), min_t=1.0, max_t=1.0)
    assert torch.isfinite(loss)


def test_the_saved_lora_says_what_it_was_trained_as():
    assert _driver("v_zsnr").run_metadata() == {"modelspec.prediction_type": "v", "ss_zero_terminal_snr": "True"}
    assert _driver().run_metadata() == {"modelspec.prediction_type": "epsilon", "ss_zero_terminal_snr": "False"}


@pytest.mark.parametrize("prediction", ["epsilon", "v", "v_zsnr"])
def test_a_fine_tune_of_an_unmarked_merge_loads_as_it_was_trained(prediction, tmp_path):
    """Prediction Type set by hand on a merge with no markers: the fine-tune's own save says it in the metadata."""
    from types import SimpleNamespace as NS

    from fizgig.families import ft
    from fizgig.families.train import _FineTune
    src, out = _file(tmp_path / "merge.safetensors"), str(tmp_path / "out.safetensors")
    run = _FineTune.__new__(_FineTune)
    run.desc, run.driver, run.src, run.epochs_done = get("sdxl"), _driver(prediction), src, 0
    run.sched = NS(window_at=lambda epoch: 0, n_windows=1)
    run.be = NS(save=lambda path, meta: ft.save_checkpoint({"model.diffusion_model.x": torch.ones(1)}, src, path, meta))
    run.save(out, 1)
    assert sdxl.read_prediction(src)[0] == EPS
    assert sdxl.read_prediction(out)[0] == sdxl.PREDICTIONS[prediction]


def test_a_fine_tune_keeps_the_markers(tmp_path):
    """The markers are empty tensors: a V-Pred fine-tune without them would load as epsilon everywhere."""
    from fizgig.families import ft
    src, out = _file(tmp_path / "v.safetensors", "v_pred", "ztsnr"), str(tmp_path / "out.safetensors")
    ft.save_checkpoint({"model.diffusion_model.x": torch.ones(1)}, src, out, {"k": "v"})
    assert sdxl.read_prediction(out)[0] == V_ZSNR


# ---- the empty prompt: zeros for epsilon (SDXL base), encoded for V-Pred (zeros give NoobAI V-Pred streaks) ----------
class _Clip:
    def __init__(self, width):
        self.width = width

    def __call__(self, ids, output_hidden_states=True):
        from types import SimpleNamespace
        h = ids.float()[..., None].expand(-1, -1, self.width) + 1
        return SimpleNamespace(hidden_states=[h, h, h], text_embeds=torch.ones(1, 1280))


def _encoders(encode_empty):
    from types import SimpleNamespace

    class Tok:
        bos_token_id, eos_token_id, pad_token_id = 1, 2, 0
        __call__ = lambda self, cap, **k: SimpleNamespace(input_ids=[5] * len(cap.split()))
    te = sdxl._TextEncoders.__new__(sdxl._TextEncoders)
    te.tok1, te.tok2, te.te1, te.te2 = Tok(), Tok(), _Clip(768), _Clip(1280)
    te.device, te.encode_empty = "cpu", encode_empty
    return te


def test_an_empty_prompt_is_encoded_only_when_asked():
    for cap in ("", "  \n"):
        z, e = _encoders(False).encode([cap])[0], _encoders(True).encode([cap])[0]
        assert not z["hidden_states"].any() and not z["pooled"].any()
        assert e["hidden_states"].any() and e["pooled"].any()
        assert {k: (v.shape, v.dtype) for k, v in z.items()} == {k: (v.shape, v.dtype) for k, v in e.items()}
    a, b = (_encoders(on).encode(["a red fox"])[0] for on in (False, True))
    assert all(torch.equal(a[k], b[k]) for k in a)                 # a real prompt is the same either way


def test_the_model_decides_not_the_text_encoders_file(tmp_path, monkeypatch):
    asked = []
    monkeypatch.setattr(sdxl, "_TextEncoders", lambda path, device, encode_empty=False: asked.append(encode_empty))
    v, e = _file(tmp_path / "v.safetensors", "v_pred", "ztsnr"), _file(tmp_path / "e.safetensors")

    def on(te, checkpoint=None, prediction=None, aux=None):
        d = _driver(prediction, file=None)
        if checkpoint:
            d.set_checkpoint(checkpoint)
        if aux is not None:
            assert d.cache_stage("text", [], None, "cpu", aux) is False      # the shared caching still runs
        d.load_text_encoder(te, "cpu")
        return asked.pop()
    assert on(v) and not on(e)                                     # one file for everything
    assert on(e, checkpoint=v) and not on(v, checkpoint=e)         # the text encoders from another checkpoint
    assert on(e, prediction="v_zsnr") and on(e, prediction="v") and not on(v, prediction="epsilon")
    assert on(e, aux={"checkpoint": v}) and not on(v, aux={"checkpoint": e})
    assert on(e, aux={"prediction": "v_zsnr"}) and not on(v, aux={"prediction": "epsilon"})
    assert on(v, aux={}) and not on(e, aux={})


def test_studio_keeps_the_two_kinds_of_empty_prompt_apart():
    assert _driver(file=EPS).text_cache_key() == () != _driver(file=V_ZSNR).text_cache_key()


def test_the_cache_stage_is_told_what_the_model_predicts(tmp_path):
    from fizgig.families import launch
    desc, ck = get("sdxl"), _file(tmp_path / "v.safetensors", "v_pred")
    opt = next(o for o in desc.options if o.key == "SDXL_PREDICTION")

    def aux(label):
        cmd = launch.cache_command(desc, {"python": "py", "repo_dir": "r", "DATASET_CONFIG": "d.toml", "models": {
            "sdxl_checkpoint": ck, "sdxl_text_encoder": "te.safetensors"}, "FAMILY_OPTIONS": {opt.key: label}}, "text")
        assert cmd[cmd.index("--model") + 1] == "te.safetensors"
        return [cmd[i + 1] for i, t in enumerate(cmd) if t == "--aux"]
    # the text encoders inside the checkpoint: the file says it, and no path of this computer's goes in the command
    # (web/helpers.py sends a helper the whole cache when one does)
    cmd = launch.cache_command(desc, {"python": "py", "repo_dir": "r", "DATASET_CONFIG": "d.toml",
                                      "models": {"sdxl_checkpoint": ck}}, "text")
    assert cmd[cmd.index("--model") + 1] == ck and "--aux" not in cmd
    said = f"checkpoint={ck}"
    assert [aux(lab) for lab in opt.choice_labels()] == [[said], ["prediction=epsilon", said],
                                                         ["prediction=v_zsnr", said], ["prediction=v", said]]
