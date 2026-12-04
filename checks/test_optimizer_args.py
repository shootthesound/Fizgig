"""Optimizer Args and the optimizer picked (#429): each optimizer keeps its own args on the Training tab, and Start names
an argument the picked optimizer doesn't take instead of the run stopping as it starts."""
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from fizgig.training import optimizers as O  # noqa: E402

APP_JS = os.path.join(os.path.dirname(__file__), "..", "src", "fizgig", "web", "static", "app.js")


def test_every_optimizer_takes_its_own_defaults():
    loaded = "bitsandbytes" in sys.modules
    for name in O._ARG_SOURCES:
        assert O.args_problem(name, O.OWN_ARGS.get(name, "")) == "", name
        assert O.args_problem(name, "") == "", name
    assert loaded or "bitsandbytes" not in sys.modules     # read from source, never imported


def test_an_argument_it_doesnt_take_is_named():
    why = O.args_problem("prodigyplus", "d0=1e-5 momentum=0.95 nesterov=True")
    assert "momentum, nesterov are not settings of prodigyplus" in why and "use_orthograd" in why
    assert "weight_decay2 is not a setting of came" in O.args_problem("came", "weight_decay2=0.1")
    if importlib.util.find_spec("bitsandbytes"):                            # not installed on the CPU checks runner
        assert "weight_decay2 is not a setting of adamw8bit" in O.args_problem("adamw8bit", "weight_decay2=0.1")
    assert "name=value" in O.args_problem("adamw", "weight_decay")


def test_what_isnt_checked():
    assert O.args_problem("prodigyplus", O.MUON_DEFAULT_ARGS) == ""         # dropped by create_optimizer anyway
    assert O.args_problem("torch.optim.SGD", "anything=1") == ""             # a class Fizgig doesn't know
    assert O.args_problem("automagic4", "polarity_history=5 max_lr=1e-4") == ""   # v4 hands what it doesn't take to v3


def test_start_refuses_it_and_a_fine_tune_is_left_alone():
    src = open(os.path.join(os.path.dirname(O.__file__), "..", "families", "launch.py"), encoding="utf-8").read()
    i = src.index("def start_problems(desc, inputs):")
    body = src[i:src.index("\ndef ", i + 10)]
    assert "args_problem(_s(v.get(\"OPTIMIZER_TYPE\")), _s(v.get(\"OPTIMIZER_ARGS\")))" in body
    assert "if not ft_on(desc, v):" in body


def _picked_block():
    js = open(APP_JS, encoding="utf-8").read()
    a = js.index("const OPT_ARGS = {")
    b = js.index("\n}\n", js.index("function optimizerPicked(prev, opt) {")) + 3
    return js[a:b]


@pytest.mark.skipif(shutil.which("node") is None, reason="node isn't installed")
def test_each_optimizer_gets_its_own_args_back():
    script = _picked_block() + """
const S = {values: {OPTIMIZER_TYPE: "adamw8bit", OPTIMIZER_ARGS: "betas=0.9,0.99", LEARNING_RATE: "2e-4"}};
const syncInputs = () => {};
const out = [];
const pick = (opt) => { const prev = S.values.OPTIMIZER_TYPE; S.values.OPTIMIZER_TYPE = opt; optimizerPicked(prev, opt);
  out.push([opt, S.values.OPTIMIZER_ARGS, S.values.LEARNING_RATE]); };
pick("prodigyplus");                                   // first time: its own defaults
S.values.LEARNING_RATE = "1.0";                        // as the form locks it
S.values.OPTIMIZER_ARGS = "d0=1e-4 use_orthograd=True eps=None";   // typed by hand
pick("adamw8bit");                                     // back: its own args, and its rate
pick("prodigyplus");                                   // back again: what was typed for it
pick("came");                                          // never used: none
console.log(JSON.stringify(out));
"""
    res = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, res.stderr
    out = json.loads(res.stdout.strip().splitlines()[-1])
    own = re.search(r'prodigyplus: "([^"]*)"', _picked_block()).group(1)
    assert out[0] == ["prodigyplus", own, "2e-4"]
    assert out[1] == ["adamw8bit", "betas=0.9,0.99", "2e-4"]
    assert out[2] == ["prodigyplus", "d0=1e-4 use_orthograd=True eps=None", "2e-4"]
    assert out[3] == ["came", "", "2e-4"]
    assert own == O.PRODIGY_PLUS_DEFAULT_ARGS
