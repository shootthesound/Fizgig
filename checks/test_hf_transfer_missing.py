"""RunPod's stock PyTorch image exports HF_HUB_ENABLE_HF_TRANSFER=1 for the whole pod. Without the hf_transfer package
in Fizgig's own venv, huggingface_hub then refuses every small file ("Fast download using 'hf_transfer' is enabled ...
but 'hf_transfer' package is not available"), so a run stopped at its tokenizer (24 Dec 2026, a SenseNova run on an
RTX 4090 pod). Importing fizgig turns the option off when the package isn't there, and only then."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

SRC = str(Path(__file__).resolve().parents[1] / "src")

# hf_transfer absent / present whatever this machine has; no network: the download is refused before any request
PROBE = """
import importlib.util, os, sys
sys.path.insert(0, {src!r})
real = importlib.util.find_spec
have = {have!r}
importlib.util.find_spec = lambda name, *a, **k: (object() if have else None) if name == "hf_transfer" else real(name, *a, **k)
{first}
import fizgig
from huggingface_hub import constants
print(os.environ.get("HF_HUB_ENABLE_HF_TRANSFER"), constants.HF_HUB_ENABLE_HF_TRANSFER)
"""


def _run(value, have, first=""):
    env = {k: v for k, v in os.environ.items() if k != "HF_HUB_ENABLE_HF_TRANSFER"}
    if value is not None:
        env["HF_HUB_ENABLE_HF_TRANSFER"] = value
    r = subprocess.run([sys.executable, "-c", PROBE.format(src=SRC, have=have, first=first)], env=env,
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-1500:]
    return r.stdout.strip().splitlines()[-1]


@pytest.mark.parametrize("first", ["", "import huggingface_hub.constants"])
def test_the_option_is_off_without_the_package(first):
    assert _run("1", have=False, first=first) == "0 False"


def test_the_option_stays_on_with_the_package():
    assert _run("1", have=True) == "1 True"


@pytest.mark.parametrize("value", [None, "0"])
def test_a_machine_that_never_set_it_is_untouched(value):
    assert _run(value, have=False) == f"{value} False"
