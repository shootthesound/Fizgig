"""The AMD installers keep uv below 0.14 (#482). uv 0.14 refuses a wheel whose command names hold anything but letters,
numbers, ".", "-" and "_", and AMD's rocm-sdk-core (Linux and Windows) installs "amdclang++": every new AMD install
stopped there. The NVIDIA installer has no such wheel and takes the newest uv."""
import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name", ["install_fizgig_rocm.sh", "install_fizgig_rocm.bat"])
def test_uv_stays_below_014(name):
    lines = [ln.strip() for ln in (ROOT / name).read_text(encoding="utf-8").splitlines()]
    uv = [ln for ln in lines if re.match(r"python -m pip install\b.*[\s\"]uv\b", ln)]
    assert uv == ['python -m pip install --upgrade "uv<0.14"']       # quoted: "<" is a redirect in both shells
