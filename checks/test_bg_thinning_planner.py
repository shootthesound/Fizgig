"""Background kept on Windows: the Auto plan counts THINNING_WINDOWS_GB more when part of the background is left out
(the spare blocks a changing token count holds there), and nothing anywhere else."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from fizgig.families import quant  # noqa: E402

SRC = os.path.join(os.path.dirname(__file__), "..", "src", "fizgig", "families", "train.py")


def test_counted_only_on_windows_with_part_of_the_background():
    gb = quant.THINNING_WINDOWS_GB
    assert gb >= 1.0
    assert quant.thinning_extra_gb(0.25, "win32") == gb
    assert quant.thinning_extra_gb(0.5, "win32") == gb
    assert quant.thinning_extra_gb("0.25", "win32") == gb
    for kept in (1.0, 1, "1", 0.0, None, "auto"):          # all of it, or not a share: nothing
        assert quant.thinning_extra_gb(kept, "win32") == 0.0, kept
    assert quant.thinning_extra_gb(0.25, "linux") == 0.0
    assert quant.thinning_extra_gb(0.25, "darwin") == 0.0


def test_a_tight_card_swaps_more_with_it():
    from fizgig.families.registry import get

    class Driver:                                            # what plan() asks a driver
        def max_blocks_to_swap(self):
            return 26

        def precision_problem(self, *a, **k):
            return ""

    desc, drv = get("krea2"), Driver()
    plain = quant.plan(desc, drv, "int8", -1, free_gb=21.0)  # Krea 2 int8 at 1 MP just fits with no swap
    counted = quant.plan(desc, drv, "int8", -1, free_gb=21.0, adapter_gb=quant.thinning_extra_gb(0.25, "win32"))
    assert plain[:2] == ("int8", 0) and counted[0] == "int8" and counted[1] > 0


def test_the_trainer_adds_it_to_the_auto_plan():
    src = open(SRC, encoding="utf-8").read()
    i = src.index("adapter_gb = quant.adapter_extra_gb(driver, run_plan)")
    assert "adapter_gb += quant.thinning_extra_gb(bg_kept)" in src[i:i + 400]
    assert src.index("    bg_kept = 1.0\n") < i                     # resolved before the plan reads it
