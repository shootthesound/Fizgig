"""One non-finite loss must leave the running average, not turn it to nan for the rest of the run (seen on an H3
run: nan at step 968 of 2000, avr_loss=nan in every later line though the weights stayed finite). A run where every
loss is non-finite still reads nan: that one has really gone wrong."""
import inspect
import math

from fizgig.families import train
from fizgig.training.train_utils import LossRecorder


def test_a_nan_loss_leaves_the_average():
    r = LossRecorder()
    r.add(epoch=0, step=0, loss=0.5)
    r.add(epoch=0, step=1, loss=float("nan"))
    r.add(epoch=0, step=2, loss=0.3)
    assert math.isclose(r.moving_average, 0.4)


def test_the_slot_recovers_next_epoch():
    r = LossRecorder()
    for i, v in enumerate((0.5, float("inf"), 0.3)):
        r.add(epoch=0, step=i, loss=v)
    r.add(epoch=1, step=1, loss=0.7)
    assert math.isclose(r.moving_average, 0.5)
    r.add(epoch=2, step=1, loss=float("nan"))          # a live slot turning non-finite leaves again
    assert math.isclose(r.moving_average, 0.4)


def test_a_run_where_every_loss_is_non_finite_still_reads_nan():
    r = LossRecorder()
    for i in range(4):
        r.add(epoch=0, step=i, loss=float("nan"))
    assert math.isnan(r.moving_average)
    r = LossRecorder()                                  # good, then every slot goes bad: nan again, never 0
    for i in range(3):
        r.add(epoch=0, step=i, loss=0.4)
    for i in range(3):
        r.add(epoch=1, step=i, loss=float("-inf"))
    assert math.isnan(r.moving_average)


def test_an_untrained_run_reads_zero_and_skipped_steps_stay_out():
    r = LossRecorder()
    assert r.moving_average == 0.0
    r.add(epoch=0, step=0, loss=0.6)
    r.drop(step=1)
    assert math.isclose(r.moving_average, 0.6)


def test_the_trainer_says_so_when_a_loss_is_non_finite():
    assert "left out of avr_loss" in inspect.getsource(train)
