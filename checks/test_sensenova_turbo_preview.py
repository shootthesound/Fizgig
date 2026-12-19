"""The vendor's 8-step adapter on the resident int8 build is on the card when the render starts.

The trainer parks a preview speed LoRA on the host between preview rounds and re-homes it before
rendering, taking the device from the DiT's first parameter. U1.6's block weights are ConvRot
buffers, so on the int8 build the first thing the parameter list holds is the parked adapter
itself, on the host: the render runs on the card, the adapter never moves, and the first preview
of every epoch dies in ``F.linear`` with the adapter still on the host (measured on the published
file with the vendor's adapter loaded — first parameter ``cpu``, render ``cuda:0``, epoch 0, step
0). The driver now homes the adapter on the device it renders on, from its own ``_compute_device``.
"""
import torch
from torch import nn

from simgpu import on_card, simulated_gpu
from fizgig.families import quant, train
from fizgig.families.lora import LoRALinear
from fizgig.families.registry import get
from fizgig.families.train import SPEED

IN, OUT, RANK = 8, 8, 4


class ResidentInt8(nn.Module):
    """A block Linear as the int8 build holds it: the codes and their per-row scale in buffers, no parameter."""

    def __init__(self, in_features=IN, out_features=OUT):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.register_buffer("qdata", torch.zeros(out_features, in_features, dtype=torch.int8), persistent=False)
        self.register_buffer("wscale", torch.zeros(out_features, 1, dtype=torch.float32), persistent=False)

    def forward(self, x):
        return torch.nn.functional.linear(x.to(torch.bfloat16), (self.qdata.float() * self.wscale).to(torch.bfloat16))


def dit_with_parked_turbo():
    """Block 0's q_proj carrying the Turbo adapter parked on the host, with a dense part behind it.

    The two things that make the run's shape: the codes are on the card as buffers and the patch
    embed is on the card as a parameter, so the parameter list leads with the adapter on the host.
    """
    dit = nn.Module()
    dit.q_proj = LoRALinear(ResidentInt8().to("cuda:0"))
    dit.q_proj.add(SPEED, RANK, alpha=RANK, trainable=False)
    dit.patch_embed = nn.Linear(3, IN).to("cuda:0")
    dit.q_proj.adapters[SPEED].to("cpu")
    return dit


def test_the_parked_adapter_leads_the_parameter_list_from_the_host():
    with simulated_gpu():
        dit = dit_with_parked_turbo()
        assert next(iter(dit.parameters())).device.type == "cpu"
        assert next(iter(dit.patch_embed.parameters())).device.type == "cuda"


def test_the_driver_homes_the_parked_adapter_on_the_render_device():
    with simulated_gpu():
        dit = dit_with_parked_turbo()
        get("sensenova_u16").load_driver()._home_speed_lora(dit, torch.device("cuda:0"))
        assert {p.device.type for p in dit.q_proj.adapters[SPEED].parameters()} == {"cuda"}


def test_generate_homes_the_adapter_before_the_first_forward():
    with simulated_gpu():
        dit = dit_with_parked_turbo()
        seen = []

        def forward(xt, timesteps, **cond):
            seen.append(next(iter(dit.q_proj.adapters[SPEED].parameters())).device.type)
            return torch.zeros_like(xt)

        dit.forward = forward
        out = get("sensenova_u16").load_driver().generate(dit, {}, 32, 32, steps=1, seed=0)
        assert seen == ["cuda"]
        assert out.device.type == "cuda"


def test_a_run_with_no_speed_adapter_is_left_alone():
    with simulated_gpu():
        dit = nn.Module()
        dit.q_proj = LoRALinear(ResidentInt8().to("cuda:0"))
        dit.q_proj.add("epoch_lora", RANK, alpha=RANK, trainable=True)
        before = {p.device.type for p in dit.parameters()}
        get("sensenova_u16").load_driver()._home_speed_lora(dit, torch.device("cuda:0"))
        assert {p.device.type for p in dit.parameters()} == before


def test_a_small_card_parks_the_diT_and_the_codes_move_with_it(monkeypatch):
    """Cards under 20 GB park the training DiT on the host for the VAE decode (#123). U1.6's codes are registered
    buffers with no parameter behind them, so the park has to take them and the next forward has to find them back
    on the card — nothing in the parameter list shows either move."""
    monkeypatch.setenv("FIZGIG_SIM_VRAM_GB", "16")
    monkeypatch.delenv("FIZGIG_PREVIEW_LOWMEM", raising=False)
    with simulated_gpu(card_gb=16.0):
        assert train._small_card_previews() is True
        dit = nn.Module()
        dit.q_proj = LoRALinear(ResidentInt8())
        codes = lambda: [on_card(dit.q_proj.base.qdata), on_card(dit.q_proj.base.wscale)]   # re-read: a move replaces the buffer
        quant.move(dit, "cuda")
        assert codes() == [True, True]
        quant.move(dit, "cpu")                                        # the park for the decode
        assert codes() == [False, False]
        quant.move(dit, "cuda")                                       # back for the next forward
        assert codes() == [True, True]
        x = torch.zeros(1, IN, dtype=torch.bfloat16, device="cuda")   # the input arrives on the card, as a render's does
        assert dit.q_proj(x).device.type == "cuda"
