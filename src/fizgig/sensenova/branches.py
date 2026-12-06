# This file is derived from ComfyUI (https://github.com/comfyanonymous/ComfyUI), Copyright (C) comfyanonymous and
# the ComfyUI contributors, which is licensed under the GNU General Public License v3.0. This file therefore stays
# under GPL-3.0 and is not covered by Fizgig's Apache-2.0 licence. See docs/THIRD_PARTY_NOTICES.md (ComfyUI).
"""SenseNova U1.6 name rules — the single owner of the MoT branch split and the three name maps.

U1.6 is one 42-layer transformer carrying two experts per layer: a plain one the text side runs
(``language_model.*``, ``vision_model.*``, ``embed_tokens``, ``lm_head``) and a ``_mot_gen`` one
that is the DiT. Which half a key belongs to decides what a LoRA can bind, and the two experts
are the same shape — plain ``layers.0.self_attn.q_proj`` and ``…_mot_gen`` are both (4096, 4096)
— so binding the wrong one is silent: the run finishes, every step succeeds, the picture is wrong.
That is why these rules have exactly one owner and nothing re-states them elsewhere: the DiT loader,
the text-encoder loader and ``checks/test_sensenova_branch_split.py`` import from here, and two
copies of a name mapping drift with nothing to detect it.

The predicate is the reference's own, verbatim — ``comfy/checkpoint_convert.py:4-17`` at ComfyUI
``84cae5763`` — including the *negative substring* test ``"_mot_gen" not in name``. Two ways
to get it wrong, both silent:

* ``endswith("_mot_gen")`` instead of the substring test, which disagrees with the reference on
  every key where the marker is not the last segment;
* narrowing ``language_model.`` to ``language_model.model.layers.``, which drops
  ``language_model.model.norm_mot_gen.weight`` — the DiT's final norm. It is not a constant (it
  loads at mean 0.1145), so a strict load fails loudly and a non-strict one runs the model with a
  wrong norm and produces different pictures with nothing to indicate why.

Over the released file the rule splits the 2296 raw tensors 1151 generation / 1145 understanding.

All three maps take the RAW vendor name and only that: the published file wears no
``model.diffusion_model.`` prefix, and the reference strips it once in ``convert_checkpoint`` for
a file that is entirely prefixed by it. Feed an already-converted name to these maps and it is
mapped twice. Callers pass what ``keys()`` gave them.

Nothing here reads a checkpoint and nothing here imports torch: every rule is a pure function of a
name, which is what lets the DiT loader, the text-encoder loader and the checks share one copy. What a
weight's quantisation means once its name is known is the loader's business (``sensenova/loader.py``),
and this module deliberately does not reach into a file.
"""


def key_branch(name: str) -> str:
    """The branch a raw checkpoint name belongs to: "understanding" for the text side,
    "generation" for the DiT.

    A name under none of the prefixes comes out generation-side, which is what the reference does
    with it — everything not claimed by the text predicate is written to the
    ``model.diffusion_model.`` target (``checkpoint_convert.py:12``)."""
    if name.startswith("vision_model.") or (name.startswith("language_model.") and "_mot_gen" not in name):
        return "understanding"
    return "generation"


def dit_name(name: str) -> str:
    """A generation-side raw name -> the name the DiT holds it under (``checkpoint_convert.py:13-14``).

    Strip ``language_model.model.`` or ``fm_modules.``, rename ``vision_model_mot_gen.embeddings.``
    to ``patch_embed.`` and ``fm_head.`` to ``head.``, and drop every ``_mot_gen``. The result is
    relative to the DiT — the caller supplies whatever prefix its own module tree wants."""
    name = name.removeprefix("language_model.model.").removeprefix("fm_modules.")
    return (name.replace("vision_model_mot_gen.embeddings.", "patch_embed.")
                .replace("fm_head.", "head.")
                .replace("_mot_gen", ""))


def text_encoder_name(name: str) -> str:
    """An understanding-side raw name -> the name the driver's in-memory text encoder binds it
    under (``checkpoint_convert.py:9-10``): ``text_encoders.`` plus the raw name, with the first
    ``vision_model.embeddings.`` folded to ``vision_model.``.

    No ``vision_tower`` rename — neither this model nor the reference's handling of it has one."""
    return "text_encoders." + name.replace("vision_model.embeddings.", "vision_model.", 1)
