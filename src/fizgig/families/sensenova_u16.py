"""SenseNova U1.6 (8B MoT): SenseTime's unified multimodal image model, in the form ComfyUI loads.

A family description is DATA. This module must import in a process with no model and no torch, so it
holds facts only. Every line of the model's code — the vendored DiT, the branch predicate, the INT8
loader, the text side — lives in src/fizgig/sensenova/ (driver.py, model.py, sampling.py, text_model.py,
prompts.py), none of which is imported here.

What the model is, in the terms that shape this file: one `mot` (mixture-of-transformers) backbone that
does visual understanding and image generation out of a single checkpoint. The generation side of it —
the DiT this file describes — is 8.1669 B measured by building the module (42 × 192,946,432 +
63,121,600 = 8,166,871,744, exact), out of the 17.53 B the whole released file holds (17,532,854,464 —
the vendor README); the understanding branch is the other half of that,
and this family's text side is built from it. 42 layers, hidden 4096, 32 query heads and 8 key/value
heads at head_dim 128, three RoPE sections, and one 12288-wide swiglu MLP per branch — `mlp.*` on the
understanding side, `mlp_mot_gen.*` on the generation side. That two-way split is all
"mixture-of-transformers" names: no router, no gate over experts and no per-expert scale exists in the
released file (its full name census is `checks/sensenova_u16_dit_names.txt`), and the `gate_proj` is
swiglu's gate, not a mixture gate. Nor is anything folded: the block norms and the QK norms are their
own tensors in the file (`layers.N.input_layernorm_mot_gen.weight` and
`layers.N.self_attn.q_norm_mot_gen.weight`), and `model.py` builds each as a real `RMSNorm`
(`model.py:357-360`, `:412-413`). The names below are the post-conversion ones: the loader re-keys
every tensor through `branches.dit_name()`, which is ComfyUI's own conversion rule
(`convert_sensenova`, `comfy/checkpoint_convert.py:4-17` at ComfyUI 84cae5763) — strip
`language_model.model.`, drop the `_mot_gen` marker, `vision_model_mot_gen.embeddings.` →
`patch_embed.`, `fm_head.` → `head.` — so the port follows the released file rather than upstream's
naming. There is no VAE: U1.6 generates directly in pixel space, so
a "latent" is a 3-channel image with no spatial compression (latent_channels=3, spatial_factor=1,
image_channels=3) — ComfyUI's own entry for it says the same, at supported_models.py:1792-1808
(`latent_format = latent_formats.HiDreamO1Pixel`, shift 3.0, noise_scale 1.0).

Where the outside values come from — all read off the pinned ComfyUI reference (HEAD 84cae5763)
and the released workflow template, none assumed:
  * comfy/ldm/sensenova/{model,sampling,conditioning}.py and comfy/text_encoders/sensenova.py
  * comfy/lora.py model_lora_keys_unet, for how the vendor adapter's keys load
  * Comfy-Org/workflow_templates image_sensenova_u16_t2i.json, for the two sampling arms

Two things are deliberately absent, and the absence is the finding rather than an oversight:

  No timing figure. The card runs measured VRAM peaks at 0.25 and 1.0 MP and the cost of a second
  picture in a step; those went into `train_memory` and `batch_gb` below. `compile_memory` and
  `train_memory_nogc` stay unset — no compiled or all-blocks-off run was measured, and the planner
  would rather have no number than an assumed one.

  No licence text. `sensenova/SenseNova-U1.6-8B-MoT` is apache-2.0 and the Comfy-Org build inherits it;
  docs/SENSENOVA_U16.md is the only place that may say so, and no hint or `model_note` here carries any.
"""
from .description import FamilyDescription, LoRAFormat, ModelFile, SamplingSettings, SpeedLoRA
# No model code is imported here at all: checks/test_sensenova_import_torch_free.py keeps proving this
# description loads from a fresh interpreter with torch blocked at the import hook.

_VENDOR = "sensenova/SenseNova-U1.6-8B-MoT"     # the vendor repo: config, weights and tokenizer
_COMFY = "Comfy-Org/SenseNova-U1"               # Comfy-Org's build of it — the form this family loads
_TEMPLATE = "Comfy-Org/workflow_templates image_sensenova_u16_t2i.json"
_DIT = "checkpoints/sensenova_u1.6_8b_mot_int8_convrot.safetensors"
_ADAPTER = "loras/sensenova_u1.6_8b_mot_8step_lora_bf16.safetensors"

# What the model's own repos ship, and what this family does with each of it (CHECKLIST.md: "What the
# model's own repos ship is used" — every file is either used or accounted for here):
#
#   Comfy-Org/SenseNova-U1
#     checkpoints/sensenova_u1.6_8b_mot_int8_convrot.safetensors  17,628,895,236 B — the DiT row below.
#     checkpoints/sensenova_u1.6_8b_mot_bf16.safetensors           35,065,860,024 B — NOT offered, and
#       not as `alt_repo`/`alt_path` either: the port's loader reads the INT8 ConvRot build only and
#       refuses a bf16 file by name (driver.load_dit). A third download the app then rejects is
#       a worse silent-no than no download at all, so there is no alt row and no alt label.
#     loras/sensenova_u1.6_8b_mot_8step_lora_bf16.safetensors         814,855,596 B — the vendor's 8-step
#       adapter: the `speed_loras` entry below, and the file the second sampling arm loads. Its
#       numbers come off the released workflow (node 27 at strength 1, nodes 35 and 38 at 8 steps and
#       CFG 1), and its header is the measurement behind the LoRA naming further down — 882 tensors
#       over exactly 294 block Linears, rank 128, a 0-dim BF16 alpha of 8.0 on each, and nothing
#       outside those 294. Fetched with the family, like every other speed LoRA here.
#     README.md, .gitattributes — not model files.
#
#   sensenova/SenseNova-U1.6-8B-MoT
#     vocab.json, merges.txt, tokenizer_config.json, special_tokens_map.json, added_tokens.json — the
#       tokenizer, fetched through `helper_files` below. There is no tokenizer.json in the repo: the
#       reference hands these five to `Qwen2Tokenizer.from_pretrained`
#       (comfy/text_encoders/sensenova.py:83-86), which is what this family's loader does too.
#     model-0000{1..8}-of-00008.safetensors + model.safetensors.index.json — the same weights in the
#       upstream sharded form. NOT offered: the family takes Comfy-Org's single-file INT8 build, which
#       is what the driver's loader is written against, and 35 GB across eight shard files is a second
#       answer to a question this family already has one to.
#     config.json — the architecture facts recorded above (42 layers, hidden 4096, 32/8 heads at 128,
#       12288 swiglu MLP per branch, patch 16). Read here; vendored as constants into
#       src/fizgig/sensenova/.
#     LICENSE, README.md, README_CN.md — documentation; see docs/SENSENOVA_U16.md.
#
# One more file the released template names, recorded rather than offered: the prompt-enhancer text
# encoder `qwen3.5_9b_qwen_image_2.1_pe_t2i.int8_convrot.safetensors` (8.82 GB, Comfy-Org/Qwen-Image-2.1,
# the template's CLIPLoader at node 55). It is a `text_encoder_builds` candidate — indexing one
# needs a full SHA-256, a size and a measured cosine, none of which this box can produce — and not a
# second download for this family, since whether the driver's text loader accepts a PE build at all is
# not known here. Prompt enhancement itself is unmeasured.

def _preset(rank=16, lr=1e-4, adaptive=("1.5e-4", "4e-4"), epochs=30, mp="0.5", slider=False, edit=False):
    """The Training-tab preset's values, in the standard layer's keys — the shape moss_image.py:39 uses.

    Rank 16 with alpha matching, over the band 1.5e-4 to 4e-4: rank 32 over 5e-5 to 2e-4, the values this
    family shipped with in 9.9.9, learned too slowly. Fast, the default, is rank 8 over 2e-4 to 4e-4, as Krea 2's,
    Qwen's and Z-Image's fast presets are.

    On Muon with Adaptive LR, as every other picture family's preset is: the card run that reached
    likeness was 30 epochs (780 steps) at 0.25 MP, at rank 32 over the lower band. With Adaptive LR on the
    run starts at the band's geometric mean (about 2.4e-4) and the Learning Rate box is ignored; a slider
    run turns Adaptive LR off and trains at the box's 1e-4. Muon matches AdamW's step size, so the usual
    rates apply (`form.py:1426`). Thirty epochs saved every one is the house
    pattern, and every epoch is saved to pick from. The size is 0.5 MP,
    for more detail than that run's 0.25; the memory figures below were measured either side of it
    (12.0 GB on INT8 at 0.25 MP, 12.7 at 1.0 MP).
    """
    lo, hi = adaptive
    return {
        "NETWORK_DIM": rank, "NETWORK_ALPHA": rank, "NETWORK_TYPE": "LoRA (standard)", "LEARNING_RATE": lr,
        "MAX_TRAIN_EPOCHS": epochs, "SAVE_EVERY_N_EPOCHS": 1, "SEED": 42,
        "ADAPTIVE_LR": adaptive is not None, "ADAPTIVE_LR_MIN": lo, "ADAPTIVE_LR_MAX": hi,
        "OPTIMIZER_TYPE": "muon",
        # spelled out, not imported: training/optimizers.py loads torch and this description stays
        # torch-free (checks/test_sensenova_import_torch_free.py) — the same values as MUON_DEFAULT_ARGS
        "OPTIMIZER_ARGS": "adjust_lr_fn=match_rms_adamw weight_decay=0.01 momentum=0.95 nesterov=True ns_steps=5",
        "GRADIENT_ACCUMULATION": 1,
        "MAX_GRAD_NORM": 1.0, "DATASET_MEGAPIXELS": mp, "BLOCKS_SWAP": "Auto (detect from GPU)",
        "FAMILY_PRECISION": "Auto (fits your free VRAM)", "FAMILY_EMA": "0.98 (recommended)",
        "KREA2_LOSS_WATCH": True, "KREA2_PER_IMAGE_LR": True, "KREA2_AUTO_RECAPTION": False,
        "KREA2_WARMUP_LOOK": False, "FAMILY_EDIT": edit, "FAMILY_SLIDER": slider, "FAMILY_FAST_ID": False,
    }


SENSENOVA_U16 = FamilyDescription(
    key="sensenova_u16",
    arch_id="sensenovau16",               # the ss_architecture written on saved LoRAs, and the key
    #                                       checks/test_identification_guard resolves a file back through.
    #                                       Underscore-free like every other arch_id, because the cache
    #                                       filename is `{stem}_{W}x{H}_{arch}.safetensors` and the reader
    #                                       takes `tokens[-2]` as the size (image_dataset.py:1169, :1456) —
    #                                       an arch with an underscore eats that slot and the trainer dies
    #                                       on `int("sensenova")` before the first step.
    display_name="SenseNova U1.6",
    gui_label="SenseNova U1.6 (8B MoT, INT8)",
    lora_name_suffix="sensenova_u16",
    aliases=("sensenova", "sensenova-u16", "u16"),
    media=("photo",),
    experimental=True,
    workbench_engine="fizgig.sensenova.workbench:SenseNovaWorkbenchEngine",

    # Start warns when a LoRA's rate sits outside this band (launch.py:616). The span is Vimoo's, to the
    # digit; Fibo 2 carries the same top under a 3e-5 floor. The preset starts inside it — Muon from about
    # 2.4e-4 over the band 1.5e-4 to 4e-4 — so the check never warns for the preset, and answers a hand-set rate
    # outside the span. "slider" carries the same span, because the rank-8 slider runs on the
    # same optimizer at 1e-4. There is no band for fine-tune — it isn't offered — and none
    # for edit: an edit pair is a LoRA run (launch.py:615's kind is finetune, slider or lora, and an
    # edit pair is neither of the first two), so it takes the lora band.
    start_lr_bands=(("lora", 3.3e-5, 3e-4), ("slider", 3.3e-5, 3e-4)),

    # ---- model files: the SDXL single-file shape (sdxl.py:54-72) ---------------------------------
    # One required DiT row; the VAE and the text encoder ride
    # inside it, so their rows are optional and `inside=` names the pref key of the row that actually
    # holds them. That is not a placeholder: model_path() (description.py:895-904) falls through to that
    # row's pref when the optional pref is left empty, so all three role paths resolve to the one file
    # the user downloaded.
    model_files=(
        ModelFile(
            pref_key="sensenova_u16_dit",
            label="SenseNova U1.6 checkpoint",
            required=True,
            role="dit",
            repo=_COMFY,
            path=_DIT,
            size_gb=17.6,
            # A tensor only this file has, at the shape only this file's copy has: the generation-side
            # vision embedding under its raw name (the `model.diffusion_model.` prefix is prepended
            # later, by the loader). The shape is the reference's own — `Conv2d(3, 1024, kernel_size=16,
            # stride=16)` written out literally in VisionEmbeddings
            # (comfy/ldm/sensenova/model.py:131-136), built for the DiT at model.py:690. ComfyUI itself
            # names that exact raw tensor as one of the five keys that identify a SenseNova checkpoint
            # (comfy/checkpoint_convert.py:21-27), and its detection agrees on the first dimension
            # (model_detection.py:848-858 wants patch_embed.patch_embedding.weight at shape[0] == 1024,
            # reached by the prefix strip at checkpoint_convert.py:4-17). The released build carries
            # exactly four tensors under fm_modules.vision_model_mot_gen — the two Conv2ds' weights and
            # biases, no quant scales — so this one is unquantised at its natural shape.
            signature=("fm_modules.vision_model_mot_gen.embeddings.patch_embedding.weight",
                       (1024, 3, 16, 16)),
            hint="The single file the family loads: it carries the generation DiT and the understanding "
                 "branch that does the text encoding. INT8 ConvRot is the build the loader takes.",
            download_note="~17.6 GB - Comfy-Org/SenseNova-U1, checkpoints/"
                          "sensenova_u1.6_8b_mot_int8_convrot.safetensors",
        ),
        ModelFile(
            pref_key="sensenova_u16_vae",
            label="VAE (none - pixel space)",
            required=False,
            role="vae",
            fetch_optional=True,
            inside="sensenova_u16_dit",
            hint="Nothing to set: U1.6 has no VAE. It generates straight in pixel space, so the image is "
                 "the latent. The row exists because the shared layer asks every family for a VAE path, "
                 "and it points at the checkpoint.",
        ),
        ModelFile(
            pref_key="sensenova_u16_text_encoder",
            label="Text encoder (inside the checkpoint)",
            required=False,
            role="text_encoder",
            fetch_optional=True,
            inside="sensenova_u16_dit",
            hint="Nothing to set: the text encoder is the understanding branch of the same file — the "
                 "same 42 layers with the generation-side names dropped. It ships in the checkpoint "
                 "above.",
        ),
        # A default download, like every other speed LoRA in the house (krea2.py:56-58,
        # moss_image.py:108-111, qwen_image.py:80, fibo2.py:101, minimax.py:245, anima.py:76 — all
        # `fetch_optional=False`): it joins the DiT row the Download button already fetches, and the
        # 0.81 GB is what the family pays for having the arm. The Samples tab's strength box, not the
        # fetch, is what decides whether a preview uses it.
        ModelFile(
            pref_key="sensenova_turbo_lora",
            label="Turbo LoRA (8-step)",
            required=False,
            repo=_COMFY,
            path=_ADAPTER,
            size_gb=0.81,
            note="The vendor's 8-step adapter — the file the released workflow's Turbo arm loads.",
            role="speed_lora",
            fetch_optional=False,
            hint="Comfy-Org's copy of the vendor's 8-step DMD adapter (its header records a DMD EMA "
                 "checkpoint off a 65,000-step run). Fetched with the family; the Samples tab's Turbo "
                 "strength box decides whether previews use it — 1 renders in 8 steps at CFG 1, 0 "
                 "keeps the Quality arm's 50 steps at CFG 4. Previews only — it never touches the "
                 "saved LoRA.",
            download_note="~0.81 GB - Comfy-Org/SenseNova-U1, loras/"
                          "sensenova_u1.6_8b_mot_8step_lora_bf16.safetensors",
        ),
    ),

    # ---- structure -------------------------------------------------------------------------------
    n_blocks=42,
    block_prefix="layers",
    block_note="42 layers of the shared mot trunk: hidden 4096, 32 query heads and 8 key/value heads at "
               "head_dim 128, three RoPE sections, and one 12288-wide swiglu MLP per branch — mlp.* on "
               "the understanding side, mlp_mot_gen.* on the generation side, gate/up/down with no bias "
               "anywhere. That two-way split is what 'mixture-of-transformers' names: nothing is routed "
               "between the branches, and gate_proj is swiglu's gate, not a mixture gate. The block "
               "norms and the QK norms are their own tensors, and the names are the released file's "
               "re-keyed by the reference's own conversion rule (branches.dit_name).",

    latent_channels=3,                    # a "latent" is a 3-channel pixel image: U1.6 has no VAE
    spatial_factor=1,                     # ... and no spatial compression at all
    image_channels=3,
    bucket_step=32,                       # the merged patch: MERGED_PATCH_SIZE = 32
    #                                       (comfy/ldm/sensenova/conditioning.py:19). The DiT pads its
    #                                       input to it and counts its token grid in it
    #                                       (model.py:719, 728-729), so a bucket that is not a multiple
    #                                       of 32 is a bucket the model would pad anyway.

    # native_megapixels left at its default (1.0) on purpose. The released template's ResolutionSelector
    # (node 42) opens on "4:3 (Standard)" at 4 megapixels, and the template's own note calls that
    # 2368 × 1760 — but that is a resolution preset, not a training-native size, and nothing on this
    # CPU-only box can measure what the model actually wants. CHECKLIST.md: "Native megapixels come from
    # the model itself, measured or from its author." Unverified, so unset. The previews do render at the
    # released size, 4 megapixels: see preview_width below.
    #
    # train_memory: card peaks measured 2026-12-05 on an RTX PRO 6000 Blackwell (driver 620.73.04) —
    # 12233 MiB at 0.25 MP and 12923 MiB at 1.0 MP with previews on, rounded up to 12.0 and 12.7 GiB.
    # Both runs hold the branch as the file's own int8 codes (sensenova/int8_resident.py); the same
    # two runs on 4 Dec, when the preview path still decoded it, read 19503 and 19471 MiB. A third
    # run at 1.0 MP, plain `train.py` on the command line at the family's defaults, lands at 12911
    # MiB — 12 MiB from the 12923 above, which is the pair that says the figure is the run rather
    # than the harness.
    #
    # The pair rises, and it did not before. 19503 at 0.25 MP against 19471 at 1.0 MP was 32 MiB
    # apart because the branch decode owned the peak and it is the same job at either size; 12233
    # against 12923 is 690 MiB, which is the picture's own cost showing through once the branch
    # stops covering it — the 524 MiB the previews-off runs had always carried. The planner can now
    # spend a smaller picture on this family, and could not on the old figures.
    #
    # The 4-bit entry, on the same previews-on basis: 10519 MiB at 1.0 MP with `--blocks_to_swap 0`
    # passed explicitly, rounded up to 10.3 GiB. It was 19639 MiB / 19.2 GiB, so the two precisions
    # now sit 2.4 GiB apart where they were 168 MiB apart: the base precision is visible in the
    # whole-card peak again, which is what it means for the branch decode to have stopped owning it.
    # Its 12 GiB story flipped with it — a 12 GiB simulated card capped at 13655 MiB and now
    # measures 10699, so the 4-bit base with previews on fits. So does the text-caching stage: it
    # capped at 13453 MiB and now reads 11259. The stage's own footprint (the only measurement of it
    # rather than a bound) went 19701 MiB to 11259, and that 8.2 GiB is the 17.45 GiB decoded branch
    # becoming the 8.75 GiB resident one. An 8 GiB card still caps, at 9083 MiB: 8.75 GiB of branch
    # does not fit 7.2 GiB of allowance, and 8 GB is out.
    #
    # The 8-bit per-block saving stands at 0.173 GB, from (12376 − 8833) / 20 — the same simulated
    # 24 GiB card, precision, picture and previews-off, once with no swap and once with 20 of the 42
    # blocks streamed. 20 because the ring streams `blocks_to_swap + ring_size` and takes its two card
    # buffers out of the resident set, so every swapped block counts and `swap_ring_slots` stays at 0.
    # Neither run loads the branch, so residency does not touch the pair; what differs is that the
    # swapped side streams the file's own codes rather than a decode (sensenova/offloading.py), which
    # makes the pair like-for-like on bytes and leaves the figure conservative — a decoded master would
    # have cost more per block than the codes do. It lands where the weights say it should: ~95 % of
    # the 8.17 GB int8 base sits in the 42 blocks, about 0.19 GB each.
    #
    # The 4-bit entry keeps 0.0 — none was measured, and the first attempt showed what that costs:
    # the Auto plan is the only thing that sets a swap count, it reads this field to set it, and a
    # 0.0 makes it decline — so the run built to measure the 4-bit saving measured nothing and
    # returned a second copy of its own no-swap baseline (9047 MiB against 9007).
    train_memory={"int8": (((0.25, 12.0), (1.0, 12.7)), 0.173),
                  "nf4": (((1.0, 10.3),), 0.0)},

    # cache_stage_gb: text caching 11.0 GB — a 11259 MiB whole-card peak on a simulated 12 GiB card, 2026-12-05,
    # the only measurement of the stage rather than a bound. It is this family's floor, and the trainer cannot see
    # it: the stage loads the understanding branch from the checkpoint's own int8 codes (8.75 GB resident)
    # whatever precision is planned, so a 12 GiB card under Windows — about 10 GB free once the desktop has taken
    # its share — starts a run that fails in that stage, and the stage says so as it starts. The latents stage is not
    # listed: U1.6 has no VAE, so it copies pictures.
    cache_stage_gb=(("text", 11.0),),

    # batch_gb: a second picture cost 474 MiB at 1.0 MP with previews off (13121 vs 12647 MiB,
    # 2026-12-05), 0.46 GiB — and an independent run at the same configuration read 12645, 2 MiB
    # from the 12647 above. Only that size was measured, so the per-MP term stays 0 instead of an
    # invented slope.
    # batch_auto stays unset: we measured what a second picture costs, not that it trains faster.
    batch_gb=(0.46, 0.0),
    batch_training=True,
    # masked_training: the mapping this family declined as missing is generic and shape-driven —
    # dataset/image_dataset.py asks the cached latent for its own spatial size and stretches the
    # picture's -masklabel.png onto it (masks.load_mask) — so a family whose latents ARE its
    # pictures gets a picture-resolution mask and there is no VAE factor to reconcile. The driver
    # weights the velocity MSE with it, through the shared weighted_loss. The prior-preservation
    # picker lands with it rather than after it: form.py:566 builds that row for every family
    # offering masked training, and a refusal there would be a box that dies mid-run.
    masked_training=True,
    background_thinning=True,         # Background kept: sensenova/driver.py _kept_loss
    # network_types: LoKR is on offer alongside the plain LoRA, on the shared machinery alone — the
    # format is dotted with the `diffusion_model.` prefix, so a LoKR file takes the LyCORIS standard
    # stems (no kohya special case). The parity gap that kept it at the default closed on 11 Dec 2026:
    # the preset's own run with LoKR in place of the plain LoRA came out practically identical, and its
    # saved file validated in ComfyUI.
    network_types=("lora", "lokr"),
    precisions=("int8", "nf4"),           # the same weights at two sizes — a small card gets the smaller
    auto_precisions=(),                   # default: every offered precision. Auto walks the ladder now:
    #                                       int8 where the measured peak fits, the NF4 form where the
    #                                       card cannot hold it
    compiles=False,                       # no torch.compile figure has been measured for this family

    # ---- LoRA ------------------------------------------------------------------------------------
    lora=LoRAFormat(
        # Documentation only, like the other families' (its two readers have zero call sites — see
        # zimage.py:86-87): what the keys look like, spelled the way the reader spells them.
        key_template="diffusion_model.layers.{block}.{module}.{ab}.weight",
        down="lora_down",
        up="lora_up",
        file_prefix="diffusion_model.",
        alpha_key="{prefix}.alpha",
        kohya=False,                      # dotted, not Kohya's _00001_ flattening
        # NOT optional, whatever key_template says (description.py:148): the Profiler and
        # extract_model_lora both go through block_map(), and without this list they raise. It is also
        # exactly the vendor adapter's coverage — 882 tensors over these 294 block Linears and nothing
        # else — which is the measurement behind listing all seven modules.
        block_modules=("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                       "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"),
        note="ComfyUI's generic path, not a SenseNova branch: model_lora_keys_unet takes any key that "
             "starts with `diffusion_model.` and is not a `.weight`, and maps it straight onto the same "
             "name with `.weight` appended — the branch it calls \"generic lora format without any "
             "weird key names\". So `diffusion_model.layers.7.self_attn.q_proj.lora_down.weight` loads "
             "because `layers.7.self_attn.q_proj.weight` is a real tensor in the file; there is no "
             "SenseNova-specific key mapping to copy.",
        source="comfy/lora.py model_lora_keys_unet (SenseNova): the pinned reference at 84cae5763, "
               "comfy/lora.py:196-207; naming confirmed by https://huggingface.co/Comfy-Org/"
               "SenseNova-U1/resolve/main/" + _ADAPTER,
    ),

    # ---- sampling --------------------------------------------------------------------------------
    # Both arms come from the released template, and both sample euler/simple: the KSampler nodes
    # hard-code the sampler and the scheduler, and only steps and CFG move between the arms.
    sampling=(
        SamplingSettings(
            name="Quality (template default)", steps=50, cfg=4.0, sampler="euler", scheduler="simple",
            negative_prompt=True,         # CFG 4 needs a negative branch; see preview_negative
            note="The template's Quality arm, and its default: node 34 (Turbo Mode?) ships false, so "
                 "switches 47, 40 and 41 route to nodes 36, 37 and the plain checkpoint, and the "
                 "KSampler draws 50 steps at CFG 4. This is the render the released workflow makes.",
            source=_TEMPLATE + " nodes 34 (PrimitiveBoolean false), 36 (PrimitiveInt 50), 37 "
                   "(PrimitiveFloat 4.0), 40/41/47 (ComfySwitchNode), 16 and 67 (KSampler euler/simple)",
        ),
        SamplingSettings(
            name="Turbo (8-step adapter)", steps=8, cfg=1.0, sampler="euler", scheduler="simple",
            negative_prompt=True,
            note="The template's Turbo arm: node 27's LoraLoaderModelOnly hangs off switch 41's "
                 "on_true, and nodes 35 and 38 bring 8 steps at CFG 1. It is also the `speed_loras` "
                 "entry below, so the Samples tab can render it — the arm's numbers are the "
                 "workflow's, its taste is still unjudged on a card.",
            source=_TEMPLATE + " nodes 35 (PrimitiveInt 8), 38 (PrimitiveFloat 1.0), 27 "
                   "(LoraLoaderModelOnly sensenova_u1.6_8b_mot_8step_lora_bf16, strength 1)",
        ),
    ),
    preview_steps=50,                     # the Quality arm's own numbers (node 47 -> 36): the Samples
    preview_cfg=4.0,                      # tab's Steps and CFG come from here, not from `sampling`
    # 4 megapixels, the size SenseTime's quick start and ComfyUI's template render at. The larger sides make its
    # published 4 MP shapes (2368 x 1760, 2496 x 1664, 2720 x 1536, 2880 x 1440, 3520 x 1152) and go on to 4096.
    # Studio has every 64 up to 4096 as well; every side is a multiple of the model's 32
    preview_width=2048,
    preview_height=2048,
    preview_more_sizes=(1152, 1440, 1664, 1760, 2368, 2496, 2720, 2880, 3072, 3520, 4096),
    studio_more_sizes=(1440, 1760, 2720, *range(2112, 4097, 64)),
    #                                       (form.py:859, :877), so the arms alone would open the tab at
    #                                       the shared 20 steps / CFG 1 — a config no arm of the
    #                                       reference samples at
    # The released template's own default negative: its negative CLIPTextEncode is node 5, and node 5
    # carries "". Empty is the reference's answer, read off the workflow — not an assumed empty
    # (CHECKLIST.md: "preview_negative is the reference pipeline's own default, read from its code").
    preview_negative="",
    # The Samples tab names the sampler beside the Steps box, because here it is not a free choice:
    # the released workflow's KSampler nodes hard-code euler on the simple scheduler (nodes 16 and 67)
    # and only steps and CFG move between the two arms — see `sampling` above.
    samples_text=(("sampler", "euler on the simple scheduler (in ComfyUI: euler / simple) — both are "
                              "hard-coded in the released workflow; only steps and CFG move between "
                              "the Quality and Turbo arms"),),

    # ---- the vendor's speed LoRA -----------------------------------------------------------------
    # The second sampling arm as a first-class entry so the Samples tab can offer it. Nothing here is
    # picked: the arm's own numbers, and 1.0 is the vendor's operating point because the loader scales
    # an adapter by alpha/rank (lora.py:554) against this file's alpha 8.0 on rank 128. Unmeasured is
    # whether the renders please — nobody has looked at the 8-step arm on a card — which is what the
    # strength box (0 = off) is for. No `preview_speed_strength` and no `preview_speed_steps`: the
    # entry's own 1.0 and 8 are the workflow's numbers, so there is nothing to override.
    speed_loras=(
        SpeedLoRA(
            name="SenseNova U1.6 Turbo LoRA (8-step)",
            repo=_COMFY,
            file=_ADAPTER,
            pairs_with="SenseNova U1.6 (INT8 ConvRot)",
            strength=1.0,
            settings=SamplingSettings(
                "Turbo 8-step", steps=8, cfg=1.0, sampler="euler", scheduler="simple",
                negative_prompt=True,
                note="8 steps at CFG 1, euler on the simple scheduler — the released workflow's Turbo "
                     "arm exactly, negative branch kept because the template wires one.",
                source=_TEMPLATE + " nodes 27 (LoraLoaderModelOnly strength 1), 35 (PrimitiveInt 8), "
                       "38 (PrimitiveFloat 1.0), 16 and 67 (KSampler euler/simple)"),
            pref_key="sensenova_turbo_lora",
            source=f"https://huggingface.co/{_COMFY}",
        ),
    ),
    # The binding that makes the entry live: form.py:778, launch.py:1419 and preview_worker.py:106 all
    # reach a speed LoRA through preview_speed(), and it returns None unless this names it. The
    # Samples tab's Turbo strength box is on from here: its default 1.0 is the vendor's, and 0 puts
    # every preview back on the Quality arm.
    preview_speed_lora="SenseNova U1.6 Turbo LoRA (8-step)",

    # No family options. The one this family had — a Samples-tab row choosing whether the resolution
    # noise scale follows the render or the size the LoRA trained at — is gone: the reference has no
    # such choice, and the alternative could not be tested on fixed weights. sampling.py records it.

    # The four workbench tools this family enables. The tuple IS the gate
    # (registry.workbench_families, :67): "repair" the Studio (web/studio.py:1195), "profiler" the
    # Profiler (web/server.py:3936 tools.families("profiler")), "extract" the rank-reduction tab
    # (web/tools.py:27, whose default kind is "extract") and "royale" LoRA Royale (web/royale.py:18).
    # Not "refmod" — H3's. And not "profile": the Profiler's *job* kind is "profile"
    # (web/tools.py:24, web/server.py:305) while its *workbench* token is "profiler", and
    # FamilyDescription.validate() (description.py:986) checks every other part of a description but
    # this tuple, so a wrong token is a silently absent family — checks/test_sensenova_workbench.py
    # calls the four tab functions for exactly that reason.
    # None needs a new engine: workbench_engine stays "" and workbench_engine_class()
    # (description.py:857) builds the generic WorkbenchEngine, whose block panel comes from the ABC
    # block map over n_blocks / block_prefix / lora.block_modules. Extract and the Profiler's weights
    # half read LoRA files and load no model at all (families/extract.py, families/block_profile.py).
    workbench=("repair", "profiler", "extract", "royale"),
    workbench_follows_samples=True,       # a family sampled with CFG sets it (CHECKLIST.md, Workbench):
    #                                       Studio and Royale previews take the Samples tab's steps,
    #                                       CFG and negative through the dict the GUI keeps current
    #                                       (workbench.py:169), seeded from preview_steps/preview_cfg/
    #                                       preview_negative below

    # ---- the tokenizer ---------------------------------------------------------------------------
    # From the vendor repo: `Qwen2Tokenizer.from_pretrained` is what the reference calls
    # (comfy/text_encoders/sensenova.py:83-86), and the repo has no tokenizer.json to fall back on, so
    # all five of the files it reads have to be here.
    helper_files=((_VENDOR, ("added_tokens.json", "merges.txt", "special_tokens_map.json",
                             "tokenizer_config.json", "vocab.json")),),

    # ---- LoRA metadata ---------------------------------------------------------------------------
    modelspec_arch="SenseNova-U1.6",
    implementation=f"https://huggingface.co/{_VENDOR}",

    # Every other picture family's default — moss_image.py:50 and qwen_image.py:150 both ship 0.98 —
    # and the value the preset puts in the EMA box. The `ema_short_run` entry below is a different
    # thing (the run-length-scaled decay) and stays unmeasured.
    ema_default="0.98",

    # The built-in Training-tab presets. The first is what a first visit to the family applies: Fast,
    # a rank-8 LoRA over the whole generation expert at every block. The second is the same at rank 16. The slider
    # is the house's line: rank 8 on the family's own optimizer. Edit is the rank-16 recipe with the dataset mode on;
    # Fine-tune isn't offered at all, and no preset leaves blocks out.
    presets=(
        ("✨ SenseNova U1.6 Fast (rank 8, adaptive LR)", _preset(8, adaptive=("2e-4", "4e-4"))),
        ("✨ SenseNova U1.6 (rank 16, adaptive LR)", _preset()),
        # The slider trains at the Learning Rate box's 1e-4: a slider run turns Adaptive LR off, so its band
        # is never used.
        ("✨ SenseNova U1.6 Slider (rank 8, 1e-4)", _preset(8, adaptive=("5e-5", "2e-4"), slider=True)),
        ("✨ SenseNova U1.6 Edit (rank 16, adaptive LR)", _preset(edit=True)),
    ),

    # The released editor accepts five reference pictures in total: the before-picture and up to four
    # supporting pictures. The shared Edit form exposes those extras through its own folder.
    edit_training=True,
    edit_references=5,

    # ---- what this family does not offer, and why ------------------------------------------------
    # The seven shared training features Maintainer Response #3 asked to switch on (7 Dec 2026) are
    # back at their FamilyDescription defaults: Adaptive LR, the per-image loss watch, caption
    # dropout, the resolution stages, detail crops, the training maps and subject isolation (DOP).
    # The two that reach the model through driver.noise_latents and driver.predict — the shared DOP
    # pass (families/train.py:713) and the training maps — now find them implemented, and the
    # per-picture loss is built from the same pair.

    # Slider training is on: a slider's step is the driver's own noise and prediction hooks, and the pair's
    # difference weights through the shared weighted_loss — identical poles give the plain velocity MSE, a corner
    # that differs carries the step at the clamp (checks/test_sensenova_driver.py).
    slider_training=True,
    int8_attention=True,              # workbench renders: comfy-kitchen's INT8 attention, with SDPA fallback
    activation_cache=True,            # Reuse unchanged blocks: step-1 replay through the shared cache

    # Fine-tuning and the three skipped optimizer/category items remain listed below. Activation-cache
    # replay and INT8 attention use the shared workbench paths rather than a family-specific second path.
    not_offered={
        "finetune": "no ft_spec: the INT8 ConvRot build is the only file the loader accepts, and no "
                    "fine-tune target on its folded Linears has ever been run",
        "preview_park_optimizer": "parking the optimizer state on CPU during previews only pays where a "
                                  "run nearly fills the card, which no U16 run has been measured doing, "
                                  "and park_for_preview is not implemented",
        "ema_short_run": "the Short run decay is sized to the run, and no U16 run has been measured to "
                         "size one from",
        "category_masters": "a Muon category split is an optimizer choice nobody has compared on U1.6",
    },

    driver="fizgig.sensenova.driver:SenseNovaU16Driver",
)
