"""Ideogram 4.6 dev (Ideogram): a 9.3B single-stream DiT for text-to-image and editing (reference pictures as latent
tokens), Qwen3-VL-8B text encoder (13 layers' hidden states), the Flux.2 VAE with Ideogram's own latent
normalisation. One checkpoint, sampled CFG-free in 12 steps.

Sources: the model repos (huggingface.co/ideogram-ai/Ideogram-4.6-dev, -Comfy) and the reference code
(Ideogram-4.6-dev-code, Apache-2.0: src/ideogram4/*.py, examples/lora_training). The weights' licence
(ideogram-4-6-non-commercial) is in docs/IDEOGRAM46.md.
"""
from fizgig.training.optimizers import MUON_DEFAULT_ARGS
from fizgig.families.description import FamilyDescription, LoRAFormat, ModelFile, SamplingSettings

_REPO = "ideogram-ai/Ideogram-4.6-dev"
_COMFY = "ideogram-ai/Ideogram-4.6-dev-Comfy"
_CODE = "ideogram-ai/Ideogram-4.6-dev-code"
_MODULES = ("attention.qkv", "attention.o", "feed_forward.w1", "feed_forward.w2", "feed_forward.w3")   # model.py
_REF_SAMPLER = "the reference pipeline's default (src/ideogram4/sampler_configs.py V4_6_TURBO_12, pipeline __call__)"


def _preset(rank, lr=1e-4, adaptive=None, epochs=30, mp="1.0", edit=False, slider=False, ft=False, face=False):
    # MOSS-Image's presets one for one (Peter, 9 Dec 2026: mirror MOSS, adapted to this model; Fast never at rank 8):
    # Muon (step matched to AdamW's), EMA 0.98, every epoch saved; adaptive=(min, max) turns Adaptive LR on (the run
    # starts at the geometric midpoint, the LR box ignored). The official recipe (AdamW 1e-5, rank 256, batch 48, 2500
    # steps) is in the guide as a reference point. MOSS's own clean-end share setting stays MOSS's: Ideogram trains on
    # the official recipe's timesteps.
    lo, hi = adaptive or ("1e-4", "4e-4")
    return {
        "NETWORK_DIM": rank, "NETWORK_ALPHA": rank, "NETWORK_TYPE": "LoRA (standard)", "LEARNING_RATE": lr,
        "MAX_TRAIN_EPOCHS": epochs, "SAVE_EVERY_N_EPOCHS": 1, "SEED": 42,
        "ADAPTIVE_LR": adaptive is not None, "ADAPTIVE_LR_MIN": lo, "ADAPTIVE_LR_MAX": hi,
        "OPTIMIZER_TYPE": "muon", "OPTIMIZER_ARGS": MUON_DEFAULT_ARGS, "GRADIENT_ACCUMULATION": 1, "MAX_GRAD_NORM": 1.0,
        "DATASET_MEGAPIXELS": mp, "BLOCKS_SWAP": "Auto (detect from GPU)",
        "FAMILY_PRECISION": "Auto (fits your free VRAM)", "FAMILY_EMA": "0.98 (recommended)",
        "KREA2_LOSS_WATCH": False, "KREA2_PER_IMAGE_LR": False, "KREA2_AUTO_RECAPTION": False,
        "KREA2_WARMUP_LOOK": False, "FAMILY_FT": ft, "FAMILY_EDIT": edit, "FAMILY_SLIDER": slider,
        "FAMILY_FAST_ID": False, "FAMILY_SLIDER_GUIDANCE": "3", "FACE_BOOST": face,
        **({"FAMILY_FT_ROTATIONS": "10"} if ft else {}),
    }


IDEOGRAM46 = FamilyDescription(
    key="ideogram46",
    arch_id="ideogram46",
    display_name="Ideogram 4.6",
    gui_label="Ideogram 4.6",
    lora_name_suffix="ig46",
    aliases=("ideogram-4.6", "ideogram-4.6-dev"),
    experimental=False,
    hidden=True,                      # until docs/drivers/CHECKLIST.md passes

    model_files=(
        ModelFile("ideogram46_dit", "Ideogram 4.6 DiT", True, _COMFY, "diffusion_models/ideogram_4.6_bf16.safetensors",
                  18.56, "bf16, for training and previews (Fizgig makes INT8 / NF4 from it when your card needs it).",
                  role="dit", gated=True,
                  alt_repo=_COMFY, alt_path="diffusion_models/ideogram_4.6_int8_convrot.safetensors",
                  alt_label="int8 build (9.6 GB)", alt_size_gb=9.59,
                  alt_note="ComfyUI's int8 ConvRot build: half the download for cards that train in INT8 anyway."),
        # byte-identical to Klein's / Flux 3's flux2-vae (SHA-256 868fe7b3...), here from an ungated repo
        ModelFile("ideogram46_vae", "Flux.2 VAE", True, "Comfy-Org/flux2-klein", "split_files/vae/flux2-vae.safetensors",
                  0.34, "The Flux.2 autoencoder, the same file Klein and Flux 3 use.", role="vae",
                  local_name="flux2-vae.safetensors", same_as="flux3_vae",
                  signature=("decoder.conv_in.weight", (512, 32, 3, 3))),
        # byte-identical to Qwen Image 2.1's text encoder (SHA-256 68bdc82b...), ungated there
        ModelFile("ideogram46_text_encoder", "Qwen3-VL-8B text encoder", True, "Comfy-Org/Qwen-Image-2.1",
                  "text_encoders/qwen3vl_8b_bf16.safetensors", 17.53,
                  "Used for caching only, then unloaded. The same file as Qwen Image 2.1's.", role="text_encoder",
                  same_as="qwen21_text_encoder"),
    ),
    text_encoder_label="Qwen3-VL-8B",
    vae_label="Flux.2 VAE",
    licence_link=("Ideogram 4.6 Non-Commercial licence",
                  f"https://huggingface.co/{_COMFY}/blob/main/model_licenses/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL"),
    # the tokenizer is Qwen Image 2.1's (token for token Ideogram's own; Ideogram's tokenizer_config needs
    # transformers 5)
    helper_files=(("Qwen/Qwen-Image-2.1", ("processor/*",)),),

    latent_channels=128,              # 32 VAE channels packed 2x2 (transformer/config.json in_channels 128)
    spatial_factor=16,
    bucket_step=32,                   # a reference picture's token covers 32 px (reference_patch_size 4 x VAE 8)
    native_megapixels=1.0,

    n_blocks=34,                      # transformer/config.json num_layers 34, identical single-stream blocks
    block_prefix="layers",
    block_note="34 identical single-stream blocks (attention + SwiGLU MLP). Each block's AdaLN modulation stays "
               "out of the LoRA and in bf16, as Ideogram's own NF4 build keeps it (nf4_keep_bf16.json).",

    lora=LoRAFormat(
        key_template="lora_unet_layers_{block}_{module}.{ab}.weight",
        down="lora_down", up="lora_up",
        block_modules=_MODULES,
        alpha_key="{prefix}.alpha",
        kohya=True,
        file_prefix="lora_unet_",
        note="kohya keys over the ComfyUI file's own module names (layers.N.attention.qkv ...): ComfyUI's generic "
             "map takes lora_unet_<path> and diffusion_model.<path> for any model. LoKR saves as "
             "diffusion_model.layers.N... The official diffusers trainer's LoRAs (split to_q / to_k / to_v) are "
             "fused into qkv on load (driver.convert_lora_state_dict).",
        source="the -Comfy single file's header; ComfyUI comfy/lora.py model_lora_keys_unet (generic map). "
               "The ComfyUI load check waits for ComfyUI's Ideogram 4.6 support.",
    ),

    driver="fizgig.ideogram46.driver:Ideogram46Driver",
    modelspec_arch="Ideogram-4.6-dev",
    implementation=f"https://huggingface.co/{_CODE}",
    ema_default="0.98",
    precisions=("bf16", "int8", "nf4"),
    # ESTIMATED from the file (9 Dec 2026), replaced by measured peaks after the pod runs: bf16 18.6 GB of weights,
    # one block 0.53 GB (264M params); INT8 quantises the blocks' Linears only (8.7 GB) beside 1.9 GB kept in bf16
    train_memory={"bf16": (((0.25, 21.0), (1.0, 25.0)), 0.53), "int8": (((0.25, 12.5), (1.0, 16.5)), 0.27),
                  "nf4": (((0.25, 8.5), (1.0, 12.5)), 0.0)},
    optimizers=("adamw", "adamw8bit"),
    network_types=("lora", "lokr"),
    masked_training=True,
    element_boost=True,               # Boost the face (MOSS-Image's Standard uses it): training_loss takes loss_mask
    background_thinning=True,         # Background kept: driver.training_loss (token_keep)
    batch_training=True,              # training_loss_batch + stack_conds (padded captions, masked keys)
    batch_gb=(0.55, 1.35),            # ESTIMATED (Qwen 2.1's, the same width class); measured on the pod
    trigger_attention=True,           # the probe hooks in model.py Attention / forward
    edit_training=True,               # one checkpoint for text-to-image and edits
    edit_references=4,                # reference token budget 20480 (pipeline config); 4 at ~1 MP fit
    edit_note=("About 40 pairs (20 at least). Each photo 1 MP or larger; an original and its edited version must "
               "have the same crop and shape."),
    slider_training=True,
    finetune=True,
    activation_cache=True,            # Reuse unchanged blocks: generate calls on_step before every step
    int8_attention=True,              # workbench renders through attend() (model.py _sdpa); to be measured
    workbench_follows_samples=True,

    sampling=(
        SamplingSettings("Reference (V4_6_TURBO_12)", steps=12, cfg=1.0, sampler="euler", scheduler="logit-normal",
                         options=(("mu", 1.25), ("std", 2.25), ("alpha", 0.25)),
                         note="CFG-free Euler, resolution-aware logit-normal schedule (mean 1.25 + 0.25 ln(px / "
                              "512^2), std 2.25). One pass per step.",
                         source=_REF_SAMPLER),
    ),
    # CFG-free like the reference: one pass per step, no negative (the box greys out)
    samples_cfg_free=True,
    preview_steps=12,
    preview_cfg=1.0,
    preview_negative=None,
    preview_width=1024,
    preview_height=1024,
    repair_size=1024,
    samples_text=(("banner", "Preview prompts rendered periodically during training on the Ideogram 4.6 model being "
                             "trained (12 steps, no CFG, as Ideogram samples it). Samples land in <output_dir>/sample/ "
                             "and the Gallery button below opens the viewer."),
                  ("sampler", "Euler, Ideogram's logit-normal schedule")),

    start_lr_bands=(("lora", 1.7e-5, 3e-4), ("finetune", 3e-6, 3e-5), ("slider", 7e-5, 6e-4)),   # MOSS-Image's
    presets=(
        # MOSS-Image's set (families/moss_image.py), Fast first so a first visit applies it. Fast proven on the pod
        # (see docs/IDEOGRAM46.md: 24 photos, its own settings)
        ("✨ Ideogram 4.6 Fast (rank 16, 0.25 MP)", _preset(16, adaptive=("1e-4", "2e-4"), epochs=70, mp="0.25")),
        ("✨ Ideogram 4.6 Standard (rank 32, 1e-4 to 2e-4)", _preset(32, adaptive=("1e-4", "2e-4"), epochs=70, face=True)),
        # Style on CAME at 5e-5, EMA off (MOSS-Image's, #416)
        ("✨ Ideogram 4.6 Style (rank 16, 5e-5)", {**_preset(16, lr=5e-5, epochs=50), "FAMILY_EMA": "Off",
                                                  "OPTIMIZER_TYPE": "came", "OPTIMIZER_ARGS": ""}),
        # Edit: MOSS-Image has none (no edit training); Qwen Image 2.1's Edit shape at Fast's rank and range
        ("✨ Ideogram 4.6 Edit (rank 16, 1e-4 to 2e-4)", _preset(16, adaptive=("1e-4", "2e-4"), epochs=12, mp="0.5",
                                                                edit=True)),
        ("✨ Ideogram 4.6 Slider (rank 8, 2e-4)", _preset(8, lr=2e-4, epochs=20, slider=True)),
        # MOSS-Image's Turbo Train: rank 32 alpha 16, Adaptive 2e-4 to 4e-4, the per-image loss watch + per-image LR
        ("✨ Ideogram 4.6 Turbo Train (rank 32, per-image LR)", {**_preset(32, adaptive=("2e-4", "4e-4"), epochs=70,
                                                                          mp="0.25"),
                                                                "NETWORK_ALPHA": 16,
                                                                "KREA2_LOSS_WATCH": True, "KREA2_PER_IMAGE_LR": True}),
        ("✨ Ideogram 4.6 Fine-tune (1e-5)", _preset(16, lr=1e-5, ft=True)),
    ),
    workbench=("repair", "profiler", "extract", "royale"),
    # no fast previews (speed_loras / preview checkpoint): Ideogram publishes no speed LoRA or distilled checkpoint,
    # and dev already renders in 12 steps without CFG
    notes=(
        ("The official LoRA recipe: rank / alpha 256, AdamW lr 1e-5 constant, beta2 0.95, eps 1e-15, batch 48, 2500 "
         "steps, logit-normal timesteps mean 1 std 1, caption dropout 0.1, EMA 0.999, fp32 LoRA weights, and no "
         "autocast ('autocast corrupts this model's forward pass').", f"{_CODE} examples/lora_training"),
        ("Time runs from noise (0) to clean (1) in the reference; the driver flips it to Fizgig's noise level.",
         f"{_CODE} docs/pipeline.md"),
        ("The rotary table must stay float32: image positions start at 65536.",
         f"{_CODE} pipeline_ideogram4_6.py _build_transformer"),
    ),
)
