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
        "FAMILY_TRAINING_ADAPTER": True,       # every preset, the Fine-tune too (the adapter stays on in fine-tunes)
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
    hidden=False,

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
        ModelFile("ideogram46_training_adapter", "Fizgig training adapter", False,
                  "ShootTheSound/Fizgig-Ideogram-4.6-Training-Adapter",
                  "fizgig_ideogram_4.6_training_adapter_v2.safetensors", 0.02, role="training_adapter",
                  hint="Frozen during training, off in previews and saved LoRAs: keeps Ideogram's own skin and "
                       "texture detail while the LoRA learns, and likeness comes sooner."),
    ),
    text_encoder_label="Qwen3-VL-8B",
    training_adapter="ideogram46_training_adapter",
    # Fizgig lab A/B 10 Dec 2026 (the Fast preset, 24 photos of one person, 70 epochs, the same seeds, the adapter off in
    # the 12-step previews; Desktop/Fizgig Ideogram 4.6/19): close-up likeness (ArcFace vs the photos' centroid, the
    # photos 84.1) at epoch 20 no adapter 71.4, adapter 81.8; skin detail vs the epoch-0 render ~0.7 without, ~0.95
    # with (0.46 vs 1.00 at epoch 50); by epoch 70 the two meet (86.2 / 83.4). That was v1 (rank 16, step-3000 EMA).
    # v2 (10 Dec 2026, Peter's pick): rank 4 alpha 4 on attention + MLP of the 34 layers, 7.6k real photos + 1k of
    # Ideogram's own 12-step renders (1 step in 3), AdamW 1e-4 constant, EMA 0.998, the step-1000 EMA released. At epoch
    # 30 on the lighting / pose prompts (Desktop/Fizgig Ideogram 4.6/25): likeness no adapter 48.4, a random adapter of
    # the same strength 63.8, v2 72.7, v1 75.6; v2 keeps the most skin texture of the set.
    training_adapter_note=("Keeps Ideogram's own skin and texture detail: frozen at 1.0 for every training step, off "
                           "for previews and never in your saved file. Without it LoRAs smooth the skin."),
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
    block_note="34 identical single-stream blocks (attention + SwiGLU MLP). Identity sits in blocks 15-24 (the Profiler on "
               "two person LoRAs, 9 Dec 2026: blocks 20-24 alone give 59% / 95% of the likeness, 15-19 43% / 24%); the "
               "rest shape the picture. Each block's AdaLN modulation stays out of the LoRA and in bf16, as Ideogram's "
               "own NF4 build keeps it (nf4_keep_bf16.json).",
    # charted 9 Dec 2026 with the Profiler's measured Quick profile (likeness vs 3 of each subject's photos) on two person
    # LoRAs of the Fast preset (dlor, 24 photos, 70 epochs; gwelt, 24 photos, 30 epochs): 15-19 gave 43% / 24% of the
    # likeness, 20-24 59% / 95%, every other group 0-18% (Desktop/Fizgig Ideogram 4.6/16). No Fast Identity Mode or Model
    # Area (CHECKLIST: those come in their own change)
    block_categories=tuple((f"block_{i}", "identity" if 15 <= i <= 24 else "look") for i in range(34)),
    repair_presets=(
        ("✨Identity only", tuple((f"block_{i}", 1.0 if 15 <= i <= 24 else 0.0) for i in range(34))),
        ("✨Look only (no identity)", tuple((f"block_{i}", 0.0) for i in range(15, 25))),
        ("✨Identity ×0.5", tuple((f"block_{i}", 0.5) for i in range(15, 25))),
    ),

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
    # Measured 9 Dec 2026 on a 5090 (Desktop/Fizgig Ideogram 4.6/local/run_mem_*): 1 epoch of 12 photos, rank 16,
    # gradient checkpointing, two 1024x1024 previews (12 steps + the VAE decode) after the epoch, optimizer resident.
    # Training peak / preview peak: bf16 19.2 / 22.8 GB at 0.25 MP, 21.1 / 22.8 at 1.0 MP; INT8 11.4 / 15.2 and
    # 13.4 / 15.2; NF4 8.0 / 11.2 and 9.9 / 11.2. The preview sets every peak (about 4.6 GB over the weights).
    # bf16 with 10 blocks swapped: 14.2 / 17.9 GB = 22.8 - 10 x 0.53 (one block's weights from the file: 264M params),
    # as the guide's calculation predicts. INT8 per block 0.27 GB (255M int8 + the bf16 AdaLN row).
    # The training adapter (10 Dec 2026, the same run with it on): training peak 19.3 GB, +0.1 (its 85 MB of frozen
    # weights), still under the preview's figure, which sets the plan; the figures hold with it.
    train_memory={"bf16": (((0.25, 22.8), (1.0, 22.8)), 0.53), "int8": (((0.25, 15.2), (1.0, 15.2)), 0.255),
                  "nf4": (((0.25, 11.2), (1.0, 11.2)), 0.0)},
    # under 20 GB the previews render at 768 px with the DiT parked for the decode (preview_small_card_cap): measured on a
    # simulated 8 GB card (FIZGIG_SIM_DESKTOP_GB 1.5), INT8 + 32 swapped at 1 MP: training 5.1 GB, preview 4.66, resident
    # weights 1.88 -> per INT8 block (10.03 - 1.88) / 32 = 0.255. No-swap equivalents: INT8 13.4 (training) / 12.8
    # (preview); NF4 and bf16 the large-card training peaks with the 768 preview's ~2.8 GB over the weights
    train_memory_small={"bf16": (((0.25, 20.9), (1.0, 21.1)), 0.53), "int8": (((0.25, 12.8), (1.0, 13.4)), 0.255),
                        "nf4": (((0.25, 9.3), (1.0, 9.9)), 0.0)},
    # without gradient checkpointing (big cards, 40 GB+): compiled, no swap, rank 16, a 1024 preview on, measured 9 Dec 2026
    # on an A100 80 GB with an upscaled 2.4 MP set so every size really trains (Desktop/Fizgig Ideogram 4.6/17)
    train_memory_nogc={"int8": ((0.25, 16.3), (0.5, 22.0), (0.75, 27.7), (1.0, 33.1), (1.5, 44.5), (2.0, 56.0)),
                       "bf16": ((0.25, 24.4), (0.5, 30.3), (0.75, 36.1), (1.0, 41.7), (1.5, 53.2), (2.0, 65.1))},
    # partial checkpointing: the last 17 of 34 blocks without it measured 30.7 / 36.8 / 43.0 GB at 1 / 1.5 / 2 MP; GB per
    # block = the larger of the half-off and all-off slopes over the all-checkpointed peak (22.8 at 1 MP with its preview,
    # training's 2.5 GB/MP growth above it); the all-checkpointed figure is the larger of training and the 1024 preview
    train_memory_partial={"bf16": (34, ((1.0, 22.8, 0.61), (1.5, 22.8, 0.91), (2.0, 23.6, 1.22)))},
    optimizers=("adamw", "adamw8bit"),
    network_types=("lora", "lokr"),
    masked_training=True,
    element_boost=True,               # Boost the face (MOSS-Image's Standard uses it): training_loss takes loss_mask
    background_thinning=True,         # Background kept: driver.training_loss (token_keep)
    batch_training=True,              # training_loss_batch + stack_conds (padded captions, masked keys)
    # GB each extra picture takes (fixed, per MP), measured 9 Dec 2026 on a 5090, bf16, batch 1 vs 3, previews off:
    # 19.2 -> 20.7 GB at 0.25 MP (0.75 a picture), 21.1 -> 28.6 at 1.0 MP (3.75); 1.1x / 1.46x faster per picture
    batch_gb=(0.0, 3.75),
    trigger_attention=True,           # the probe hooks in model.py Attention / forward
    edit_training=True,               # one checkpoint for text-to-image and edits
    reference_strength=True,          # an edit reference's strength in Studio / Royale (the engine scales its latents), and
                                      # Royale's travel can chain frames, as Flux 3
    edit_references=4,                # reference token budget 20480 (pipeline config); 4 at ~1 MP fit
    edit_note=("About 40 pairs (20 at least). Each photo 1 MP or larger; an original and its edited version must "
               "have the same crop and shape."),
    slider_training=True,
    finetune=True,
    compiles=True,                    # torch.compile of the 34 blocks (driver.compile_targets), as Qwen Image 2.1: the
    compile_boundary="outside",       # gradient checkpoint outside the compiled blocks, no fullgraph
    compile_fullgraph=False,
    # measured 9 Dec 2026 (A100 80 GB, 0.25 MP, 24 photos, rank 16, 4 epochs, previews off): bf16 0.52 -> 0.42 s/step
    # (1.24x), INT8 0.63 -> 0.35 (1.8x), the first epoch ~24 s slower while the blocks compile, so it repays in ~230 /
    # ~100 steps (rounded up below); peaks unchanged (bf16 18.8 / 18.9 GB, INT8 11.0 / 10.9), so no compile_memory
    compile_payback_steps={"int8": 200, "bf16": 400},
    compile_hint=("Auto (recommended) turns torch.compile on only when this run is long enough to repay it. On Ideogram "
                  "4.6 it is measured 1.8x per step on the INT8 base (0.63 -> 0.35 s) and 1.24x on bf16 (0.52 -> 0.42), "
                  "with no extra memory: the gradient checkpoint stays outside the compiled blocks. The first epoch runs "
                  "slower while the blocks compile, so Auto waits for runs longer than about 200 steps on INT8 and 400 "
                  "on bf16. Requires Triton and, on Windows, a C++ compiler (VS Build Tools) - both located "
                  "automatically. Never used with Blocks Swap."),
    activation_cache=True,            # Reuse unchanged blocks: generate calls on_step before every step
    # INT8 attention measured 9 Dec 2026 (5090, 1024x1024, 12 steps, INT8 base): 5.10 -> 4.85 s, 1.05x, and the render
    # moves 34 dB PSNR from the reference's SDPA one - too little gain for the drift (Anima kept it at 1.13x)
    not_offered={"int8_attention": "measured 1.05x faster (5.10 -> 4.85 s a 1024 render) for a render 34 dB from the "
                                   "reference's own attention: not worth it"},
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
    preview_small_card_cap=768,       # previews on a card under 20 GB: canvas capped to 768 px, as Krea 2 (the 1024 decode sets the peak)
    samples_text=(("banner", "Preview prompts rendered periodically during training on the Ideogram 4.6 model being "
                             "trained (12 steps, no CFG, as Ideogram samples it). Samples land in <output_dir>/sample/ "
                             "and the Gallery button below opens the viewer."),
                  ("sampler", "Euler, Ideogram's logit-normal schedule")),

    start_lr_bands=(("lora", 1.7e-5, 3e-4), ("finetune", 3e-6, 3e-5), ("slider", 1.7e-5, 1.5e-4)),   # MOSS-Image's; slider from its 5e-5 preset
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
        # Slider at 5e-5, not MOSS-Image's 2e-4 (9 Dec 2026, 20 epochs at 1 MP): at 2e-4 a photo-pair slider broke by epoch
        # 10 (the ends drew unrelated pictures) and 1e-4 drifted to other people by epoch 20; 5e-5 moved only the colour
        # (pairs) and only the expression (prompts), with the same person; strength 0 renders exactly as the base model
        ("✨ Ideogram 4.6 Slider (rank 8, 5e-5)", _preset(8, lr=5e-5, epochs=20, slider=True)),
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
