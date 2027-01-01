"""Krea 2 through the standard layer. It replaced the original Krea 2 trainer (30 Sep 2026) once the two were shown
to train the same: the same model files and Preferences keys, ComfyUI-compatible kohya keys like the original, and
its own cache files (arch_id krea2drv - the cache layout differs from the original's, so its caches are rebuilt).
Facts are the original trainer's (src/fizgig/krea2/trainer.py - removed with the original family on 30 Sep 2026, in git history - utils.py, sampling.py), cited per value.
"""
from fizgig.training.optimizers import MUON_DEFAULT_ARGS
from fizgig.families.description import (
    GENERAL_NEGATIVE,
    FamilyDescription, LoRAFormat, ModelFile, SamplingSettings, SpeedLoRA, TextEncoderBuild,
)

_COMFY = "Comfy-Org/Krea-2"


def _preset(rank, lr=1e-4, adaptive=None, epochs=30, slider=False, mp="0.25"):
    """The original Krea 2 presets' values (lora_trainer_gui.py KREA2_BUILT_IN_PRESETS), in the standard layer's
    keys. adaptive=(min, max) turns Adaptive LR on."""
    lo, hi = adaptive or ("1e-4", "4e-4")
    return {
        "NETWORK_DIM": rank, "NETWORK_ALPHA": rank, "NETWORK_TYPE": "LoRA (standard)", "LEARNING_RATE": lr,
        "MAX_TRAIN_EPOCHS": epochs, "SAVE_EVERY_N_EPOCHS": 1, "SEED": 42, "FAMILY_SLIDER": slider,
        "ADAPTIVE_LR": adaptive is not None, "ADAPTIVE_LR_MIN": lo, "ADAPTIVE_LR_MAX": hi,
        "OPTIMIZER_TYPE": "muon", "OPTIMIZER_ARGS": MUON_DEFAULT_ARGS, "GRADIENT_ACCUMULATION": 1, "MAX_GRAD_NORM": 1.0,
        "DATASET_MEGAPIXELS": mp, "BLOCKS_SWAP": "Auto (detect from GPU)",
        "FAMILY_PRECISION": "Auto (fits your free VRAM)", "FAMILY_EMA": "0.98 (recommended)",
        "KREA2_LOSS_WATCH": True, "KREA2_PER_IMAGE_LR": True, "KREA2_AUTO_RECAPTION": False,
        "KREA2_WARMUP_LOOK": False,
        # a prompt slider's push strength: 3 on Krea 2 (Peter's slider tests, 1 Oct 2026; Qwen's is 2)
        "FAMILY_SLIDER_GUIDANCE": "3",
        "FAMILY_FAST_ID": False,
    }


KREA2 = FamilyDescription(
    key="krea2",
    trigger_attention=True,           # training maps' trigger-word map (an experiment)
    start_lr_bands=(("lora", 3e-5, 3e-4), ("slider", 7e-5, 6e-4)),
    masked_training=True,
    background_thinning=True,         # Background kept: krea2/driver.py training_loss (keep)
    batch_training=True,              # Batch size (Other Options): training_loss_batch, exact per picture
    batch_gb=(1.2, 2.0),            # GB each extra picture takes: fixed, per MP (batch 1 vs 3)
    arch_id="krea2drv",
    display_name="Krea 2",
    gui_label="Krea 2",
    lora_name_suffix="krea2",
    experimental=False,

    model_files=(
        ModelFile("krea2_raw_dit", "Krea 2 RAW DiT", True, _COMFY, "diffusion_models/krea2_raw_bf16.safetensors",
                  25.9, "The undistilled base the LoRA trains on.", role="dit"),
        ModelFile("krea2_vae", "Qwen-Image VAE", True, _COMFY, "vae/qwen_image_vae.safetensors", 0.25,
                  "16 latent channels, 8x.", role="vae"),
        ModelFile("krea2_text_encoder", "Qwen3-VL-4B text encoder", True, _COMFY,
                  "text_encoders/qwen3vl_4b_fp8_scaled.safetensors", 5.2,
                  "Used for caching only, then unloaded before training steps. fp8_scaled: 3.4 GB less VRAM than "
                  "bf16, virtually identical output.", role="text_encoder"),
        ModelFile("krea2_turbo_lora", "Turbo LoRA (previews)", False, _COMFY,
                  "loras/krea2_turbo_lora_rank_64_bf16.safetensors", 0.47,
                  "8-step previews on the training model.", role="speed_lora", fetch_optional=False),
        ModelFile("krea2_turbo_dit", "Turbo DiT (fp8, workbench previews)", False, _COMFY,
                  "diffusion_models/krea2_turbo_fp8_scaled.safetensors", 13.1,
                  "Optional: Repair Studio and LoRA Royale preview on it by default (8-step, "
                  "CFG-free); without it they use the Turbo LoRA on the RAW model.", role="preview_dit"),
    ),
    prefs_note=("💡 Already have these files for ComfyUI? Filling the paths in by hand works perfectly — the download "
                "button is a convenience, not a requirement. The first time you caption or train while online, Fizgig "
                "quietly fetches a few tiny helper files and keeps them, and from then on everything runs fully "
                "offline. Setting up a machine that will never see the internet? Paste a complete HuggingFace model "
                "folder into the text encoder field instead of a single file and nothing needs downloading at all."),
    # measured 21 Oct 2026 with scripts/check_te_builds.py against qwen3vl_4b_fp8_scaled; the int8 (convrot) builds,
    # Comfy-Org's and Huihui's, don't load in Krea 2's encoder loader
    text_encoder_builds=(
        TextEncoderBuild("bf16", _COMFY, "text_encoders/qwen3vl_4b_bf16.safetensors", 8.88,
                         "36f3ff447ef59201722e8f9ce6020c9819fdcfba6aa2608c4e09b1c0ce114e34", 0.99897),
        TextEncoderBuild("bf16 (Flux 3's copy)", "black-forest-labs/flux-3-image-klein-comfy",
                         "text_encoders/qwen3vl_4b_bf16.safetensors", 8.88,
                         "f0b24fc5c8d7c0ea6ca909da14c20af5cac53f22506be942c6c956f838b9630f", 0.99897),
        TextEncoderBuild("Huihui abliterated, fp8", "ahmed22xa/Huihui-Qwen3-VL-4B-Instruct-abliterated-comfy",
                         "Huihui-Qwen3-VL-4B-Instruct-abliterated-fp8_scaled.safetensors", 5.24,
                         "45fe15d359fbc6fe8773f24cebc34acedf5696d96d41a0c9a3039611ece3b866", 0.99532, variant=True,
                         note="an abliterated fine-tune of Qwen3-VL-4B (community build)"),
        TextEncoderBuild("Huihui abliterated, bf16", "ahmed22xa/Huihui-Qwen3-VL-4B-Instruct-abliterated-comfy",
                         "Huihui-Qwen3-VL-4B-Instruct-abliterated.safetensors", 8.88,
                         "03590b45adf6a071dd5de231d4e2b697355746e36ce2d9368b4c0587ba014cd2", 0.99573, variant=True,
                         note="an abliterated fine-tune of Qwen3-VL-4B (community build)"),
    ),
    text_encoder_label="Qwen3-VL-4B",
    vae_label="Qwen-Image VAE",

    latent_channels=16,               # Qwen-Image VAE z_dim 16
    spatial_factor=8,                 # 2 ** len(temperal_downsample)
    bucket_step=16,                   # VAE 8 x patch 2 (the original's RESOLUTION_STEPS)
    image_channels=3,
    native_megapixels=1.0,

    n_blocks=28,                      # SingleStreamDiT: 28 main blocks at width 6144
    block_prefix="blocks",
    block_note="The LoRA also covers the text-fusion stack and the input / timestep / output layers (264 Linears "
               "in all), as the original Krea 2 trainer does.",

    lora=LoRAFormat(
        key_template="lora_unet_blocks_{block}_{module}.{ab}.weight",
        down="lora_down", up="lora_up",
        block_modules=("attn.wq", "attn.wk", "attn.wv", "attn.gate", "attn.wo", "mlp.gate", "mlp.up", "mlp.down"),
        alpha_key="{prefix}.alpha",
        kohya=True,
        file_prefix="lora_unet_",
        note="kohya keys (module path with dots as underscores), as every Fizgig Krea 2 LoRA; ComfyUI reads them.",
        source="src/fizgig/krea2/trainer.py create_network(None, 'lora_unet', ...)",
    ),

    driver="fizgig.krea2.driver:Krea2Driver",
    modelspec_arch="Krea-2",
    implementation="https://github.com/krea-ai/krea-2",
    ema_default="0.98",               # the original's default (Peter's A/B, 9 Sep 2026)
    precisions=("int8", "nf4", "bf16"),
    auto_precisions=("int8", "nf4"),
    # Caption length (#472, measured 20 Dec 2026 on an RTX 4090, NF4, CAME, EMA, Native GQA, 24 pictures whose
    # captions differ only in length, peak reserved GB at 15 / 125 / 227 / 337 / 477 tokens): LoKR factor 8 at
    # 0.5 MP 13.7 / 14.2 / 15.0 / 15.8 / 16.5; from 15 to 477 tokens +2.8 GB at 0.25, 0.5 and 1.0 MP alike (0.61 GB
    # per 100 tokens, whatever the picture size); a rank-16 LoRA +1.9 GB at 0.5 and 1.0 MP (0.41). train_memory
    # with the adapter's own share is first passed near 310 tokens (LoKR, 0.25 MP: 14.6 planned), so the figures
    # cover 300. A bilingual caption of 250-400 tokens put a 16 GB card's LoKR run into system memory (3.4 -> 7-10
    # s/it) with nothing in the plan to say why
    caption_memory=(300, 0.41, 0.61),
    compiles=True,
    native_gqa=True,
    swap_ring_size=True,
    compile_hint=(
    "Auto (recommended) turns torch.compile on only when this run is long enough to repay it. "
    "It fuses the per-matmul quantise/dequantise work that bounds the INT8 and NF4 paths — "
    "2.0× per step on INT8 (0.59 → 0.29 s/step, matching OneTrainer) and 1.28× on "
    "NF4 (0.71 → 0.56) — but costs a ~90 s compile pause first, so a short run is SLOWER "
    "overall. Break-even is around 600 steps on INT8, 1200 on NF4. NF4 + compile still fits a 16 GB "
    "card (verified under a 13.5 GB cap). INT8 + compile fits from ~22 GB free: at high resolution "
    "the checkpoint automatically moves outside the compiled region, which keeps memory at eager "
    "levels (~18 GB at 1024px, measured ~27% faster than uncompiled). Requires Triton and, on "
    "Windows, a C++ compiler (VS Build Tools) — both located automatically. Never used with "
    "Blocks Swap, since swapping moves weights and compiled graphs assume they stay put."),
    preview_image=True,
    preview_checkpoint_sampling=SamplingSettings(
        "Turbo checkpoint", steps=8, cfg=1.0, sampler="euler", scheduler="simple", options=(("mu", 1.15),),
        note="The distilled Turbo: CFG-free, mu pinned at 1.15, as the original workbench.",
        source="the original Krea 2 workbench engine (removed with the original family)"),
    int8_attention=True,              # workbench renders: comfy-kitchen's INT8 attention
    activation_cache=True,            # Reuse unchanged blocks: step-1 replay, identical to a full render
    finetune=True,
    workbench=("repair", "profiler", "extract", "royale"),
    workbench_engine="fizgig.krea2.workbench:Krea2WorkbenchEngine",
    # the text-fusion boosts (15 Sep 2026, #137): the four text-fusion blocks at x2 / x3, everything else untouched.
    # Measured across several LoRAs, x3 lifted the detail metric ~72 -> ~77 and likeness 2-7 points on every LoRA but
    # an overtrained one, composition unchanged
    repair_presets=tuple((f"✨Text fusion ×{m}",
                          tuple((f"txt_{s}_{i}", float(m)) for s in ("lw", "rf") for i in range(2)))
                         for m in (2, 3)) + (
        ("✨Identity only", tuple((f"block_{i}", 1.0 if 8 <= i <= 19 else 0.0) for i in range(28)) +
         tuple((b, 0.0) for b in ("txt_lw_0", "txt_lw_1", "txt_rf_0", "txt_rf_1", "io"))),
        ("✨Look only (no identity)", tuple((f"block_{i}", 0.0) for i in range(8, 20))),
        ("✨Identity ×0.5", tuple((f"block_{i}", 0.5) for i in range(8, 20))),
    ),
    # Identity in blocks 8-19 (1 Jan 2027, RTX 4090, Ultra Fast preset at 0.25 MP, 30 epochs, AdaFace vs the photos).
    # The Profiler on three people's LoRAs: 8-11 alone gave 31-50% of the likeness, 12-15 40-42%, 16-19 22-29%, every
    # other group 0-13%; the bleed sits in the same blocks. Trained from scratch on 8-19 only, likeness at epochs
    # 20 / 30 vs every block: .655/.653 vs .657/.641 (53 photos), .544/.621 vs .523/.539 and, seed 43, .521/.550 vs
    # .575/.566 (24 photos), .597/.606 vs .554/.604 (24 photos). Narrower ranges learn slower: 12-19 .632/.493/.571
    # and 12-15 .541/.494/.561 at epoch 30; 10-19 .641/.559 on the first two, 10% faster than 8-19. Twelve other
    # blocks (16-27) reached only .540 on the first. INT8 steps: compiled 0.57 -> 0.38 s (1.5x), uncompiled 0.77 ->
    # 0.54 (1.4x); whole 30-epoch runs 1.3-1.4x. The subjects were three women.
    block_categories=tuple((f"block_{i}", "identity" if 8 <= i <= 19 else "look") for i in range(28)),
    identity_blocks=tuple(f"block_{i}" for i in range(8, 20)),
    # The original's measured 0.25 MP peaks (utils/capabilities.py: 5090, batch 1, rank 32; 0.42 GB saved per swapped
    # INT8 block) and the driver's measured growth to 1 MP on full-size photos (5090, rank 8, previews off): INT8
    # +2.9 GB (15.3 -> 18.2 GB whole-GPU; the original grows +2.6 on the same data), NF4 13.3 GB at 1 MP under a
    # 16 GB card. The original's +0.25 GB/MP under-plans 1 MP: INT8 + 16 swapped blocks ran out on a 12 GB card.
    # bf16: measured on the driver, rank 8, 0.25 MP, 26.0 GB; its 1 MP point carries INT8's growth.
    # NF4 at 1 MP is 15.0: rank 16 with previews on peaked 14.9 training / 15.2 previewing on a simulated 16 GB card
    # (#185, 11 Oct 2026) - the old 13.4 (rank 8, previews off) put 16 GB cards on NF4 at 1 MP and filled them;
    # INT8 + 16 swapped blocks peaked 12.7 / 12.9 on the same run
    # bf16 above 1 MP: 96 GB card - rank 16, adamw8bit, EMA 0.98, compiled with checkpointing
    # inside the graph, masked training on, previews included (higher of previews on/off: 29.7 vs 29.2 GB at
    # 1.05 MP). The old extrapolation predicted 29.1 / 30.8 / 32.8 GB at these sizes, within 0.6 GB.
    train_memory={"int8": (((0.25, 16.2), (1.0, 19.1)), 0.42), "nf4": (((0.25, 11.4), (1.0, 15.0)), 0.0),
                  "bf16": (((0.25, 26.0), (1.0, 28.9), (1.05, 29.7), (1.5, 31.1), (2.0, 32.4)), 0.84)},
    # without gradient checkpointing: reserved peaks, compiled, ranks 8-16, previews on, RTX PRO 6000 (24 Oct 2026 night; the 2.0 points on real 2 MP photos)
    train_memory_nogc={"int8": ((0.25, 23.2), (0.37, 26.8), (0.5, 30.4), (0.75, 37.6), (1.05, 44.9), (1.5, 57.7), (2.0, 69.9)),
                       "bf16": ((0.25, 34.4), (0.37, 38.1), (0.5, 41.8), (0.75, 49.2), (1.05, 56.9), (1.5, 69.8), (2.0, 82.4))},
    # partial checkpointing (quant.plan_partial_checkpointing): every block checkpointed (outside the graph), GB per
    # block without it = the larger of the half-off and all-off slopes; RTX PRO 6000, previews on, 24 Oct 2026
    train_memory_partial={"int8": (28, ((1.0, 18.2, 0.96), (1.5, 19.2, 1.38), (2.0, 20.4, 1.78)))},
    optimizers=("adamw8bit", "adamw"),
    # the original's Automagic setup (Peter, 17 Sep 2026): the 264 Linears converge at very different speeds, and the
    # text-fusion stack (under-trained by the recipe) is the minority one shared rate outvotes; a 16-step sign window
    # because batch one, logit-normal timesteps and bucketed resolutions make consecutive steps different problems,
    # so the default 8 reads that noise as overshoot (measured: the rate crawled 1e-6 -> 4.3e-6 in an epoch)
    optimizer_families=(("txtfusion", ("txtfusion.",)), ("attn", (".attn.",)), ("mlp", (".mlp.",))),
    automagic_sign_window=16,
    network_types=("lora", "lokr"),
    slider_training=True,
    slider_guidance=3.0,              # Peter's slider tests (1 Oct 2026): 3 on Krea 2, where Qwen's 2 pushes too little
    # Ultra mode (Peter, 1 Oct 2026): blocks 0-7 + the four text-fusion blocks. His Repair Studio surgery on slider LoRAs
    # (detail blocks and the I/O layers off) held up at strength 20 without distortion
    slider_ultra_blocks=tuple(f"block_{i}" for i in range(8)) + ("txt_lw_0", "txt_lw_1", "txt_rf_0", "txt_rf_1"),

    sampling=(
        SamplingSettings("RAW", steps=28, cfg=4.5, sampler="euler", scheduler="simple", negative_prompt=True,
                         note="The undistilled model: guided, ~28 steps.", source="src/fizgig/krea2/sampling.py"),
    ),
    speed_loras=(
        SpeedLoRA(
            name="Krea 2 Turbo LoRA (8-step)",
            repo=_COMFY,
            file="loras/krea2_turbo_lora_rank_64_bf16.safetensors",
            pairs_with="Krea 2 RAW",
            strength=1.0,
            settings=SamplingSettings("Turbo 8-step", steps=8, cfg=1.0, sampler="euler", scheduler="simple",
                                      note="mu pinned at 1.15, as the original previews.",
                                      options=(("mu", 1.15),),
                                      source="src/fizgig/krea2/trainer.py _render_prompt_set"),
            load_unmerged=True,
            pref_key="krea2_turbo_lora",
            source=f"https://huggingface.co/{_COMFY}",
        ),
    ),
    preview_speed_lora="Krea 2 Turbo LoRA (8-step)",
    preview_speed_steps=10,
    preview_small_card_cap=768,       # previews on a card under 20 GB: canvas capped to 768 px (#123)
    preview_speed_strength=0.7,       # Samples previews: Turbo 0.7, 10 steps, CFG 1 (Peter's setup)
    preview_steps=8,
    preview_cfg=1.0,
    preview_negative=GENERAL_NEGATIVE,
    text_cache_trim=True,
    preview_width=1024,
    preview_height=1024,

    presets=(
        ("✨ Krea 2 Ultra Fast (rank 8, adaptive LR)", _preset(8, adaptive=("2e-4", "4e-4"))),
        # Ultra Fast's recipe on the identity blocks only (see identity_blocks above)
        ("✨ Krea 2 Fast Identity Mode (rank 8) - for a person or character, ~1.5x faster",
         {**_preset(8, adaptive=("2e-4", "4e-4")), "FAMILY_FAST_ID": True}),
        ("✨ Krea 2 Standard (rank 32, full model)", _preset(32, epochs=64)),
        # Style: CAME at a fixed 5e-5, the MOSS-Image Style recipe (Peter, 28 Nov 2026): the style by epoch 20 on a
        # papercut set; it was Muon with Adaptive LR 5e-5 to 2e-4
        ("✨ Krea 2 Style (rank 16, 5e-5)", {**_preset(16, lr=5e-5, epochs=64), "OPTIMIZER_TYPE": "came",
                                           "OPTIMIZER_ARGS": ""}),
        # Slider: hot and short, as Qwen's and the experiment/slider-training branch's Krea 2 Slider (rank 8, 2e-4,
        # 0.5 MP). The loss watch and Adaptive LR are switched off for sliders by the trainer. 20 epochs: a happy/sad
        # prompt slider (16 practice pictures, guidance 2) was right at 20 and had turned +1 into an illustration by 25.
        ("✨ Krea 2 Slider (rank 8, 2e-4)", _preset(8, lr=2e-4, epochs=20, slider=True, mp="0.5")),
        # Fine-tune: the settings of the B300 / RTX 5090 comparison (8-9 Dec 2026, 2,102 paintings at 1 MP): what
        # picking Fine-tune sets (Adafactor at a constant 1e-5), 10 rotations, the loss watch off. On a card that holds
        # the whole model (a B300) a rotation is one epoch; a 32 GB card trains it in two halves, 2 epochs a rotation.
        ("✨ Krea 2 Fine-tune (1e-5)", {**_preset(4, lr=1e-5, epochs=12, mp="1.0"), "FAMILY_FT": True, "FAMILY_SLIDER": False,
                                       "OPTIMIZER_TYPE": "adafactor", "OPTIMIZER_ARGS": "", "ADAPTIVE_LR": False,
                                       "KREA2_LOSS_WATCH": False, "KREA2_PER_IMAGE_LR": False,
                                       "FAMILY_FT_ROTATIONS": "10", "FAMILY_FT_SAVE_EVERY": "1"}),
    ),
    notes=(
        ("Timesteps: logit-normal with a resolution-dependent shift (mu 0.5 at 256 image tokens to 1.15 at 6400), "
         "unweighted MSE on the flow-matching velocity.", "src/fizgig/krea2/trainer.py sample_krea2_timesteps"),
    ),
)
