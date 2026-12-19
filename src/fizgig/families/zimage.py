"""Z-Image Turbo (Tongyi-MAI) through the standard layer: a 6B single-stream DiT (S3-DiT), Qwen3-4B text encoder, the
FLUX.1 VAE. Driver: zimage/driver.py. Experimental.

LoRAs train on Turbo itself with a frozen training adapter (off for previews and never in the saved file): Turbo is
distilled to 8 steps, and a plain LoRA on it undoes the distillation (blurry, washed-out renders at 8 steps).
Sources: the model card, Tongyi's reference code, ComfyUI's implementation, AI-Toolkit's adapter card, Oct 2026.
"""
import dataclasses

from fizgig.training.optimizers import MUON_DEFAULT_ARGS
from fizgig.families.description import GENERAL_NEGATIVE, FamilyDescription, LoRAFormat, ModelFile, SamplingSettings

_COMFY = "Comfy-Org/z_image_turbo"
_CARD = "https://huggingface.co/Tongyi-MAI/Z-Image-Turbo"
_OSTRIS = "ostris/zimage_turbo_training_adapter"
_BASE_COMFY = "Comfy-Org/z_image"
_BASE_CARD = "https://huggingface.co/Tongyi-MAI/Z-Image"


def _preset(rank, lr=1e-4, adaptive=None, epochs=30, mp="0.5", slider=False, adapter=True):
    # Qwen Image 2.1's preset set (Peter, 7 Oct 2026: "Qwen is a good model for the presets across the various modes"):
    # 0.5 MP, 30 epochs saved every epoch; adaptive=(min, max) turns Adaptive LR on (the run starts at the geometric
    # midpoint and the LR box is ignored), None trains flat at lr. Fused AdamW, as the driver guide asks of LoRA presets.
    lo, hi = adaptive or ("2e-4", "4e-4")
    return {
        "NETWORK_DIM": rank, "NETWORK_ALPHA": rank, "NETWORK_TYPE": "LoRA (standard)", "LEARNING_RATE": lr,
        "MAX_TRAIN_EPOCHS": epochs, "SAVE_EVERY_N_EPOCHS": 1, "SEED": 42,
        "ADAPTIVE_LR": adaptive is not None, "ADAPTIVE_LR_MIN": lo, "ADAPTIVE_LR_MAX": hi,
        "OPTIMIZER_TYPE": "muon", "OPTIMIZER_ARGS": MUON_DEFAULT_ARGS, "GRADIENT_ACCUMULATION": 1, "MAX_GRAD_NORM": 1.0,
        "DATASET_MEGAPIXELS": mp, "BLOCKS_SWAP": "Auto (detect from GPU)",
        "FAMILY_PRECISION": "Auto (fits your free VRAM)", "FAMILY_TRAINING_ADAPTER": adapter,
        "FAMILY_EMA": "0.98 (recommended)",
        "KREA2_LOSS_WATCH": True, "KREA2_PER_IMAGE_LR": False, "KREA2_AUTO_RECAPTION": False,
        "KREA2_WARMUP_LOOK": False, "FAMILY_FT": False, "FAMILY_SLIDER": slider, "FAMILY_FAST_ID": False,
        "FAMILY_SLIDER_GUIDANCE": "2",
    }


ZIMAGE = FamilyDescription(
    key="zimage",
    trigger_attention=True,           # training maps' trigger-word map (an experiment)
    start_lr_bands=(("lora", 3e-5, 4.5e-4), ("finetune", 1.7e-5, 3e-4), ("slider", 7e-5, 6e-4)),
    masked_training=True,
    background_thinning=True,         # Background kept: zimage/driver.py _kept_loss
    batch_training=True,              # Batch size (Other Options): training_loss_batch, exact per picture
    batch_gb=(0.45, 1.05),          # GB each extra picture takes: fixed, per MP (batch 1 vs 3)
    arch_id="zimageturbo",
    display_name="Z-Image Turbo",
    gui_label="Z-Image Turbo",
    lora_name_suffix="zit",
    aliases=("z-image", "z-image-turbo", "zimage"),
    experimental=True,

    model_files=(
        ModelFile("zimage_dit", "Z-Image Turbo DiT", True, _COMFY,
                  "split_files/diffusion_models/z_image_turbo_bf16.safetensors", 12.31, role="dit",
                  hint="Z-Image Turbo bf16 (ComfyUI's single file) - trained on and previewed with."),
        ModelFile("zimage_vae", "FLUX.1 VAE", True, _COMFY, "split_files/vae/ae.safetensors", 0.34, role="vae",
                  hint="The FLUX.1 autoencoder (ae.safetensors). Not the FLUX.2 VAE Klein uses.",
                  signature=("decoder.conv_in.weight", (512, 16, 3, 3))),
        ModelFile("zimage_text_encoder", "Qwen3-4B text encoder", True, _COMFY,
                  "split_files/text_encoders/qwen_3_4b.safetensors", 8.04, role="text_encoder",
                  hint="Used for caching only, then unloaded before training."),
        ModelFile("zimage_training_adapter", "Fizgig training adapter", False,
                  "ShootTheSound/Fizgig-Z-Image-Turbo-Training-Adapter",
                  "fizgig_z_image_turbo_training_adapter.safetensors", 0.07, role="training_adapter",
                  hint="Frozen during training, off in previews and saved LoRAs: keeps Turbo's 8-step look intact "
                       "while the LoRA learns. Against the adapter most people use: better likeness, better image "
                       "quality and better detail."),
    ),
    prefs_title="Model Paths (Z-Image Turbo)",
    text_encoder_label="Qwen3-4B",
    vae_label="FLUX.1 VAE",

    latent_channels=16,               # ae z_channels 16
    spatial_factor=8,
    bucket_step=16,                   # 8x VAE x 2x2 patches (the reference pads tokens to multiples of 32 itself)
    native_megapixels=1.0,            # card: 1024^2 class; ComfyUI template 1024x1024

    n_blocks=30,                      # transformer/config.json n_layers 30 (+ 2 noise and 2 context refiners)
    block_prefix="layers",
    block_note="30 identical single-stream layers (attention + SwiGLU MLP, per-layer AdaLN). The two noise and two "
               "context refiner layers ahead of them are not trained.",
    workbench=("repair", "profiler", "extract", "royale"),

    lora=LoRAFormat(
        key_template="diffusion_model.layers.{block}.{module}.{ab}.weight",
        down="lora_A", up="lora_B",
        block_modules=("attention.to_q", "attention.to_k", "attention.to_v", "attention.to_out.0",
                       "feed_forward.w1", "feed_forward.w2", "feed_forward.w3"),
        alpha_key="{prefix}.alpha",
        kohya=False,
        file_prefix="diffusion_model.",
        note="Diffusers module names under diffusion_model., as AI-Toolkit writes Z-Image LoRAs; ComfyUI slices "
             "to_q / to_k / to_v onto its fused attention.qkv and maps to_out.0 to attention.out.",
        source="ComfyUI comfy/lora.py model_lora_keys_unet Lumina2 branch + comfy/utils.py z_image_to_diffusers",
    ),

    driver="fizgig.zimage.driver:ZImageDriver",
    modelspec_arch="Z-Image-Turbo",
    implementation="https://github.com/Tongyi-MAI/Z-Image",
    training_adapter="zimage_training_adapter",
    # Fizgig lab A/B 6 Oct 2026 (170-photo character set, rank 16, 1e-4, 3000 steps, Turbo 8-step renders with the
    # adapter off, ArcFace vs the set): likeness at step 3000 none 54.8, AI-Toolkit v2 72.3, Fizgig 78.1 (ahead from
    # step 1500 on); Fizgig's keeps Turbo's own texture (detail vs the base render 0.97-1.07 on a no-trigger prompt,
    # AI-Toolkit's 1.3-1.45: oversaturated, glossy skin). Recipe as Qwen's adapter: rank 16 on attention + MLP of the
    # 30 layers, 7.6k real photos + 1k of Turbo's own renders (1 step in 3), 2000 steps, EMA.
    training_adapter_note=("Keeps Z-Image Turbo's 8-step look intact: frozen at 1.0 for every training step, off for "
                           "previews and never in your saved file. Without it Turbo LoRAs go soft and painterly."),
    ema_default="0.98",
    precisions=("bf16", "int8", "nf4"),
    # Measured 6 Oct 2026 (RTX PRO 6000, rank 16, fused AdamW, gradient checkpointing, training adapter on, a 1024^2
    # preview each epoch), peak GB including the preview, which sets it - training alone 13.7 / 15.0 (bf16), 8.8 / 10.0
    # (INT8), 7.0 / 8.1 (NF4) at 0.5 / 1 MP; s/step bf16 0.50 / 0.92, INT8 0.53 / 1.04, NF4 0.51 / 0.94. Per swapped
    # layer: its weights (~181M params: 0.36 GB bf16, 0.18 INT8).
    train_memory={"bf16": (((0.5, 17.1), (1.0, 17.2)), 0.36), "int8": (((0.5, 12.3), (1.0, 12.3)), 0.18),
                  "nf4": (((0.5, 10.0), (1.0, 10.1)), 0.0)},
    # without gradient checkpointing: reserved peaks, compiled, ranks 8-16, previews on, RTX PRO 6000 (24 Oct 2026 night; the 2.0 points on real 2 MP photos)
    train_memory_nogc={"int8": ((0.25, 14.5), (0.5, 19.9), (0.75, 26.2), (1.0, 31.6), (1.05, 33.0), (1.5, 43.1), (2.0, 54.4)),
                       "bf16": ((0.25, 19.2), (0.5, 24.3), (0.75, 30.4), (1.0, 35.7), (1.05, 37.0), (1.5, 46.7), (2.0, 57.6))},
    # partial checkpointing (quant.plan_partial_checkpointing): every block checkpointed (outside the graph), GB per
    # block without it = the larger of the half-off and all-off slopes; RTX PRO 6000, previews on, 24 Oct 2026
    train_memory_partial={"bf16": (30, ((1.0, 17.2, 0.62), (1.5, 17.4, 0.98), (2.0, 17.4, 1.35)))},
    optimizers=("adamw", "adamw8bit"),
    network_types=("lora", "lokr"),
    slider_training=True,             # photo pairs (training_loss diff weighting) or prompts (noise_latents / predict)
    # full fine-tune (families/ft.py, the driver's ft_spec): attention and MLP of the 30 layers on an NF4 trunk, the
    # training adapter frozen on top as for a LoRA; checkpoints keep ComfyUI's fused-qkv file layout
    finetune=True,
    ft_learning_rate=5e-5,            # the rate ticking Fine-tune sets (see the Fine-tune preset: weights ~3x Qwen's)
    # torch.compile (6 Oct 2026, RTX PRO 6000, 1 MP, rank 16, 20 photos, steady from epoch 3): checkpoint outside the
    # compiled layers - INT8 1.03 -> 0.69 s/step (1.49x, +0.3 GB), bf16 0.92 -> 0.78 (1.18x, +0.1 GB). Inside was a
    # little faster (0.62 / 0.75) but INT8 peaked +10 GB, so outside. Epoch 1 ~1.85 s/step while it compiles, plus a
    # recompile per new bucket shape; payback rounded up from ~50 (INT8) / ~130 (bf16) steps on one bucket.
    compiles=True,
    compile_boundary="outside",
    compile_fullgraph=False,
    compile_payback_steps={"int8": 300, "bf16": 600},
    compile_hint=("Auto (recommended) turns torch.compile on only when this run is long enough to repay it. On Z-Image "
                  "Turbo it is measured 1.49x per step on the INT8 base (1.03 -> 0.69 s/step at 1 MP) and 1.18x on "
                  "bf16 (0.92 -> 0.78), with almost no extra memory: the gradient checkpoint stays outside the compiled "
                  "layers. The first epoch runs slower while the layers compile, so Auto waits for runs longer than "
                  "about 300 steps on INT8 and 600 on bf16; NF4 is not compiled by Auto (On still compiles). Requires "
                  "Triton and, on Windows, a C++ compiler (VS Build Tools) - both located automatically. Never used "
                  "with Blocks Swap, since swapping moves weights and compiled graphs assume they stay put."),
    int8_attention=True,              # workbench renders through attend(); speed-up to be measured
    activation_cache=True,            # Reuse unchanged blocks: the 30 layers sit in one ModuleList, on_step every step
    helper_files=(("Tongyi-MAI/Z-Image-Turbo", ("tokenizer/*", "vae/config.json")),),

    sampling=(
        SamplingSettings("Turbo", steps=8, cfg=1.0, sampler="euler", scheduler="simple", options=(("shift", 3.0),),
                         note="8 steps, no CFG, shift 3 (the reference: 9 scheduler steps whose last is skipped).",
                         source=f"{_CARD}; Comfy-Org workflow_templates image_z_image_turbo.json"),
    ),
    preview_steps=8,
    preview_cfg=1.0,
    preview_negative=None,            # CFG-free
    workbench_follows_samples=True,   # the workbench previews as the Samples tab says (as Qwen 2.1)
    samples_cfg_free=True,            # Turbo samples at CFG 1 on a fixed schedule: CFG and the negative grey out
    preview_width=1024,
    preview_height=1024,

    presets=(
        # Qwen Image 2.1's modes, Qwen's values (its notes give the measurements behind each). The adapter A/B trained
        # rank 16 at a flat 1e-4, 1 MP, to likeness 78 by ~3000 steps on 170 photos.
        ("✨ Z-Image Turbo Fast (rank 8, adaptive LR)", _preset(8, adaptive=("2e-4", "4e-4"), mp="0.25")),
        ("✨ Z-Image Turbo Standard (rank 16, adaptive LR)", _preset(16, adaptive=("1e-4", "2e-4"))),
        # Style: flat, because style loss descends steadily and Adaptive LR climbs toward its ceiling there. CAME at
        # 5e-5, the MOSS-Image Style recipe (Peter, 28 Nov 2026): the style by epoch 10 on a papercut set; was Muon 1.5e-4
        ("✨ Z-Image Turbo Style (rank 16, 5e-5)", {**_preset(16, lr=5e-5), "OPTIMIZER_TYPE": "came", "OPTIMIZER_ARGS": ""}),
        # Slider: sliders run hot and short (rank 8, 2e-4)
        ("✨ Z-Image Turbo Slider (rank 8, 2e-4)", _preset(8, lr=2e-4, slider=True)),
        # full fine-tune, the training adapter on. Not the shared 1e-5: Z-Image's weights are ~3x larger (median |w| 0.082
        # vs Qwen 2.1 0.024 / Krea 2 0.029) and Adam moves each weight by ~the rate, so 1e-5 is a third of the relative
        # change - measured 7 Oct 2026 (Arcane, 341 frames, 0.5 MP, 10 rotations): 1e-5 left the picture unchanged,
        # 5e-5 learned the style, 1e-4 learned it fully and still clean.
        ("✨ Z-Image Turbo Fine-tune (5e-5)", {**_preset(16, lr=5e-5), "FAMILY_FT": True, "FAMILY_FT_ROTATIONS": "10"}),
        ("✨ Z-Image Turbo Fine-tune Strong (1e-4)", {**_preset(16, lr=1e-4), "FAMILY_FT": True,
                                                       "FAMILY_FT_ROTATIONS": "10"}),
    ),

    notes=(
        ("Train on Turbo with the training adapter active (AI-Toolkit's recipe); a LoRA trained without it breaks "
         "the distillation and renders soft at 8 steps.", f"https://huggingface.co/{_OSTRIS}"),
        ("Text: Qwen3-4B, the chat template with thinking on and the generation prompt, hidden_states[-2], real "
         "tokens only, at most 512.", "Tongyi-MAI/Z-Image src/zimage/pipeline.py"),
    ),
)


def _base_presets():
    # Turbo's modes and values without the training adapter (Base is not distilled, so there is nothing to keep)
    # except Style, which stays on Muon at 1.5e-4: Turbo's CAME at 5e-5 learned no style on Base (papercut set, 30
    # epochs, 28 Nov 2026)
    out = []
    for name, p in ZIMAGE.presets:
        p = {k: v for k, v in p.items() if k != "FAMILY_TRAINING_ADAPTER"}
        if name.startswith("✨ Z-Image Turbo Style"):
            name, p = "✨ Z-Image Base Style (rank 16, 1.5e-4)", {**p, **_preset(16, lr=1.5e-4)}
            p.pop("FAMILY_TRAINING_ADAPTER", None)
        out.append((name.replace("Z-Image Turbo", "Z-Image Base"), p))
    return tuple(out)


# Z-Image Base (Tongyi-MAI's undistilled Z-Image, 28 Jan 2026): the same S3-DiT as Turbo (transformer/config.json
# identical), so the same driver, VAE and text encoder. Trained on directly with no adapter (#261). Previews render on
# Turbo by default (the Samples tick), as people generate on Turbo, not Base (Peter, 29 Oct 2026); with it off they
# render on the Base as ComfyUI's template does (25 steps, CFG 4, shift 3, a negative prompt - Peter's pick over Tongyi's
# reference schedule, shift 6 and guidance 4 = CFG 5).
ZIMAGE_BASE = dataclasses.replace(
    ZIMAGE,
    key="zimage_base",
    trigger_attention=True,           # training maps' trigger-word map (an experiment)
    arch_id="zimagebase",
    display_name="Z-Image Base",
    gui_label="Z-Image Base",
    lora_name_suffix="zib",
    aliases=("z-image-base", "zimage-base", "zib"),
    model_files=(
        ModelFile("zimage_base_dit", "Z-Image Base DiT", True, _BASE_COMFY,
                  "split_files/diffusion_models/z_image_bf16.safetensors", 12.31, role="dit",
                  hint="Z-Image Base bf16 (ComfyUI's single file) - trained on. Tongyi's undistilled Z-Image: "
                       "the one to train on."),
        ModelFile("zimage_base_vae", "FLUX.1 VAE", True, _BASE_COMFY, "split_files/vae/ae.safetensors", 0.34,
                  role="vae", hint="The FLUX.1 autoencoder (ae.safetensors), the same file as Z-Image Turbo's.",
                  same_as="zimage_vae", signature=("decoder.conv_in.weight", (512, 16, 3, 3))),
        ModelFile("zimage_base_text_encoder", "Qwen3-4B text encoder", True, _BASE_COMFY,
                  "split_files/text_encoders/qwen_3_4b.safetensors", 8.04, role="text_encoder",
                  hint="The same file as Z-Image Turbo's. Used for caching only, then unloaded before training.",
                  same_as="zimage_text_encoder"),
        # the samples' model: a Base LoRA previewed where people use it (the Samples tick, on by default); never
        # trained. The same file as Z-Image Turbo's own DiT
        ModelFile("zimage_base_turbo_dit", "Z-Image Turbo DiT (previews)", False, _COMFY,
                  "split_files/diffusion_models/z_image_turbo_bf16.safetensors", 12.31, role="preview_dit",
                  fetch_optional=False, same_as="zimage_dit",
                  hint="Z-Image Turbo, the model most people generate with: training samples, Studio and LoRA Royale "
                       "render your Base LoRA on it (8 steps, no CFG). Never trained. The same file as Z-Image "
                       "Turbo's DiT. Untick it on the Samples tab for samples on the Base."),
    ),
    prefs_title="Model Paths (Z-Image Base)",
    modelspec_arch="Z-Image",
    training_adapter="",
    training_adapter_note="",
    helper_files=(("Tongyi-MAI/Z-Image", ("tokenizer/*", "vae/config.json")),),
    # off for Base: over 25 CFG steps the int8 attention kernel's approximation grows into another picture (17-33/255
    # from the training preview, which renders the plain way, and ComfyUI); without it they are identical (29 Oct 2026)
    int8_attention=False,
    not_offered={"int8_attention": "over 25 CFG steps its approximation grows into another picture (17-33/255; "
                                   "29 Oct 2026)"},
    sampling=(
        # ComfyUI's template (ModelSamplingAuraFlow 3, KSampler 25 steps CFG 4 res_multistep simple). The reference's
        # scheduler_config.json says shift 6.0 and its guidance 4 (pos + g * (pos - neg)) is CFG 5 here, 28-50 steps
        SamplingSettings("Base", steps=25, cfg=4.0, sampler="euler", scheduler="simple", options=(("shift", 3.0),),
                         negative_prompt=True,
                         note="25 steps, CFG 4, shift 3: ComfyUI's Z-Image Base template (it samples res_multistep).",
                         source=f"{_BASE_CARD}; Comfy-Org workflow_templates image_z_image.json"),
    ),
    preview_steps=25,
    preview_cfg=4.0,
    preview_negative=GENERAL_NEGATIVE,
    samples_cfg_free=False,
    # training samples on the Turbo checkpoint (the driver's park_for_preview / load_preview_checkpoint /
    # unpark_after_preview), on by default
    train_preview_checkpoint=True,
    preview_checkpoint_on=True,
    preview_checkpoint_tick="Use Z-Image Turbo for samples (set it in Preferences)",
    preview_checkpoint_steps_note="Base samples only - the Turbo samples use their own 8 steps, no CFG",
    preview_checkpoint_sampling=SamplingSettings(
        "Z-Image Turbo", steps=8, cfg=1.0, sampler="euler", scheduler="simple", options=(("shift", 3.0),),
        note="Turbo's own: 8 steps, no CFG, shift 3.", source=f"{_CARD}; Comfy-Org workflow_templates "
                                                              "image_z_image_turbo.json"),
    workbench_render_choice=True,     # Studio / Royale / Profiler: Turbo, or the Samples tab's Base
    preview_labels=(("checkpoint", "Previewed on Z-Image Turbo."),
                    ("base", "Previewed on the Base model. For a read closer to how people use it, preview on "
                             "Turbo.")),
    notes=(
        ("Z-Image Base trains as Turbo does, without the training adapter: it is the undistilled model.",
         _BASE_CARD),
        ("Text: Qwen3-4B, the chat template with thinking on and the generation prompt, hidden_states[-2], real "
         "tokens only, at most 512.", "Tongyi-MAI/Z-Image src/zimage/pipeline.py"),
    ),
)
ZIMAGE_BASE = dataclasses.replace(ZIMAGE_BASE, presets=_base_presets())
