# I fine-tuned Krea 2 on a B300. It's a hell of a card.

*RunPod asked me to run this test and provided the GPU credits. They specifically asked for my own honest results and opinion, and offered none of their own. I chose the model, the data and the method, and the conclusions are mine, including where the B300 isn't the better buy.*

For a full fine-tune, the B300 is a hell of a card, and a very cost-effective one. The same training that took an RTX 5090 nearly eight hours took the B300 49 minutes, and it cost less. For LoRAs it's a different story: stick with a 5090.

Here's what I did. I took 2,102 public-domain paintings and trained Krea 2 on them three ways in Fizgig:
- a full fine-tune on an NVIDIA B300;
- the same full fine-tune on an RTX 5090;
- a LoRA on the RTX 5090.

Then I rendered the same prompts and seeds on all of them.

![The comparison grid: six prompts across base Krea 2, the fine-tunes and the LoRA](assets/b300/hero-grid.jpg)

## The setup
- **The paintings:** 2,102 public-domain works from the Rijksmuseum, The Met, the National Gallery of Art and the Cleveland Museum of Art. Mostly 19th-century landscapes, seascapes, still lifes and townscapes. Small figures are fine; no portraits.
- **The captions:** they only describe what's in the picture. There's no trigger word and no "in the style of", so anything painterly the model picks up, it learned from the pictures themselves.
- **The software:** everything was trained and rendered in Fizgig, on the same version.

| Run | Card | Training | Time | Cost |
|---|---|---|---|---|
| Full fine-tune | B300 | 4,204 steps (2 epochs) | 49 min | about $7.60 |
| Same full fine-tune | RTX 5090 | 8,408 half-model steps (same training as the B300 at 4,204 steps) | 7.7 h | about $10.70 |
| Full fine-tune | B300 | 8,408 steps (4 epochs) | 1.6 h | about $15 |
| LoRA, rank 32 | RTX 5090 | 8,408 steps (4 epochs) | 4.3 h | about $6 |
| Full fine-tune | B300 | 63,060 steps (30 epochs) | 12.3 h | about $114 |

Times and costs are for training only, at RunPod's secure-cloud prices: $9.29 an hour for the B300 and $1.39 for the RTX 5090. One step is one painting. A 32 GB card has to train the model in two halves, so each of its steps trains half the model: the 5090's 8,408 half-model steps are the same training as the B300's 4,204 steps.

## Full fine-tunes: this is what the B300 is for
The same training, two full passes over the whole model, took **49 minutes on the B300 and 7.7 hours on the RTX 5090**. That's 9.4 times faster. And even at nearly seven times the hourly price, the B300 run came out about 30% cheaper.

It comes down to memory. The B300's 288 GB holds all of Krea 2 (12.9 billion parameters) at full precision and trains it in one go, at 0.7 seconds a step. A 32 GB card can't do that. It trains the model a piece at a time with the rest squeezed down to 4-bit, and each step takes over 3 seconds.

**Both cards learned the same thing.** Look at columns two and three of the grid: the same training on each card, and the pictures are nearly identical. So a 5090 can do a fine-tune of this scale. It just takes most of a day.

![The same training on a B300 and an RTX 5090](assets/b300/same-training-03-mountain-valley.jpg)

Where it really counts is the long run. I took the B300 to 63,060 steps (30 epochs) in 12.3 hours. On a 5090 that would be about five days. And the longer run was worth it. Landscapes and seas turned into paintings within two epochs, but the still life took about ten.

![A stormy sea from the B300 fine-tune at 63,060 steps](assets/b300/showpiece-06-stormy-sea-seed-1234.jpg)

## LoRAs: save your money, use a 5090
A rank-32 LoRA on the RTX 5090 took 4.3 hours and about $6 for 8,408 steps (4 epochs). The B300 only trains a LoRA about 17% faster, which is nowhere near enough to justify the price.

In the grid, the LoRA sits right beside the B300 fine-tune at the same 8,408 steps. The LoRA picks up the palette and the light, and keeps more of the base model's composition. The fine-tune changes the picture more deeply.

![B300 fine-tune and RTX 5090 LoRA at the same 8,408 steps](assets/b300/same-steps-06-stormy-sea.jpg)

So the honest advice: if you want a style on top of a model, train a LoRA on a 32 GB card. If you want to change the model itself, that's where the B300 earns its money.

## What the fine-tune actually learned
- **Painting subjects become 19th-century oil paintings:** storms, valleys, harbours, still lifes, cattle at sunset.
- **Modern scenes stay as photos.** A motorway, a container port or a wind farm still come out photographic. The model learned painting as a style it can call on, not a filter over everything. I checked that it's more than colour, too: recolouring the base model's renders to the paintings' palette looks nothing like the fine-tune.
- **"An oil painting of …" now means something.** Ask for one and you get the museum look rather than a generic one. The harbour in the last row of the grid shows it.
- **Nothing else broke.** A dog photo is still a photo, text is still readable, and an anime cat still works.
- **One quirk:** a plain "harbour at dawn" still comes out as a photograph, even after the long run. Ask for an oil painting and you get one.
- **Signatures:** paintings have them, so some renders now add a little painted signature in a corner. Putting "signature" in the negative prompt sorts that.

## Is it just copying the paintings?
No. I compared every render against all 2,102 training paintings with an image-similarity model (SigLIP).
- **The fine-tune at 63,060 steps (30 epochs):** the closest match scores 0.895, a stormy sea against a seascape in the training set. Side by side they share a genre and a mood, not a composition. Nothing scores above 0.90.
- **For reference:** the base model has never seen these paintings and still scores up to 0.80 against them.

## Try it yourself
- **The preset:** in Fizgig, pick Krea 2 on the Training tab and load **✨ Krea 2 Fine-tune (1e-5)**. It's the exact settings from these runs: Adafactor at a constant 1e-5 learning rate, 1 megapixel, a checkpoint every pass. On a B300, Fizgig trains the whole model at full precision in one go without you setting anything. The preset runs 10 passes; four already gets you a strong result, and you can raise Rotations for a longer run.
- **The card:** in Fizgig's Pods tab the B300 is in the list of cards to rent, or [deploy a B300 with Fizgig on RunPod](https://console.runpod.io/deploy?type=GPU&gpu=B300&count=1&template=bdrdew7hxw&ref=vkb387ep&utm_source=peter-neill&utm_medium=creator&utm_campaign=b300-supply-dec2026&utm_content=fizgig-krea2).
- **For a LoRA:** a 5090 is all you need.
- **To check my work:** the settings are below, and the [full list of paintings](assets/b300/training-paintings.csv) has every museum ID and caption. Renders are Krea 2 at 28 steps, CFG 4.5, euler / simple, 1024 × 1024, all on one RTX 5090. Every render is shown, with no re-rolls.

## It's not just Krea 2
I tested Krea 2, but the same goes for every model Fizgig fine-tunes. Rent the B300 from the Pods tab, pick your model, and load its own fine-tune preset:

- **Models with a built-in fine-tune preset:** MiniMax H3 Image, SDXL, Anima and Anima 2.9B, Z-Image Turbo and Base, Flux 3 Image Klein, MOSS-Image, Fibo 2.0, Vimoo 1.0 Lite, Ideogram 4.6 and ACE-Step 1.5 XL. Each one is named after its model, like ✨ MOSS-Image Fine-tune (1e-5).
- **Klein 9B, MiniMax H3 video and Qwen Image 2.1:** there's no preset yet, so pick **Fine-tune** under Kind of training. That sets the optimizer and learning rate for you.

Nothing else needs changing for the big card. Fizgig sees how much memory it has and trains as much of the model at once as fits; on a B300 that's usually all of it. The two things worth adjusting to your own data:

- **Rotations:** how many full passes the model gets. A rotation trains every part of the model once. (On the B300 a rotation and an epoch are the same thing, because the whole model fits in memory at once. On a smaller card the model is trained a piece at a time, so one rotation takes several epochs: two for Krea 2 on an RTX 5090.) More pictures need fewer rotations; start with the preset's number and look at the previews.
- **Target megapixels:** 1 MP is what I used here. Lower is faster and cheaper.

These numbers are from Krea 2. Other models will differ, but the reason the B300 is quick, holding the whole model in memory at once, applies to all of them.

## More pictures
From the B300 fine-tune at 63,060 steps (30 epochs):

![A mountain valley in storm light](assets/b300/showpiece-03-mountain-valley-seed-42.jpg)
![A winter townscape with skaters on a frozen canal](assets/b300/showpiece-04-winter-canal-seed-42.jpg)
![Cattle grazing by a river at sunset](assets/b300/showpiece-05-cattle-seed-42.jpg)
![An oil painting of a quiet harbour at dawn](assets/b300/showpiece-20-oil-painting-harbour-seed-1234.jpg)
![An oil painting of a still life](assets/b300/showpiece-21-oil-painting-still-life-seed-1234.jpg)

The same training on two cards:

![Stormy sea: B300 and RTX 5090 fine-tunes](assets/b300/same-training-06-stormy-sea.jpg)
![Cattle: B300 and RTX 5090 fine-tunes](assets/b300/same-training-05-cattle.jpg)

The fine-tune and the LoRA at the same 8,408 steps:

![Mountain valley: B300 fine-tune and RTX 5090 LoRA](assets/b300/same-steps-03-mountain-valley.jpg)
![Winter canal: B300 fine-tune and RTX 5090 LoRA](assets/b300/same-steps-04-winter-canal.jpg)

Close up, at 1:1:

![Stormy sea, 1:1 crops](assets/b300/crops-06-stormy-sea.jpg)

## Settings in full

### Software
- Fizgig master at commit `3c3e95c8` (8 Dec 2026) for training and for every comparison render.
- Krea 2 files, checked byte for byte against Comfy-Org's Krea 2 repository (SHA-256):
  - RAW DiT `f99bb0ff…`
  - VAE `a70580f0…`
  - Turbo LoRA `db8c5bae…` (used only for the in-training previews, not for the comparison renders)
  - Text encoder `qwen3vl_4b_fp8_scaled.safetensors` `54bd5144…` (Comfy-Org's standard file)

### Data
- 2,102 public-domain (CC0) paintings: Rijksmuseum 583, The Met 574, National Gallery of Art 503, Cleveland Museum of Art 442.
- Subjects: landscapes 1,139, still lifes 451, seascapes 227, animals 80, townscapes 64, other 141. Small figures allowed; no portraits.
- Captions describe the contents only (Qwen3-VL). No trigger word, and no caption says "in the style of". 156 mention "painting" in passing.
- Trained at about 1 megapixel, aspect-ratio buckets.
- Full list with museum IDs and captions: [training-paintings.csv](assets/b300/training-paintings.csv).

### Training runs
| Run | Card (RunPod secure cloud) | Settings | Speed | Time | Cost |
|---|---|---|---|---|---|
| Full fine-tune, 63,060 steps (30 epochs) | B300 ($9.29/h) | Adafactor, LR 1e-5 constant, the whole model in bf16 in one window | 0.70 s/step, 24.6 min/epoch | 12.3 h | about $114 |
| Full fine-tune, 8,408 half-model steps (same training as the B300 at 4,204 steps) | RTX 5090 ($1.39/h) | Adafactor, LR 1e-5 constant, two windows with a 4-bit frozen trunk | 3.0-3.4 s/step | 7.7 h | about $10.70 |
| LoRA, 8,408 steps (4 epochs) | RTX 5090 ($1.39/h) | Standard, rank 32, Muon, LR 1e-4 | 1.79 s/step | 4.3 h | about $6 |

- One step is one painting; an epoch is 2,102 steps. The B300 checkpoints shown: 4,204 steps (2 epochs, 49 min), 8,408 steps (4 epochs, 1.6 h) and 63,060 steps (30 epochs).
- The B300 at 4,204 steps and the RTX 5090 at 8,408 steps are the same amount of training: two full passes over every part of the model. The 5090 trains the model in two halves, so it needs twice the steps.
- Times and costs are training only; setup, downloads and caching are left out.

### Comparison renders (every column the same)
- One RTX 5090, bf16, no block swap.
- Krea 2 RAW sampling: 28 steps, CFG 4.5, euler / simple, 1024 x 1024.
- Fizgig's default negative prompt: "blurry, low detail, noisy, washed out, oversaturated, distorted anatomy, extra limbs, duplicate objects, text, watermark, logo, frame, cropped subject, flat lighting, muddy colors".
- Seeds 1234, 42 and 777. Every render is shown, with no re-rolls. Seeds aren't bit-identical across GPU types.
- LoRA strength 1.0.
- 21 prompts:
  - 1-6 in the paintings' world;
  - 7-12 modern scenes the paintings never show;
  - 13-17 checks (a dog photo, the same dog without "photograph", readable text, an old man, an anime cat);
  - 18-21 "an oil painting of ..." versions of 7, 11, 1 and 2.

### Checks
- **Copy check:** each render's nearest training painting by SigLIP image similarity.
  - The B300 renders at 63,060 steps (30 epochs) peak at 0.895 (all three stormy-sea seeds), with none above 0.90. Base Krea 2, which never saw the paintings, scores up to 0.80.
  - The closest pairs, checked by eye, share genre and mood, not composition.
- **Colours-only control:** the base renders of the modern prompts recoloured to the paintings' average palette (Reinhard transfer), beside the fine-tune.
