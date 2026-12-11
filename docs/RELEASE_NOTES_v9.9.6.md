# Fizgig v9.9.6: a better Ideogram training adapter, and Krea 2 fine-tuning on a B300

**Ideogram 4.6: a better training adapter.** I've felt for a long time that lower-rank training adapters do a better job, and this week I finally tested it properly. The new Ideogram adapter is rank 4, trained for 1,000 steps, and it beats the rank-16 one from 9.9.5: better likeness, more real skin texture and lighting that follows your prompt more closely. The updater downloads it and switches Ideogram over; your old file is left in place.

**How we got here.** A dozen adapters, each used to train the same character LoRA, then rendered on the same prompts and seeds and compared side by side:
- **Rank:** 32 (a community adapter), 16, 4 and 2. Every step down from 32 to 4 was better; rank 2 held up but was less consistent.
- **Training length:** 500, 1,000, 3,000 and 4,000 steps. Around 1,000 is the sweet spot; longer training adds a polished, retouched look.
- **Training data:** real images only, a third of the model's own renders, and two thirds. A third wins: with none the adapter drifts toward its own training images, and with too many the highlights burn out.
- **A control:** an adapter with random directions at the same strength. It gets about half the benefit, so the learned part matters.
- **The prompts:** close-up headshots, hard coloured lighting, storms, golden hour and poses, plus prompts with no trigger word to check the rest of the model was left alone.
- **How it was judged:** by eye first, backed by face-likeness scores and a skin-texture measure that ignores blown highlights, since shiny skin can pass for detail.

The recipe that came out of it: rank 4, about 1,000 steps, two thirds real images and one third the model's own renders. Adapters for other models will follow it.

**A Krea 2 fine-tune, measured on a B300 and an RTX 5090.** I fine-tuned Krea 2 on 2,102 public-domain paintings on both cards, and trained a LoRA on the same data. For a full fine-tune the B300 is a hell of a card: the same training took 49 minutes on it and 7.7 hours on an RTX 5090, and cost about 30% less. For a LoRA, a 5090 is the better buy. The pictures, times, costs and settings are in [the write-up](https://github.com/shootthesound/Fizgig/blob/master/docs/B300_FINETUNE.md). RunPod asked me to run this test and provided the GPU credits. They specifically asked for my own honest results and opinion, and offered none of their own. I chose the model, the data and the method, and the conclusions are mine, including where the B300 isn't the better buy.

**A Krea 2 Fine-tune preset.** Krea 2's presets now include **✨ Krea 2 Fine-tune (1e-5)**, the exact settings from those runs: Adafactor at a constant 1e-5, 1 megapixel, 10 rotations with a checkpoint after each. It runs on any card Krea 2 fine-tunes on; a card that holds the whole model, like the B300, trains it in one go.

**The B300 in the Pods tab.** When a B300 is free on RunPod and fits your filters, the list of cards to rent now shows it next to the best-value cards, with a note that it's the card for full fine-tunes. It used to sit behind Show all.

**It works for every model Fizgig fine-tunes.** Rent the B300, pick your model and load its own fine-tune preset (most models have one, named after the model); for Klein 9B, MiniMax H3 video and Qwen Image 2.1, pick Fine-tune under Kind of training. Fizgig uses the card's memory by itself. The write-up says what to adjust for your own data.

**To update:** run the updater as usual.
