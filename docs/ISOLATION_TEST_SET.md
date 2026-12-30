# A test set for Fizgig LoRA Isolation

[← Back to the README](../README.md) · [How LoRA Isolation works](LORA_ISOLATION.md) · [How to caption for it](MULTI_PERSON.md)

One button makes a dataset of two women that's ready to train: 24 photos each, with captions and masks. Use it to see what LoRA Isolation should give you, or to find out whether a weak result comes from your settings or your own photos.

## Make it and load it

1. On the **Training** tab, pick the model you want to test.
2. Open the **Subjects** card, then **Try it with a ready-made test set**.
3. Press **Make the test set**. It downloads about 100 MB and takes about two minutes, without using the GPU. If you stop it, or the download fails, press the button again and it carries on.
4. When it's done, Fizgig fills in the training folder, the Training settings and the sample prompts. If you changed something while it was working, press **Load the test set** instead.
5. Press **Start**.

The settings are the model's first built-in preset with 2 subjects, Fizgig LoRA Isolation and **Train on the parts your masks show** switched on. They replace what was on the Training tab for that model; **Put my settings back** brings yours back until you reload the page. To test another model, pick it and press **Load the test set**: the photos are made once.

## What to look for

- **Both women in one picture:** each keeps her own face. `vorlkwoman` is blonde with a headband, `thriskwoman` has dark hair tied back.
- **The bearded man between them** looks like neither.
- **"A woman" with no trigger word** looks like neither.

Two women take about 1.6 times the epochs of a man and a woman, so don't judge it early. In our run on MiniMax H3 (0.25 megapixels, 80 epochs, about 35 minutes of training on an RTX PRO 6000), the blonde woman was herself by epoch 50 and the dark-haired one only by epoch 60. If one person isn't there yet at the end, press **Continue** on the run's card in Runs & outputs and train on.

Every photo has a plain white background. The masks keep that out of the LoRA: without them, previews can drift towards plain white scenes.

## Or make it from a terminal

In the Fizgig folder on Windows:

```
venv\Scripts\python.exe src\fizgig\scripts\isolation_test_set.py D:\isolation-test --model krea2
```

Linux or a pod:

```
venv/bin/python src/fizgig/scripts/isolation_test_set.py ~/isolation-test --model krea2
```

- `--model` is the model you'll train: `krea2`, `klein`, `minimax`, `qwen_image21` and so on. `--help` lists them all.
- `--clips` adds 12 short clips per person, for a video model such as MiniMax H3. Clips train without masks.

Then, in Fizgig: choose the `vorlk` folder on **Start**, pick your model and the preset **Isolation test set** on **Training**, and load the prompt set **Isolation test set** on **Samples**. Choose the folder before the preset: a new folder resets the Subjects card.

## Where the pictures come from

They're cut from 24 clips of RAVDESS, downloaded from [its page on Zenodo](https://zenodo.org/records/1188976). Fizgig doesn't include or host them.

> Livingstone SR, Russo FA (2018) The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS): A dynamic, multimodal set of facial and vocal expressions in North American English. PLoS ONE 13(5): e0196391. https://doi.org/10.1371/journal.pone.0196391

The licence is [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/): non-commercial use only, with that credit, and anything made from it shared under the same licence. A `CREDITS.txt` in the folder says the same. These are real people: use the set to test training, and don't publish pictures or LoRAs of them.
