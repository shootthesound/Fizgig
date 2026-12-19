# Fizgig v9.9.7: an Ideogram training crash fixed, and one set of sample prompts for a whole queue

**Ideogram 4.6: training no longer stops at the first step with the smaller download.** If you train from ComfyUI's int8 file (the "int8 build" Fizgig offers as the smaller download) on a card that needs block swap, the run stopped at step 0 with "Expected all tensors to be on the same device". That's fixed. Qwen Image 2.1 had the same fault with its int8 file and is fixed too. (#453, thanks @elen07zz and @tj5miniop)

**`{trigger}` in sample prompts.** Write `{trigger}` in a prompt on the Samples tab and each run puts its own trigger word there, so one set of prompts works for every run in a queue: for example `{trigger}, a woman in a garden`. It uses the trigger word saved for the folder on the Captions tab, or the word the folder's captions open with if none is saved. (#455, thanks @amoszach)

**Switching models keeps your preset.** Picking another model on the Training tab and coming back keeps the preset and settings you chose. It used to go back to the model's first preset. (#442, thanks @AlonDan)

**Studio remembers Render with.** The fast model or the full one: Studio opens on the one you last used, for each model. MiniMax H3's clip Width and Height also go up to 1920 now.

**A hint on Learning Rate.** The presets suit datasets of under 100 images. The Learning Rate box now says so, with the values to try for a bigger set. (#461, thanks @CognitiveDiffusion)

**Smaller fixes**
- **Resume:** after adding or removing pictures between a stop and a resume, the step count and "Left in epoch" start from the right place. (#460, thanks @rocketsvm)
- **Previews on older torch builds** render again; they were silently turned off for the run. (#464, thanks @rafa-br34)
- **Krea 2, Attention without padding:** compiled blocks no longer recompile for every caption length, so a run reaches full speed sooner. (#445, thanks @knoic)
- **Samples tab:** the Reference row hides for an Edit LoRA, which previews on its own Test photo. (#449, thanks @CoreyCorza)
- **Captions tab:** Find & Replace and Add text keep a caption file's line ends. A file holding several captions no longer gains blank lines between them on Windows.
- **Command line:** a prompts file or dataset file saved by Notepad or PowerShell as UTF-16, ANSI or "UTF-8 with BOM" now loads.

**To update:** run the updater as usual.
