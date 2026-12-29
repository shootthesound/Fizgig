# Fizgig v10.0.1: new AMD installs work again

**AMD: the installer finishes again.** Since 17 December a new AMD install, on Linux or Windows, stopped with `The wheel is invalid: Invalid entry point name in [console_scripts]: "amdclang++"`. The newest uv (0.14), the tool that downloads the packages, refuses AMD's ROCm package. The installers now stay on the version before it. If yours stopped there, run `git pull` in the Fizgig folder and then the AMD installer again. An AMD install that already works isn't affected. (#482, thanks @shuiAImo)

This release also brings together the fixes made since Fizgig 10.

**Training**
- **MiniMax H3 and H3 Image:** changing a caption during a run no longer stops it on a 16 GB card. If there's too little system memory for the text encoder, the run carries on with the caption it started with and says so. Runs with previews on cards under 27 GB also give back about 15 GB of system memory they used to hold to the end.
- **Edit LoRAs:** a caption changed during a run keeps its before picture. Qwen Image stopped at that pair, and SenseNova trained it without the before picture.
- **Fizgig LoRA Isolation:** captions and preview settings changed during a run keep the joined trigger words, so the likeness no longer drops out of the previews.
- **`{trigger}` in a preview prompt changed during a run** takes the same word as at Start. (#455, thanks @amoszach)
- **Several subjects or sub-folders:** a caption saved on the Captions tab during a run reaches the run, whichever of its folders the picture is in. (#477, thanks @CognitiveDiffusion)

**Captions and pictures**
- **Captioning models** load from the files you already have when your Hugging Face login has expired. (#474, thanks @hansolocambo)
- **Two pictures with the same name**, such as `photo.jpg` and `photo.png`: moving one out leaves the caption and mask for the other, and Image Prep gives each its own.
- **Stop during a queued caption job** holds the queue while the model is still loading, and says why.

**Downloads, pods and other computers**
- **Downloads from Fizgig** work with a name in any alphabet. (#479, thanks @monlex13)
- **Download a training folder, on a pod:** a stopped download carries on where it left off, zips made on a Mac open properly, a Hugging Face link can point to one file or to a folder with a space in its name, and two links with the same last name get a folder each.
- **LoRAs fetched from another computer's run** come across whatever their name, a file cut off on the way isn't kept, and a run trained again under the same name is fetched again.
- **Runs & outputs:** a finished run no longer stays "running", or goes missing from the list, on Windows.

**To update:** run the updater as usual.
