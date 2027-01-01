# Fizgig v10.0.2: Krea 2 Fast Identity Mode, and a test set for LoRA Isolation

**Krea 2: Fast Identity Mode.** For a person or character, Fizgig can now train only the blocks that hold the likeness (8-19 of 28). Each step is about 1.5x faster, and in our tests on three people the likeness matched training every block. Pick the **✨ Krea 2 Fast Identity Mode (rank 8)** preset, or tick it under Training Parameters. Leave it off for a style or concept. Studio and the Profiler now colour Krea 2's blocks by what they do, Studio has **✨Identity only**, **✨Look only** and **✨Identity ×0.5** presets, and Extract has an Identity mode for Krea 2.

**LoRA Isolation: a ready-made test set.** One button on the Subjects card makes a dataset of two people with captions and masks, then fills in the training folder, settings and sample prompts for your model. Use it to see what Isolation should give you before you train your own. Its pictures are stills taken from video, so that the one set can test both video models and image models. For the best quality from LoRA Isolation on an image model, train on real photos. [The guide](https://github.com/shootthesound/Fizgig/blob/master/docs/ISOLATION_TEST_SET.md) shows what to look for and when.

**LoRA Isolation trains video clips on the video models.** On MiniMax H3, each person's clips were left out of the run and only their photos trained. They now train too, and a folder of only clips works. If someone has fewer than 16 photos, sharp front-facing frames from their clips fill the side-by-side pictures. If you trained people from clips with Isolation, train them again. (#481, thanks @ktaewooz)

**SDXL: V-Pred checkpoints such as NoobAI V-Pred train and preview.** Fizgig reads the type from the checkpoint. If a merge has lost its marker, set **Prediction Type** on the Training tab. (#483, thanks @kisuka)

**Training**
- **MiniMax H3:** the clip decoder loads in about a third of the time and reserves up to 12 GB less system memory.
- **MOSS-Image** trains with ComfyUI's 4-bit text encoder on AMD installs. (#485, thanks @shuiAImo)
- **The Training tab counts only what the model trains on,** so clips no longer count as pictures for a picture model. (#486, thanks @spaghettified26)
- **Start's checks** name the pictures a run leaves out because they have no caption file, in every subject's folder.
- **Krea 2 and H3 Image** have measured memory figures above 1 MP. (#484, thanks @spaghettified26)
- **Per-image loss watch:** a run continued from an older save no longer counts the repeated epochs twice.
- **LoRA Isolation captions** say "a man", not "an man", for a subject captioned as "an old man".

**Studio**
- **Starting a run or the Profiler with a model loaded in Studio** no longer leaves Studio stuck on rendering and later runs waiting.
- **MOSS-Image:** Width and Height go up to 12288.
- **MiniMax H3 video:** Save repaired LoRA can replace the LoRA that's loaded, on Windows.

**Pictures, files and metadata**
- **Photos or folders with accents or Chinese letters in their path, on Windows:** Element boost, Make masks and Test face detection work with them.
- **AVIF photos** are seen by LoRA Isolation's side-by-sides, edit and slider pairs, Write captions, the Look Filter and Image Prep's size suggestion.
- **Tags and trigger words** are saved where LoRA managers look for them. To add them to an older LoRA, save it again on the Metadata tab. (#487, thanks @hansolocambo)
- **Download a training folder, on a pod:** a Hugging Face link to another version of a dataset downloads that version.

**To update:** run the updater as usual.
