# Fizgig v9.9.8: saved caption instructions, and Revise for captions you already have

**Save your caption instructions under a name.** On the Captions tab, **Edit instructions…** for an AI caption task now has a Saved instructions row: **Save as…** keeps what's in the box under a name of your own, and **Load** puts a saved one back in the box for any task and any captioner that follows instructions. **Rename…** and **Delete** are beside it. Your instructions are kept as plain text files in `user_data/presets/caption_instructions`, so they can be copied to another machine. (#461, thanks @CognitiveDiffusion)

**Revise captions instead of starting again.** Tick **Revise each file's existing caption** and a captioner that follows instructions is handed the caption each file already has, and corrects it against the picture: what's wrong is fixed and what's right is kept. A file with no caption yet is captioned from scratch. It's on for Qwen3-VL and JoyCaption; a tagger has nothing to revise. (#466, thanks @CognitiveDiffusion)

**Smaller fixes**
- **Picture viewer:** a double-click on a picture zooms to 1:1 again. The first click was closing the viewer before the double-click could act. (#467, thanks @ClausMueller)
- **Per-image loss:** a run that trains clips, or clips and pictures together, shows each clip as a video in the per-image loss window. Clips used to read "(not in the training folder now)". (#468, thanks @b550mZ)
- **Presets:** a saved preset no longer carries the LoRA's name, so loading one into a new job keeps that job's own name. (#455, thanks @amoszach)
- **Saved instructions:** a name the disk won't take (far too long, or with a tab or line break) is refused in words.

**To update:** run the updater as usual.
