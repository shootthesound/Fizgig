"""The per-image loss watch for described families: detect problem images, per-image LR, look-outlier warm-up and
auto-recaption, on the shared PerImageLossWatch (training/loss_logger.py).

This mirrors Krea 2's trainer integration (krea2/trainer.py) step for step - fresh-run cleanup, exclusion preflight,
look-outlier warm-up, resume replay from the run's own JSONL and the applied-captions ledger, and the between-epoch
caption repair. Stuck images are recaptioned by the shared captioner - Krea 2's Qwen3-VL-4B, the same model and
instructions as the Captions tab, for every family - and captions are re-encoded with the family's own driver.encode_text
into the family cache (cache.save_cond). The GUI's Problem Images window reads the same loss_log/ files as for Krea 2.
"""
import gc
import json
import logging
import os
import time
import traceback

import torch

logger = logging.getLogger(__name__)

def _picture_exts():
    from fizgig.dataset.image_dataset import IMAGE_EXTENSIONS      # every format the training set reads
    return tuple(dict.fromkeys(e.lower() for e in IMAGE_EXTENSIONS))


def _picture(folder, name, listings):
    """The training picture called `name` (its key's file name, no extension) in `folder`, matched as the dataset does:
    the extension in any case (IMG_0001.JPG: on Linux pods names are case-sensitive, and a lowercase guess missed
    it) and in every format training reads (.avif). listings: {folder: its file names}, filled on first use."""
    if folder not in listings:
        try:
            listings[folder] = sorted(os.listdir(folder))
        except OSError:
            listings[folder] = []
    have = {}
    for n in listings[folder]:
        stem, ext = os.path.splitext(n)
        have.setdefault((stem, ext.lower()), n)
    for ext in _picture_exts():
        if (name, ext) in have:
            return os.path.join(folder, have[(name, ext)])
    return ""


def _find_key(d, key):
    if isinstance(d, dict):
        if key in d:
            return d[key]
        for v in d.values():
            r = _find_key(v, key)
            if r is not None:
                return r
    elif isinstance(d, list):
        for v in d:
            r = _find_key(v, key)
            if r is not None:
                return r
    return None


def _folders(group, fallback=None):
    """{key prefix: folder} of the run's watched datasets (every block but the regularisation set's): the training
    folder's own pictures have no prefix, a sub-folder's or another subject's have theirs (ImageDataset.item_prefix)."""
    out = {}
    for ds in getattr(group, "datasets", None) or []:
        d = getattr(ds, "image_directory", None)
        if d and os.path.isdir(d) and not getattr(ds, "is_reg", False):
            out.setdefault(str(getattr(ds, "item_prefix", "") or ""), d)
    if not out and fallback:
        out[""] = fallback
    return out


def _items(group):
    """item_key -> ItemInfo over every watched training bucket (not the regularisation set's: its pictures are an
    anchor at their own fixed LR, never judged, throttled, excluded or recaptioned)."""
    out = {}
    for ds in group.datasets:
        if getattr(ds, "is_reg", False):
            continue
        bm = getattr(ds, "batch_manager", None)
        if bm is not None:
            for bucket in bm.buckets.values():
                for it in bucket:
                    out[str(it.item_key)] = it
    return out


def _caption_rules(group):
    """{item key: its dataset's caption_replace}: how the run reads that picture's caption (Fizgig LoRA Isolation's
    joined trigger word, "zwxem, a woman" -> "zwxemwoman"). A picture whose dataset has none is left out."""
    out = {}
    for ds in group.datasets:
        rules = getattr(getattr(ds, "datasource", None), "caption_replace", None)
        if rules and getattr(ds, "batch_manager", None) is not None:
            out.update((str(it.item_key), rules) for bucket in ds.batch_manager.buckets.values() for it in bucket)
    return out


def _before_pictures(group, items):
    """{item key: (its before-pictures, their recorded sizes)} for the edit pairs among `items` ({key: ItemInfo}): the
    pictures the text stage encoded with each caption, at the sizes its text cache recorded (cache.save_cond's
    reference_sizes - only an edit run writes them). None in place of the pictures when they can't be read now."""
    from safetensors import safe_open
    from fizgig.dataset.image_dataset import resize_image_to_bucket
    out = {}
    for ds in group.datasets:
        src, prefix = getattr(ds, "datasource", None), str(getattr(ds, "item_prefix", "") or "")
        if not getattr(src, "has_control", False):
            continue
        at = {prefix + os.path.splitext(os.path.basename(p))[0]: i for i, p in enumerate(src.image_paths)}
        for k in items:
            if k in out or k not in at:
                continue
            sizes = ""
            try:
                with safe_open(items[k].text_encoder_output_cache_path, framework="pt") as f:
                    sizes = (f.metadata() or {}).get("reference_sizes", "")
                if not sizes:
                    continue                             # a slider's pair: its caption is encoded on its own
                pics = src.get_image_data(at[k])[3]
                want = [tuple(int(n) for n in s.split("x")) for s in sizes.split(",")]
                if len(want) != len(pics):
                    raise ValueError(f"{len(pics)} before-picture(s), the run was cached with {len(want)}")
                out[k] = ([resize_image_to_bucket(c, wh) for c, wh in zip(pics, want)], sizes)
            except Exception:
                logger.warning(f"[caption-fix] '{k}': its before-picture could not be read", exc_info=True)
                out[k] = (None, sizes)
    return out


def _reg_keys(group):
    """The item keys of the run's regularisation set (dataset blocks marked is_reg)."""
    out = set()
    for ds in getattr(group, "datasets", None) or []:
        if getattr(ds, "is_reg", False) and getattr(ds, "batch_manager", None) is not None:
            for bucket in ds.batch_manager.buckets.values():
                out.update(str(it.item_key) for it in bucket)
    return out


class Watch:
    """The run's loss watch and the state around it. `watch` is None when every toggle is off."""
    reg = frozenset()                       # the regularisation set's keys (set per run in __init__)

    def __init__(self, output_dir, group, user_config, driver, *, log=False, per_image_lr=False, auto_recaption=False,
                 warmup_look=False, resume=False, start_epoch=0, te_path=None, trigger_word=None,
                 trigger_position="start", recaption_triggers=None, recaption_instruction=None, recaption_instruction_detailed=None,
                 captioner_path=None, recaption_task=None, recaption_task_detailed=None, recaption_revise=False):
        from fizgig.training.loss_logger import PerImageLossWatch, is_enabled as env_on
        self.output_dir, self.group, self.driver, self.te_path = output_dir, group, driver, te_path
        # Several captions per picture (#300): a fixed caption's every line is encoded, and auto-recaption swaps line 1
        self.multi_caption = any(getattr(ds, "multi_caption", False) for ds in getattr(group, "datasets", None) or ())
        self.trigger_word, self.trigger_position = trigger_word, trigger_position
        self.triggers = dict(recaption_triggers or {})     # another folder's own trigger word, by key prefix
        self.instr, self.instr_detailed = recaption_instruction, recaption_instruction_detailed
        self.revise = bool(recaption_revise)      # the first try corrects the caption there is (#244)
        self.recaptioned = {}
        self.failed = 0                     # epochs in a row whose new captions could not be encoded
        self.captioner_path = captioner_path
        self.watch = None
        self.reg = _reg_keys(group)         # the regularisation set's pictures: never recorded or judged
        if not resume:
            _cleanup(output_dir)
        elif start_epoch > 0:
            _rewind(output_dir, start_epoch)
        if auto_recaption and not (captioner_path and os.path.isfile(captioner_path)):
            logger.warning("[auto-recaption] needs the captioner (--captioner: the Krea 2 Qwen3-VL-4B text encoder "
                           "file) - off")
            auto_recaption = False
        if not (log or per_image_lr or auto_recaption or warmup_look or env_on()):
            self.auto_recaption = False
            return
        self.image_dir = _find_key(user_config, "image_directory")
        self.caption_ext = _find_key(user_config, "caption_extension") or ".txt"
        if not (self.image_dir and os.path.isdir(self.image_dir)):
            self.image_dir = None
        self.folders = _folders(group, self.image_dir)
        if self.folders and not self.image_dir:
            self.image_dir = next(iter(self.folders.values()))
        if auto_recaption and not self.image_dir:
            logger.warning("[auto-recaption] image_directory not found in the dataset config - auto-recaption off")
            auto_recaption = False
        self.auto_recaption = auto_recaption
        if auto_recaption:
            logger.info(f"[auto-recaption] ON - stuck images re-captioned in their own folders "
                        f"({len(self.folders)}: {', '.join(self.folders.values())})"
                        + (f" (trigger: '{trigger_word}')" if trigger_word else ""))
            first = recaption_task or ("an instruction given on the command line" if recaption_instruction
                                       else '"Training caption" (as shipped)')
            second = recaption_task_detailed or ("an instruction given on the command line"
                                                 if recaption_instruction_detailed else '"Exhaustive detail" (as shipped)')
            logger.info(f"[auto-recaption] first try: {first}"
                        f"{', correcting the caption the picture has' if self.revise else ''}; second try: {second} "
                        f"(Captions tab instructions)")
        self.watch = PerImageLossWatch(output_dir, apply_lr=per_image_lr, write_jsonl=True,
                                       dataset_dir=self.image_dir, caption_ext=self.caption_ext,
                                       family=self.driver.description.key, folders=self.folders)
        keys = set(_items(group))
        self.watch.preflight(keys)
        logger.info(f"[loss-watch] per-image loss watch ON (per_image_lr={per_image_lr})")
        if warmup_look:
            self._warmup(keys)
        if resume and start_epoch > 0:
            self._resume(start_epoch)

    # ---- setup helpers -------------------------------------------------------------------------------
    def _warmup(self, keys):
        """Each folder's own Look Filter scores (a sub-folder or subject scanned on its own); a folder not scanned
        simply has no warm-up."""
        found, use = 0, set()
        folders = getattr(self, "folders", None) or {"": self.image_dir or ""}
        for prefix, folder in folders.items():
            path = os.path.join(folder, "fizgig_look_scores.json")
            try:
                with open(path, encoding="utf-8") as f:
                    look = json.load(f)
            except FileNotFoundError:
                if len(folders) > 1:
                    logger.info(f"[look-warmup] {folder}: no Look Filter scan - no warm-up for its pictures")
                continue
            except Exception as e:
                logger.warning(f"[look-warmup] could not load {path} ({e}) - no warm-up for its pictures")
                continue
            found += 1
            use |= _warmup_keys(keys, look, prefix)
        if not found:
            logger.warning("[look-warmup] fizgig_look_scores.json not found in the dataset folder - run the Look "
                           "Consistency Filter (Image Prep tab) first; warm-up off this run")
        if use:
            self.watch.set_warmup_keys(use)

    def _resume(self, start_epoch):
        resets = {}
        try:
            with open(os.path.join(self.output_dir, "loss_log", "caption_updates_applied.json"),
                      encoding="utf-8") as f:
                for k, info in json.load(f).items():
                    for e in (info if isinstance(info, list) else [info]):
                        att, auto = int(e.get("attempt", 0) or 0), bool(e.get("auto"))
                        if auto:
                            self.recaptioned[k] = max(self.recaptioned.get(k, 0), att)
                        resets.setdefault(k, []).append((int(e.get("epoch", 0) or 0), att, auto))
        except Exception:
            pass
        self.watch.resume_from_jsonl(up_to_epoch=start_epoch, resets=resets)

    # ---- per step --------------------------------------------------------------------------------------
    def excluded(self, batch):
        """The step is skipped: its picture is excluded (a batch's: every one of them)."""
        keys = batch.get("item_keys")
        if self.watch is None or self._reg_only(keys):
            return False
        if isinstance(keys, (list, tuple)) and len(keys) > 1:
            return all(self.watch.is_excluded([str(k)]) for k in keys)
        return self.watch.is_excluded(keys)

    def multiplier(self, batch):
        keys = batch.get("item_keys")
        return self.watch.multiplier(keys) if self.watch is not None and not self._reg_only(keys) else 1.0

    def observe(self, epoch, step, batch, t, loss):
        if self.watch is not None and not self._reg_only(batch.get("item_keys")):
            self.watch.observe(epoch=epoch, step=step, item_keys=batch.get("item_keys"), timestep=t, loss=loss)

    def _reg_only(self, keys):
        """Every picture of the step is a regularisation one (the watch leaves those alone)."""
        keys = [str(k) for k in (keys if isinstance(keys, (list, tuple)) else [keys]) if k is not None]
        return bool(self.reg) and bool(keys) and all(k in self.reg for k in keys)

    # ---- Batch Size above 1: each picture its own weight and record, as its own step would have them (the driver
    # hands back each picture's loss, info["per"] - the idea from @Murf-Code) ------------------
    def weigh(self, info, keys, reg_keys=(), reg_mult=1.0):
        """(loss to backpropagate, the step's recorded loss, kept indices) for a batched step: each picture at its
        per-image LR / look warm-up (a regularisation picture at reg_mult), an excluded one at 0 and left out of the
        average and the records; None when the step has no per-picture losses."""
        per = info.get("per") if isinstance(info, dict) else None
        keys = [str(k) for k in keys or []]
        if per is None or len(keys) < 2 or int(per.shape[0]) != len(keys):
            return None
        raw = info.get("per_raw") or [float(x) for x in per.detach().float().cpu()]
        out = [self.watch is not None and k not in self.reg and self.watch.is_excluded([k]) for k in keys]
        kept = [i for i, o in enumerate(out) if not o]
        mult = [0.0 if out[i] else float(reg_mult) if reg_keys and k in reg_keys else
                (self.watch.multiplier([k]) if self.watch is not None else 1.0) for i, k in enumerate(keys)]
        if all(m == 1.0 for m in mult):
            scaled = per.mean()
        else:
            scaled = (per * torch.tensor(mult, device=per.device, dtype=per.dtype)).sum() / max(1, len(kept))
        return scaled, torch.tensor(sum(raw[i] for i in kept) / max(1, len(kept))), kept

    def observe_each(self, epoch, step, keys, ts, raw, kept):
        """One record per kept picture of a batched step, with its own t and raw loss."""
        if self.watch is None:
            return
        for i in kept:
            if str(keys[i]) in self.reg:     # a regularisation picture: not recorded
                continue
            self.watch.observe(epoch=epoch, step=step, item_keys=[str(keys[i])], timestep=float(ts[i]),
                               loss=float(raw[i]))

    # ---- epoch boundary --------------------------------------------------------------------------------
    def boundary(self, epoch, dit, device, parkable=True):
        """Reclassify, write problem_images.json, then apply queued caption edits and auto-recaptions."""
        if self.watch is not None:
            self.watch.epoch_boundary(epoch)
        try:
            self._captions(epoch, dit, device, parkable)
        except Exception:
            logger.warning("[caption-fix] caption repair failed this boundary - training continues", exc_info=True)

    def _captions(self, epoch, dit, device, parkable):
        path = os.path.join(self.output_dir, "loss_log", "caption_updates.json")
        processing = path + ".processing"
        updates = {}
        if os.path.exists(path):
            try:
                os.replace(path, processing)             # atomic claim: GUI edits made meanwhile land in a fresh file
                with open(processing, encoding="utf-8") as f:
                    updates = {str(k): str(v).strip() for k, v in json.load(f).items() if str(v).strip()}
            except Exception:
                logger.warning("[caption-fix] could not read caption_updates.json - skipping", exc_info=True)
                return
        auto = []
        if self.auto_recaption and self.watch is not None and self.image_dir:
            listings = {}
            for k in sorted(k for k, v in self.watch.verdicts.items() if v == "stuck"):
                if k in updates or self.recaptioned.get(k, 0) >= 2:
                    continue
                _p, folder, name = self.watch.where(k)
                p = _picture(folder, name, listings) if folder else ""
                if p:
                    auto.append((k, p, self.recaptioned.get(k, 0) + 1))
        if not updates and not auto:
            _remove(processing)
            return
        if not self.te_path:
            logger.warning("[caption-fix] caption work is pending but no --text_encoder was given; left queued")
            _requeue(path, processing, updates)
            return
        items = _items(self.group)
        todo = [(k, items[k], c, 0) for k, c in updates.items() if k in items]
        for k in updates:
            if k not in items:
                logger.warning(f"[caption-fix] '{k}' not in the training set - skipped")
        auto = [a for a in auto if a[0] in items]
        if not todo and not auto:
            _remove(processing)
            return
        logger.info(f"[caption-fix] epoch boundary {epoch}: {len(todo)} manual edit(s), {len(auto)} stuck image(s) "
                    f"to auto-recaption...")
        # an edit pair's caption is encoded together with its before-picture(s), as the text stage does it
        before = _before_pictures(self.group, {r[0]: items[r[0]] for r in todo + auto})
        unread = {k for k, (pics, _s) in before.items() if pics is None}
        if unread:
            logger.warning(f"[caption-fix] {len(unread)} edit pair(s) keep the caption they started with")
            todo, auto = [r for r in todo if r[0] not in unread], [r for r in auto if r[0] not in unread]
            if not todo and not auto:
                _remove(processing)
                return
        from fizgig.families import quant
        # room for the encoder: the driver's own park (H3), or the whole model on the CPU. A block-swapped model is
        # small enough to stay, unless the encoder has to see pictures
        tok = (self.driver.park_for(dit, device, self.driver.encoder_room_gb(self.te_path, references=bool(before)),
                                    "the new captions' text encoder") if parkable or before else None)
        park = parkable and tok is None
        if park:
            quant.move(dit, "cpu")
            gc.collect()
            torch.cuda.empty_cache()
        failed = False
        try:
            short = self.driver.encoder_ram_short(self.te_path, device, references=True) if before else ""
            if short:
                logger.warning(f"[caption-fix] {len(before)} edit pair(s) keep the caption they started with for this "
                               f"run: {short}. The new captions are saved with the pictures, and the next run uses "
                               f"them.")
                self.auto_recaption = self.auto_recaption and not auto        # don't caption them again every epoch
                todo, auto = [r for r in todo if r[0] not in before], [r for r in auto if r[0] not in before]
            if auto:
                todo += self._recaption(auto, items, device)
            if todo:
                self._encode(todo, before, device)
        except Exception:
            failed = True
            # as text: a log handler that keeps the record would keep the traceback, and the encoder it holds
            logger.warning("[caption-fix] the new captions could not be encoded - training continues\n"
                           + traceback.format_exc())
        finally:           # after the except: a failed encoder is held by its traceback until then
            gc.collect()
            torch.cuda.empty_cache()
            if tok is not None:
                self.driver.unpark(dit, device, tok)
            if park:
                quant.move(dit, device)
        if failed:
            self.failed += 1
            if self.failed < 2:        # tried once more: AI captions as if manual, no need to write them again
                logger.info("[caption-fix] trying them again after the next epoch")
                _requeue(path, processing, {**updates, **{k: c for k, _, c, a in todo if a > 0}})
                return
            logger.warning("[caption-fix] it failed twice: these pictures keep the caption they started with for this "
                           "run. The new captions are saved with the pictures, and the next run uses them.")
            self.auto_recaption = False
            _remove(processing)
            return
        if not todo:        # every stuck image failed to caption: nothing to re-encode, they retry next time
            _remove(processing)
            return
        self.failed = 0
        for k, _, _, attempt in todo:
            if attempt > 0:
                self.recaptioned[k] = max(self.recaptioned.get(k, 0), attempt)
        if self.watch is not None:
            for k, _, _, attempt in todo:
                self.watch.reset_key(k)
            for k, _, _, attempt in todo:
                if attempt >= 2:
                    self.watch.mark_incorrigible(k)
        _ack(self.output_dir, todo, epoch)
        _remove(processing)
        logger.info(f"[caption-fix] {len(todo)} caption(s) re-encoded - next epoch trains on the fixed text. "
                    f"Loss-watch history reset for: " + ", ".join(k for k, _, _, _ in todo))

    def _encode(self, todo, before, device):
        """Encode the new captions into the pictures' text caches, which the loader reads every step. todo: (key, item,
        caption, attempt) rows; before: the edit pairs among them (_before_pictures)."""
        from fizgig.dataset.image_dataset import caption_lines, text_cache_alt_path, text_cache_alts
        from fizgig.families import cache
        desc = self.driver.description
        te = (self.driver.load_reference_text_encoder if before else self.driver.load_text_encoder)(self.te_path, device)
        try:
            for k, item, cap, _a in todo:
                if k in before:
                    pics, sizes = before[k]
                    cond = self.driver.encode_text_with_references(te, [cap], [pics])[0]
                    item.caption = cap
                    cache.save_cond(desc, item, cond, sizes)
            rules = _caption_rules(self.group)     # read as the dataset reads it (Isolation's joined trigger word)
            jobs = []          # (item, None for its own cache or the line's path, text): one per caption line
            for _k, item, cap, _a in todo:
                if _k in before:
                    continue           # done above, with its pictures
                lines = (caption_lines(cap) or [cap]) if self.multi_caption else [cap]
                for pat, to in rules.get(_k, ()):
                    lines = [pat.sub(lambda _m, w=to: w, line) for line in lines]
                jobs += [(item, None if j == 0 else text_cache_alt_path(item.text_encoder_output_cache_path, j),
                          line) for j, line in enumerate(lines)]
            for i in range(0, len(jobs), 4):
                chunk = jobs[i:i + 4]
                for (item, alt, text), cond in zip(chunk, self.driver.encode_text(te, [t for _, _, t in chunk])):
                    if alt is None:
                        item.caption = text
                        self.driver.save_text_cache(item, cond)   # the loader reads this file every step
                    else:
                        cache.save_cond_file(desc, alt, text, cond, item.item_key)
            if self.multi_caption:     # a caption that lost lines: its old lines' caches go, or they'd still train
                for _k, item, cap, _a in todo:
                    keep = max(0, len(caption_lines(cap) or [cap]) - 1)
                    for extra in text_cache_alts(item.text_encoder_output_cache_path)[keep:]:
                        _remove(extra)
        finally:
            self.driver.unload_text_encoder(te)
            del te
            gc.collect()
            torch.cuda.empty_cache()

    def _recaption(self, auto, items, device):
        """Caption the stuck images with the shared captioner (Krea 2's Qwen3-VL-4B, loaded for the call and freed
        before the family's encoder loads). Writes each .txt and returns (key, item, caption, attempt) rows to
        re-encode. A captioner that does not fit the card turns auto-recaption off for the run.

        Only this model, loaded directly: the Captions tab's other captioners (fizgig/captioners/) never load in a run,
        so the training memory plans only ever fit around Qwen3-VL (the rule in fizgig/captioners/__init__.py)."""
        from fizgig.krea2.embedder import generate_caption
        from fizgig.krea2.utils import load_krea2_text_encoder
        try:
            enc = load_krea2_text_encoder(self.captioner_path, dtype=torch.bfloat16, device=device)
        except torch.OutOfMemoryError:
            logger.warning("[auto-recaption] off for the rest of this run: the captioner does not fit this card's "
                           "VRAM. Training continues; manual caption edits still apply.")
            self.auto_recaption = False
            gc.collect()
            torch.cuda.empty_cache()
            return []
        rows = []
        try:
            for k, img, attempt in auto:
                try:
                    instr = (self.instr_detailed if attempt >= 2 else self.instr) or None
                    prefix = self.watch.where(k)[0] or ""
                    trig = self.triggers.get(prefix, "") if prefix else self.trigger_word   # the picture's folder's
                    _p, folder, name = self.watch.where(k)
                    txt = os.path.join(folder, name + self.caption_ext)
                    now = _read_caption(txt)                 # the whole file as it is, before anything is written
                    revising = ""
                    if attempt == 1 and getattr(self, "revise", False):   # #244: correct the caption there is, not a new one
                        from fizgig.krea2.caption_text import drop_trigger, revise_instruction
                        revising = drop_trigger((now.splitlines() or [""])[0], trig)
                        if revising:
                            instr = revise_instruction(instr, revising)
                    # 160 tokens on the first try: room for the Detailed and Style tasks (a caption ends where it ends)
                    cap = generate_caption(enc, img, detailed=attempt >= 2, instruction=instr, max_new_tokens=160)
                    if trig:
                        cap = (f"{cap}, {trig}" if str(self.trigger_position) == "end" else f"{trig}, {cap}")
                    text = cap
                    try:
                        if getattr(self, "multi_caption", False) and now:
                            # several captions per picture: the new caption replaces the first line only, and the
                            # picture's other lines (yours) stay
                            rest = [ln for ln in now.splitlines() if ln.strip()][1:]
                            text = "\n".join([cap] + rest)
                        keep_before(folder, name, now, text)  # your caption, to put back from Edit caption
                        with open(txt, "w", encoding="utf-8") as f:
                            f.write(text)
                    except OSError:
                        logger.warning(f"[auto-recaption] could not write the .txt for {k} - this run is fixed, "
                                       "a future re-cache will use the old caption")
                    rows.append((k, items[k], text, attempt))
                    logger.info(f"[auto-recaption] {k} (attempt {attempt}/2"
                                f"{', detailed' if attempt >= 2 else ', corrected' if revising else ''}): \"{cap}\"")
                except Exception:
                    logger.warning(f"[auto-recaption] captioning failed for {k} - retry next "
                                   f"boundary", exc_info=True)
        finally:
            enc.to("cpu")
            del enc
            gc.collect()
            torch.cuda.empty_cache()
        return rows


def _read_caption(path):
    """A caption file as training reads it (UTF-16 and Windows-1252 too), stripped; "" when there is none."""
    try:
        from fizgig.dataset.image_dataset import decode_caption
        with open(path, "rb") as f:
            return decode_caption(f.read(), path).strip()
    except OSError:
        return ""


BEFORE_FILE = "fizgig_caption_history.json"


def keep_before(folder, name, before, after):
    """Keep a picture's caption before auto-recaption replaces it, in <folder>/fizgig_caption_history.json (with the
    pictures, so it outlives the run's own logs): {name: {"before": your caption, "after": the AI caption written}}.
    The first one is kept while the file still holds an AI caption; once you change it, that is the new "before"."""
    p = os.path.join(folder, BEFORE_FILE)
    try:
        with open(p, encoding="utf-8") as f:
            hist = json.load(f)
        if not isinstance(hist, dict):
            hist = {}
    except (OSError, ValueError):
        hist = {}
    old = hist.get(name) if isinstance(hist.get(name), dict) else None
    if old is not None and str(old.get("after", "")).strip() == str(before).strip():
        before = old.get("before", "")           # still the AI's caption: keep the one you wrote
    if not str(before).strip():
        return
    hist[name] = {"before": str(before).strip(), "after": str(after).strip()}
    try:
        with open(p + ".tmp", "w", encoding="utf-8") as f:
            json.dump(hist, f, indent=1, ensure_ascii=False)
        os.replace(p + ".tmp", p)
    except OSError:
        logger.warning(f"[auto-recaption] could not keep the earlier caption of {name} in {p}")


def caption_before(folder, name, now):
    """The caption you had before auto-recaption, while the file still holds the caption it wrote (else None)."""
    try:
        with open(os.path.join(folder, BEFORE_FILE), encoding="utf-8") as f:
            e = (json.load(f) or {}).get(name)
    except (OSError, ValueError, AttributeError):
        return None
    if isinstance(e, dict) and str(e.get("after", "")).strip() == str(now or "").strip() and e.get("before"):
        return str(e["before"])
    return None


def _warmup_keys(keys, look, prefix):
    """One folder's look outliers among the training keys (its Look Filter scores, named as in that folder)."""
    cut = look.get("cutoff")
    # Scores carry the embedder that made them (ArcFace / DINOv2 - different scales); the cutoff was computed on that
    # same scale when the scan ran, so it is used as is. Files from before the face backends have no "embedder" and
    # are ArcFace.
    emb = look.get("embedder_label") or look.get("embedder") or "ArcFace"
    if cut is None:
        logger.warning("[look-warmup] no cutoff in fizgig_look_scores.json (too few scored faces) - warm-up off")
        return set()
    outliers = {prefix + k for k, v in (look.get("scores") or {}).items() if isinstance(v, (int, float)) and v < float(cut)}
    gone, use = sorted(outliers - keys), outliers & keys
    if gone:
        logger.info(f"[look-warmup] {len(gone)} scored outlier(s) not in the dataset (moved via the Look "
                    f"Filter) - skipped")
    if use:
        logger.info(f"[look-warmup] {len(use)} look-outlier image(s) on LR warm-up x0.4 -> x1.0 "
                    f"({emb} scores, cutoff {float(cut):.2f})")
    return use


def _cleanup(output_dir):
    """Fresh run: clear the previous run's Problem Images artifacts; rotate (not delete) the research JSONL."""
    ll = os.path.join(output_dir, "loss_log")
    for f in ("problem_images.json", "problem_images.json.tmp", "caption_updates_applied.json",
              "caption_updates_applied.json.tmp", "caption_updates.json", "caption_updates.json.processing"):
        _remove(os.path.join(ll, f))
    jl = os.path.join(ll, "per_image_loss.jsonl")
    if os.path.exists(jl):
        try:
            os.replace(jl, jl + "." + time.strftime("%Y%m%d%H%M%S") + ".bak")
        except OSError:
            pass


def _rewind(output_dir, epoch):
    """A run continued from a state older than its log's end (stopped or crashed after its last save) trains those
    epochs again: their lines leave the per-image log, as they leave the loss graph's (training/step_log.py), or every
    later resume and the per-image charts would count both. A caption fixed after that state is still the picture's
    caption, so its fix moves back to the state's epoch and the resume starts that picture's history afresh there."""
    ll = os.path.join(output_dir, "loss_log")
    log = os.path.join(ll, "per_image_loss.jsonl")
    try:
        kept, dropped = [], 0
        with open(log, encoding="utf-8") as f:
            for line in f:
                try:
                    keep = int(json.loads(line)["epoch"]) <= epoch
                except (ValueError, KeyError, TypeError):
                    keep = False                         # cut short by the crash
                if keep:
                    kept.append(line if line.endswith("\n") else line + "\n")
                else:
                    dropped += 1
        if dropped:
            with open(log + ".tmp", "w", encoding="utf-8") as f:
                f.writelines(kept)
            os.replace(log + ".tmp", log)
    except FileNotFoundError:
        pass
    except OSError as e:
        logger.warning(f"[loss-watch] could not drop the epochs this run trains again from the per-image log ({e})")
    ledger = os.path.join(ll, "caption_updates_applied.json")
    try:
        with open(ledger, encoding="utf-8") as f:
            fixes = {k: (v if isinstance(v, list) else [v]) for k, v in json.load(f).items()}
        late = [e for v in fixes.values() for e in v if int(e.get("epoch", 0) or 0) > epoch]
        for e in late:
            e["epoch"] = epoch
        if late:
            with open(ledger + ".tmp", "w", encoding="utf-8") as f:
                json.dump(fixes, f, indent=2)
            os.replace(ledger + ".tmp", ledger)
    except FileNotFoundError:
        pass
    except (OSError, ValueError, AttributeError, TypeError) as e:
        logger.warning(f"[loss-watch] could not read this run's caption fixes ({e})")


def _remove(path):
    try:
        if os.path.exists(path):
            os.remove(path)
    except OSError:
        pass                     # the GUI may hold it open; it is consumed next boundary


def _requeue(path, processing, updates):
    """Put a claimed batch back, merged with anything the GUI queued meanwhile (newer edits win)."""
    if not updates:
        _remove(processing)
        return
    try:
        newer = {}
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                newer = json.load(f)
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            json.dump({**updates, **newer}, f, indent=2)
        os.replace(path + ".tmp", path)
        _remove(processing)
    except Exception:
        pass


def _ack(output_dir, todo, epoch):
    """Per-fix history per key (the GUI's row badge, and the resume replay's reset timeline)."""
    path = os.path.join(output_dir, "loss_log", "caption_updates_applied.json")
    applied = {}
    try:
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                applied = {k: (v if isinstance(v, list) else [v]) for k, v in json.load(f).items()}
    except Exception:
        applied = {}
    for k, _, cap, attempt in todo:
        applied.setdefault(k, []).append({"epoch": epoch, "caption": cap, "attempt": attempt, "auto": attempt > 0})
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(applied, f, indent=2)
        os.replace(path + ".tmp", path)
    except Exception:
        logger.warning("[caption-fix] could not write caption_updates_applied.json", exc_info=True)
