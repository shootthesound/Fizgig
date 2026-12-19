"""A Samples-tab prompt line: the prompt, then optional inline flags after " --" (kohya / AI-Toolkit style). Fizgig
reads one of them, the seed (--seed 77, or kohya's --d 77): that prompt renders on that seed every round, so prompts
in pairs (with and without the trigger word) can share one (#420). The other flags are dropped, as before."""
import re

_SEED = re.compile(r"(?:^|\s)--(?:seed|d)[\s=]+(\d+)\b")


def split_line(line):
    """(the prompt without its flags, its own seed or None)."""
    line = str(line or "").strip()
    m = _SEED.search(line)
    return line.split(" --")[0].strip(), (int(m.group(1)) if m else None)


_TRIGGER = re.compile(r"\{trigger\}", re.IGNORECASE)


def with_trigger(line, trigger):
    """A preview prompt with {trigger} replaced by the run's trigger word, so one set of prompts serves every run in
    a queue (#455). Without a trigger word the placeholder goes, and the comma and spaces that followed it."""
    line = str(line or "")
    if not _TRIGGER.search(line):
        return line
    trigger = str(trigger or "").strip().rstrip(",").strip()
    if trigger and trigger.lower() != "trigger_word":
        return _TRIGGER.sub(lambda _m: trigger, line)
    return re.sub(r"\s{2,}", " ", re.sub(r"\{trigger\}\s*,?\s*", "", line, flags=re.IGNORECASE)).strip()


def own_seeds(lines):
    """Each prompt's own seed (None = the Seed box's, counted up), or None when no line names one."""
    seeds = [split_line(ln)[1] for ln in lines]
    return seeds if any(s is not None for s in seeds) else None


def seed_at(seed, i):
    """The i-th prompt's seed: from a per-prompt list, else the Seed box's number plus i."""
    if isinstance(seed, (list, tuple)):
        return int(seed[i]) if i < len(seed) else int(seed[-1]) + i - len(seed) + 1
    return int(seed) + i


def round_seeds(seed, own, n):
    """This round's seeds: the run's seed (already a random one when the Seed box is 0) when no prompt has its own,
    else one per prompt - a prompt's own, or the run's seed plus its line number."""
    if not own:
        return seed
    return [int(own[i]) if i < len(own) and own[i] is not None else int(seed) + i for i in range(n)]
