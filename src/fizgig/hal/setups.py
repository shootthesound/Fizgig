"""What is on a key deck: a SETUP is a JSON file of pages, and on each page which action (hal/keys.py) sits on which
key. Fizgig's own setups fit themselves to any grid of keys; a user's are saved by the editor (Preferences > Stream
Deck) in user_data/hal_decks/, one file each, and can be written or shared by hand:

    {"name": "My deck", "grid": [5, 3], "follow": true,
     "pages": [{"id": "home", "name": "Home", "tab": "",
                "keys": {"0,0": {"do": "status"}, "1,0": {"do": "tab", "to": "training"},
                         "4,2": {"do": "stop", "label": "STOP", "colour": "red"}},
                "dials": [{"do": "pages"}]}]}

A key's place is "column,row" from the top left. The first page is Home. tab: the Fizgig tab this page opens with
(follow: the deck changes page as you change tab)."""
import json
import os
import re
import threading

from fizgig.hal.keys import ACTIONS, DIALS, ICONS, TABS, TAB, colour

MAX_PAGES = 200                   # a big deck's setup on a small one runs to dozens of More pages
MOST_MORE = 60                    # More pages from one page
FIZGIG = ""                       # the key of Fizgig's own setup: nothing chosen


def _e(do, **o):
    return {"do": do, **o}


def _t(tab):
    return _e("tab", to=tab)


def _p(*n):
    return [_e("prompt", n=i) for i in n]


_ = None
# ---- Fizgig's own pages, 5 x 3: (id, name, the tab it opens with, keys row by row, dials) -----------------------------
_HOME = [_e("status"), _t("start"), _t("prep"), _t("captions"), _t("samples"),
         _t("training"), _t("outputs"), _t("profiler"), _t("studio"), _t("royale"),
         _e("preview"), _t("extract"), _t("pods"), _t("helpers"), _e("gpu")]
_TRAINING = [_e("home"), _e("status"), _e("loss"), _e("time_left"), _e("speed"),
             _e("start"), _e("pause"), _e("stop"), _e("sample_now"), _e("save_now"),
             _e("preview"), _e("gpu"), _e("queue"), _t("samples"), _t("outputs")]
_SAMPLES = [_e("home"), _e("status"), *_p(1, 2, 3),
            _e("sample_now"), _t("training"), *_p(4, 5, 6),
            _e("preview"), _e("older"), _e("newer"), *_p(7, 8)]
_STUDIO = [_e("home"), _e("studio_baseline"), _e("undo"), _e("redo"), _e("lucky"),
           _e("group_down"), _e("group"), _e("group_up"), _e("group_prev"), _e("group_next"),
           _e("studio_picture"), _e("freeze"), _e("slider_mode"), _e("studio_reset"), _e("studio_save")]
# ---- and 8 x 4 (the Stream Deck XL) -------------------------------------------------------------------------------------
_S8 = range(1, 8)
_HOME8 = [_e("status"), _e("loss"), _e("time_left"), _e("speed"), _e("gpu"), _e("gpu_memory"), _e("queue"), _e("clock"),
          _t("start"), _t("prep"), _t("captions"), _t("samples"), _t("training"), _t("outputs"), _t("studio"), _t("royale"),
          _t("profiler"), _t("refmod"), _t("extract"), _t("metadata"), _t("pods"), _t("helpers"), _t("prefs"), _e("sleep"),
          _e("preview"), _e("older"), _e("newer"), _e("start"), _e("pause"), _e("stop"), _e("sample_now"), _e("save_now")]
_TRAINING8 = [_e("home"), _e("status"), _e("step"), _e("loss"), _e("time_left"), _e("speed"), _e("gpu"), _e("gpu_memory"),
              _e("start"), _e("pause"), _e("stop"), _e("sample_now"), _e("save_now"), _e("queue"), _e("lora_name"), _e("clock"),
              *_p(1, 2, 3, 4, 5, 6, 7, 8),
              _e("preview"), _e("older"), _e("newer"), _t("samples"), _t("outputs"), _t("studio"), _t("royale"), _t("helpers")]
_SAMPLES8 = [_e("home"), _e("status"), _e("sample_now"), _e("save_now"), _t("training"), _t("outputs"), _t("royale"), _e("gpu"),
             *_p(*range(1, 17)),
             _e("preview"), _e("older"), _e("newer"), *_p(17, 18, 19, 20, 21)]
_STUDIO8 = [_e("home"), _e("studio_baseline"), _e("undo"), _e("redo"), _e("lucky"), _e("freeze"), _e("studio_reset"),
            _e("studio_save"),
            _e("group"), *[_e("slider_up", n=i) for i in _S8],
            _e("slider_mode"), *[_e("slider", n=i) for i in _S8],
            _e("studio_picture"), *[_e("slider_down", n=i) for i in _S8]]
# ---- a deck with fewer than 12 keys: what matters most first; the rest goes on to More pages -----------------------------
_HOME_S = [_e("status"), _e("start_pause"), _e("stop"), _e("preview"), _e("page", to="training"), _e("page", to="samples"),
           _e("page", to="studio"), _e("sample_now"), _e("save_now"), _e("loss"), _e("time_left"), _e("gpu"), _e("queue"),
           *[_t(t) for t in ("start", "prep", "captions", "outputs", "profiler", "royale")]]
_TRAINING_S = [_e("home"), _e("status"), _e("loss"), _e("preview"), _e("time_left"), _e("speed"), _e("start_pause"), _e("stop"),
               _e("sample_now"), _e("save_now"), _e("gpu"), _e("queue")]
_STUDIO_S = [_e("home"), _e("group"), _e("group_down"), _e("studio_picture"), _e("group_up"), _e("group_prev"), _e("group_next"),
             _e("undo"), _e("redo"), _e("lucky"), _e("freeze"), _e("slider_mode"), _e("studio_reset"), _e("studio_save")]

_D_HOME = [_e("pages"), _e("history"), _e("progress"), _e("brightness")]
_D_STUDIO = [_e("slider", n=i) for i in range(1, 5)]
_D_SAMPLES = [_e("history"), _e("pages"), _e("progress"), _e("brightness")]
_META = {"home": ("Home", ""), "training": ("Training", "training"), "samples": ("Samples", "samples"),
         "studio": ("Studio", "studio")}
_BY_GRID = {(5, 3): {"home": _HOME, "training": _TRAINING, "samples": _SAMPLES, "studio": _STUDIO},
            (8, 4): {"home": _HOME8, "training": _TRAINING8, "samples": _SAMPLES8, "studio": _STUDIO8}}
_SMALL = {"home": _HOME_S, "training": _TRAINING_S, "samples": _SAMPLES, "studio": _STUDIO_S}
_DIALS_FOR = {"home": _D_HOME, "training": _D_HOME, "samples": _D_SAMPLES, "studio": _D_STUDIO}

_ONE_PAGE = [_e("status"), _e("loss"), _e("time_left"), _e("speed"), _e("gpu"),
             _e("start"), _e("pause"), _e("stop"), _e("sample_now"), _e("save_now"),
             _e("preview"), _e("older"), _e("newer"), _e("queue"), _e("clock")]

PICTURES = {"preview", "studio_picture"}           # kept bottom left, where a hold shows them across the deck


def _place(keys, cols, rows):
    return {f"{i % cols},{i // cols}": dict(e) for i, e in enumerate(keys) if e and i < cols * rows}


def _anchor(page, g, cols, rows):
    """A page made for a smaller grid on a bigger one: each key where it was, its last row on the last row."""
    out = {}
    for pos, e in page["keys"].items():
        c, r = _pos(pos)
        out[f"{c},{r + rows - g[1] if r == g[1] - 1 else r}"] = dict(e)
    return {**page, "keys": out}


def _flow(page, keys, cols, rows, taken=()):
    """[page, page's More pages]: keys (in order) on a grid too small for them all. The picture sits bottom left, Home
    stays first, and the last key leads on. taken: ids the More pages can't have (the setup's other pages)."""
    n = cols * rows
    keys = [dict(e) for e in keys if e]
    pic = next((e for e in keys if e["do"] in PICTURES), None) if rows > 1 else None
    rest = [e for e in keys if e is not pic]
    home = rest.pop(0) if rest and rest[0]["do"] == "home" else None
    pages, i, pid, num = [], 0, page["id"], 1
    while True:
        slots = list(range(n))
        placed = {}
        if i == 0 and pic:
            placed[(rows - 1) * cols] = pic
        if i > 0 or home:
            placed[0] = home or _e("home")
        free = [s for s in slots if s not in placed]
        more = len(rest) > len(free)
        if more:
            if len(free) < 2 or i + 1 >= MOST_MORE:               # a grid of one or two keys: nothing to lead on with
                more = False
            else:
                last = free.pop()
        for s in free:
            if rest:
                placed[s] = rest.pop(0)
        num += 1
        while f"{page['id']}-{num}" in taken:
            num += 1
        if more:
            placed[last] = _e("page", to=f"{page['id']}-{num}", label="More", icon="next")
        pages.append({**page, "id": pid, "name": page["name"] if i == 0 else f"{page['name']} {i + 1}",
                      "tab": page.get("tab", "") if i == 0 else "",
                      "keys": {f"{s % cols},{s // cols}": e for s, e in placed.items()}})
        i, pid = i + 1, f"{page['id']}-{num}"
        if not more:
            return pages


def _pos(p):
    c, r = p.split(",")
    return int(c), int(r)


def _in_order(page):
    """A page's keys, row by row."""
    return [e for _p2, e in sorted(page.get("keys", {}).items(), key=lambda kv: tuple(reversed(_pos(kv[0]))))]


def fizgig(cols=5, rows=3):
    """Fizgig's own setup for a grid of keys."""
    src = _BY_GRID.get((cols, rows))
    big = (8, 4) if cols >= 8 and rows >= 4 else (5, 3) if cols >= 5 and rows >= 3 else None
    pages = []
    for pid, (name, tab) in _META.items():
        page = {"id": pid, "name": name, "tab": tab, "dials": [dict(d) for d in _DIALS_FOR[pid]]}
        if src or big:
            g = (cols, rows) if src else big
            page["keys"] = _place((src or _BY_GRID[big])[pid], *g)
            pages.append(page if src else _anchor(page, g, cols, rows))
        else:
            pages += _flow(page, (_SMALL if cols * rows < 12 else _BY_GRID[(5, 3)])[pid], cols, rows)
    pages.sort(key=lambda p: "-" in p["id"])                       # the More pages after the four main ones
    return {"name": "Fizgig's own", "for": "A page for each of Training, Samples and Studio, and keys for Fizgig's tabs. It fits "
            "itself to any deck.", "grid": [cols, rows], "follow": True, "pages": pages}


def one_page(cols=5, rows=3):
    page = {"id": "home", "name": "Training", "tab": "", "dials": [dict(d) for d in _D_HOME]}
    if cols >= 5 and rows >= 3:
        pages = [_anchor({**page, "keys": _place(_ONE_PAGE, 5, 3)}, (5, 3), cols, rows)]
    else:
        pages = _flow(page, _ONE_PAGE, cols, rows)
    return {"name": "Just training", "for": "One page that never changes: the run's numbers, its buttons and its previews.",
            "grid": [cols, rows], "follow": False, "pages": pages}


BUILT_IN = {FIZGIG: fizgig, "just_training": one_page}


def fit(setup, cols, rows):
    """A setup on a deck of another size: as it is when it fits (its last row kept on the last row), else its keys in
    order over More pages."""
    g = setup.get("grid") or [5, 3]
    if tuple(g) == (cols, rows):
        return setup
    out = {**setup, "grid": [cols, rows], "pages": []}
    main = {p["id"] for p in setup["pages"]}
    for page in setup["pages"]:
        if g[0] <= cols and g[1] <= rows:
            out["pages"].append(_anchor(page, g, cols, rows))
        else:
            out["pages"] += _flow(page, _in_order(page), cols, rows, main | {p["id"] for p in out["pages"]})
    out["pages"].sort(key=lambda p: p["id"] not in main)
    del out["pages"][MAX_PAGES:]
    return out


# ---- checking one (a file can come from anywhere) -----------------------------------------------------------------------
def entry_problem(e, where, table):
    if not isinstance(e, dict):
        return f"{where}: it must be {{\"do\": \"...\"}}"
    a = table.get(str(e.get("do")))
    if a is None:
        return f"{where}: there is no action called {str(e.get('do'))[:40]!r}"
    if e.get("icon") and str(e["icon"]) not in ICONS:
        return f"{where}: there is no icon called {str(e['icon'])[:40]!r}"
    if e.get("colour") and colour(e["colour"], None) is None:
        return f"{where}: {str(e['colour'])[:20]!r} isn't a colour (a name, or #rrggbb)"
    if a.key == "tab" and str(e.get("to")) not in TAB:
        return f"{where}: there is no tab called {str(e.get('to'))[:40]!r}"
    return ""


def problems(setup):
    """What is wrong with a setup, in plain words ([] = fine). The first is the one that matters."""
    if not isinstance(setup, dict):
        return ["it isn't a deck setup"]
    g = setup.get("grid")
    if not (isinstance(g, list) and len(g) == 2 and all(isinstance(n, int) and 1 <= n <= 16 for n in g)):
        return ["grid must be [columns, rows], each 1 to 16"]
    pages = setup.get("pages")
    if not (isinstance(pages, list) and pages):
        return ["it has no pages"]
    if len(pages) > MAX_PAGES:
        return [f"it has more than {MAX_PAGES} pages"]
    out, ids = [], set()
    for i, p in enumerate(pages):
        if not isinstance(p, dict) or not re.fullmatch(r"[\w-]{1,40}", str(p.get("id") or "")):
            return [f"page {i + 1} needs an id of letters and numbers"]
        name = str(p.get("name") or p["id"])[:40]
        if str(p["id"]) in ids:
            return [f"two pages are called {str(p['id'])!r}"]
        ids.add(str(p["id"]))
        if not isinstance(p.get("keys", {}), dict) or not isinstance(p.get("dials", []), list):
            return [f"{name}: keys must be {{\"column,row\": ...}}"]
        for pos, e in p.get("keys", {}).items():
            if not re.fullmatch(r"\d{1,2},\d{1,2}", pos):
                return [f"{name}: a key's place is \"column,row\", not {pos[:20]!r}"]
            c, r = _pos(pos)
            if c >= g[0] or r >= g[1]:
                out.append(f"{name}: key {pos} is off the {g[0]} x {g[1]} grid")
            bad = entry_problem(e, f"{name}, key {pos}", ACTIONS)
            if bad:
                out.append(bad)
        for n, e in enumerate(p.get("dials", [])):
            bad = e and entry_problem(e, f"{name}, dial {n + 1}", DIALS)
            if bad:
                out.append(bad)
    for p in pages:
        for pos, e in p.get("keys", {}).items():
            if isinstance(e, dict) and e.get("do") == "page" and e.get("to") and str(e["to"]) not in ids:
                out.append(f"{p.get('name') or p['id']}, key {pos}: there is no page {str(e['to'])[:40]!r}")
    return out


def fatal(setup):
    """Why a setup can't be opened at all ("" = it can; a key of it may still be wrong, and shows as Not here)."""
    p = problems(setup)
    if not p:
        return ""
    pages = setup.get("pages") if isinstance(setup, dict) else None
    ok = isinstance(setup, dict) and isinstance(pages, list) and pages and len(p) >= 1 and all(
        isinstance(x, dict) and re.fullmatch(r"[\w-]{1,40}", str(x.get("id") or "")) and isinstance(x.get("keys", {}), dict)
        and isinstance(x.get("dials", []), list) and all(re.fullmatch(r"\d{1,2},\d{1,2}", k) for k in x.get("keys", {}))
        for x in pages) and len({str(x["id"]) for x in pages}) == len(pages) <= MAX_PAGES and not p[0].startswith("grid")
    return "" if ok else p[0]


def line(v, most):
    """Words from a file as one short line of text, whatever was there: a number or a line break can't be drawn."""
    return " ".join(str(v).split())[:most]


def clean_entry(e):
    """An entry with only what an entry holds."""
    out = {}
    for k in ("do", "to", "n", "label", "icon", "colour", "hold"):
        v = e.get(k) if isinstance(e, dict) else None
        if v not in (None, "", False):
            v = v if k in ("n", "hold") and isinstance(v, (bool, int)) else line(v, 40)
            if v:
                out[k] = v
    return out


def clean(setup):
    """The setup with only what a setup holds (an imported file may carry anything), text kept short."""
    tab = lambda p: str(p.get("tab")) if str(p.get("tab")) in TAB else ""
    return {"name": line(setup.get("name") or "My deck", 60), "for": line(setup.get("for") or "", 200),
            "grid": list(setup["grid"]), "follow": bool(setup.get("follow", True)),
            "pages": [{"id": str(p["id"]), "name": line(p.get("name") or p["id"], 24), "tab": tab(p),
                       "keys": {pos: clean_entry(e) for pos, e in (p.get("keys") or {}).items() if isinstance(e, dict) and e.get("do")},
                       "dials": [clean_entry(e) if isinstance(e, dict) else {} for e in p.get("dials") or []]}
                      for p in setup["pages"]]}


# ---- files (shared with the status screens' layouts: hal/layouts.py) -----------------------------------------------------
def slug(name):
    """A file name for a setup's name."""
    s = re.sub(r"[^\w-]+", "_", str(name or "").strip().lower()).strip("_")[:48]
    return s or "my_setup"


_FILES = threading.RLock()        # Windows refuses to replace a file while another thread is reading it


def read_folder(folder):
    """({file stem: what's in it}, {file name: why it can't be read})."""
    with _FILES:
        return _read_folder(folder)


def _read_folder(folder):
    good, bad = {}, {}
    if folder and os.path.isdir(folder):
        for n in sorted(os.listdir(folder)):
            if not n.endswith(".json"):
                continue
            try:
                with open(os.path.join(folder, n), encoding="utf-8") as f:
                    d = json.load(f)
                if not isinstance(d, dict):
                    raise ValueError("it isn't a setup")
                good[n[:-5]] = d
            except json.JSONDecodeError as e:
                bad[n] = f"line {e.lineno}: {e.msg}"
            except (OSError, ValueError) as e:
                bad[n] = str(e)[:120]
    return good, bad


def write(folder, stem, data):
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, stem + ".json")
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, ensure_ascii=False)
    with _FILES:
        os.replace(path + ".tmp", path)


def free_stem(folder, name, taken=()):
    base = stem = slug(name)
    n = 2
    while stem in taken or os.path.exists(os.path.join(folder, stem + ".json")):
        stem, n = f"{base}_{n}", n + 1
    return stem


def get(key, cols, rows, folder=None):
    """(setup for this grid, "" or why the one asked for isn't used). A setup that can't be used gives Fizgig's own."""
    if key in BUILT_IN:
        return BUILT_IN[key](cols, rows), ""
    good, bad = read_folder(folder)
    if key not in good:
        why = bad.get(f"{key}.json")
        return fizgig(cols, rows), f"The setup {key} " + (f"can't be read ({why})" if why else "isn't there any more")
    p = problems(good[key])
    bad = fatal(good[key])
    if bad:
        return fizgig(cols, rows), f"The setup {key} can't be used: {bad}"
    s = fit(clean(good[key]), cols, rows)
    return s, (f"{s['name']}: {p[0]}" if p else "")
