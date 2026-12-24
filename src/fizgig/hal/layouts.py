"""Where things sit on a status screen. A layout is a JSON file: a grid (columns, rows) laid over the whole screen and,
for each item, the cells it covers [column, row, width, height] - so one layout fits any resolution of its shape. An
item is a card ("control", hal/controls.py) or any of a deck's keys ("do", hal/keys.py), with its own title and colour
if you like. Fizgig's own are in hal/layouts/; a user's are saved by the editor (Preferences > Status screen) in
user_data/hal_layouts/. No code in a layout: it places things, it never defines what one does.

    {"name": "Status (wide screen)", "grid": [16, 9],
     "controls": [{"control": "preview", "at": [0, 1, 8, 6]}, {"do": "stop", "at": [4, 7, 2, 2]}, ...]}"""
import os

from fizgig.hal import setups
from fizgig.hal.keys import ACTIONS

BUILT_IN = os.path.join(os.path.dirname(__file__), "layouts")
MAX_ITEMS = 80
FIZGIG = ""                       # nothing chosen: Fizgig picks for the screen's shape


def built_in():
    return setups.read_folder(BUILT_IN)[0]


def _name(c):
    return str(c.get("control") or c.get("do") or "?")[:40]


def problems(lay, controls=None):
    """What is wrong with a layout dict, in plain words ([] = usable): a bad grid, something Fizgig doesn't have, a
    rectangle off the grid, two items on the same cells."""
    if controls is None:
        from fizgig.hal.controls import CONTROLS as controls
    out = []
    g = lay.get("grid") if isinstance(lay, dict) else None
    if not (isinstance(g, list) and len(g) == 2 and all(isinstance(n, int) and 1 <= n <= 64 for n in g)):
        return ["grid must be [columns, rows], each 1 to 64"]
    if "controls" not in lay:
        return ["it isn't a status screen's layout: it has no controls"]
    items = lay["controls"] or []
    if not isinstance(items, list) or not all(isinstance(c, dict) for c in items):
        return ["controls must be a list of {\"control\": ..., \"at\": [...]}"]
    if len(items) > MAX_ITEMS:
        return [f"it has more than {MAX_ITEMS} things on it"]
    taken = {}
    for i, c in enumerate(items):
        name, at = _name(c), c.get("at")
        if c.get("do"):
            bad = setups.entry_problem(c, name, {k: a for k, a in ACTIONS.items() if a.screen})
            if bad:
                out.append(bad)
                continue
        elif str(c.get("control")) not in controls:
            out.append(f"item {i + 1}: there is no control called {name!r}")
            continue
        if not (isinstance(at, list) and len(at) == 4 and all(isinstance(n, int) for n in at)):
            out.append(f"{name}: at must be [column, row, width, height]")
            continue
        x, y, w, h = at
        if w < 1 or h < 1 or x < 0 or y < 0 or x + w > g[0] or y + h > g[1]:
            out.append(f"{name}: [{x}, {y}, {w}, {h}] doesn't fit the {g[0]} x {g[1]} grid")
            continue
        cells = [(cx, cy) for cx in range(x, x + w) for cy in range(y, y + h)]
        hit = next((taken[p] for p in cells if p in taken), None)
        if hit:
            out.append(f"{name} overlaps {hit}")
        taken.update({p: name for p in cells})
    return out


def clean(lay):
    """The layout with only what a layout holds, text kept short."""
    items = []
    for c in lay.get("controls") or []:
        one = setups.clean_entry(c) if c.get("do") else {"control": str(c["control"])}
        for k in ("title", "colour") if not c.get("do") else ():
            if c.get(k):
                one[k] = setups.line(c[k], 40)
        items.append({**one, "at": list(c["at"])})
    return {"name": setups.line(lay.get("name") or "My layout", 60), "for": setups.line(lay.get("for") or "", 200),
            "grid": list(lay["grid"]), "controls": items}


def shape_default(width, height):
    return "status_wide" if width >= height else "status_tall"


def get(key, width, height, folder=None):
    """(layout for this screen, "" or why the one asked for isn't used)."""
    own = built_in()
    fallback = own[shape_default(width, height)]
    if not key:
        return fallback, ""
    if key in own:
        return own[key], ""
    good, bad = setups.read_folder(folder)
    if key not in good:
        why = bad.get(f"{key}.json")
        return fallback, f"The layout {key} " + (f"can't be read ({why})" if why else "isn't there any more")
    p = problems(good[key])
    if p:
        return fallback, f"{good[key].get('name') or key} can't be used: {p[0]}"
    return clean(good[key]), ""


def rects(lay, width, height):
    """[(item, x, y, w, h)] in the screen's pixels."""
    cols, rows = lay["grid"]
    out = []
    for c in lay.get("controls") or []:
        x, y, w, h = c["at"]
        x0, y0 = width * x // cols, height * y // rows
        out.append((c, x0, y0, width * (x + w) // cols - x0, height * (y + h) // rows - y0))
    return out
