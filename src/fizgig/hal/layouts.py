"""Where a screen's controls sit. A layout is a JSON file: a grid (columns, rows) laid over the whole screen and, for
each control, its name (hal/controls.py) and the cells it covers [column, row, width, height] - so one layout fits
any resolution of its shape. Fizgig's own are in hal/layouts/; a user's go in user_data/hal_layouts/ (same file name
= theirs is used). No code in a layout: it places controls, it never defines what one does.

    {"name": "Status (wide screen)", "grid": [16, 9],
     "controls": [{"control": "preview", "at": [0, 1, 8, 6]}, ...]}"""
import json
import os

BUILT_IN = os.path.join(os.path.dirname(__file__), "layouts")


def _folders(user_dir=None):
    return [d for d in (user_dir, BUILT_IN) if d and os.path.isdir(d)]


def problems(lay, controls):
    """What is wrong with a layout dict, in plain words ([] = usable): a bad grid, a control Fizgig doesn't have, a
    rectangle off the grid, two controls on the same cells."""
    out = []
    g = lay.get("grid")
    if not (isinstance(g, list) and len(g) == 2 and all(isinstance(n, int) and 1 <= n <= 64 for n in g)):
        return ["grid must be [columns, rows], each 1 to 64"]
    taken = {}
    for i, c in enumerate(lay.get("controls") or []):
        name, at = c.get("control"), c.get("at")
        if name not in controls:
            out.append(f"control {i + 1}: there is no control called {name!r}")
            continue
        if not (isinstance(at, list) and len(at) == 4 and all(isinstance(n, int) for n in at)):
            out.append(f"{name}: at must be [column, row, width, height]")
            continue
        x, y, w, h = at
        if w < 1 or h < 1 or x < 0 or y < 0 or x + w > g[0] or y + h > g[1]:
            out.append(f"{name}: [{x}, {y}, {w}, {h}] doesn't fit the {g[0]} x {g[1]} grid")
            continue
        for cx in range(x, x + w):
            for cy in range(y, y + h):
                if (cx, cy) in taken:
                    out.append(f"{name} overlaps {taken[(cx, cy)]}")
                    break
                taken[(cx, cy)] = name
            else:
                continue
            break
    return out


def available(user_dir=None):
    """{file stem: layout dict} of every layout file that reads as JSON (a user's file wins over Fizgig's)."""
    out = {}
    for d in reversed(_folders(user_dir)):
        for n in sorted(os.listdir(d)):
            if n.endswith(".json"):
                try:
                    with open(os.path.join(d, n), encoding="utf-8") as f:
                        out[n[:-5]] = json.load(f)
                except (OSError, ValueError):
                    pass
    return out


def pick(width, height, wanted="", user_dir=None):
    """(stem, layout) for a screen: the one asked for when it exists, else Fizgig's for the screen's shape."""
    lays = available(user_dir)
    if wanted in lays:
        return wanted, lays[wanted]
    stem = "status_wide" if width >= height else "status_tall"
    return stem, lays[stem]


def rects(lay, width, height):
    """[(control name, x, y, w, h)] in the screen's pixels."""
    cols, rows = lay["grid"]
    out = []
    for c in lay.get("controls") or []:
        x, y, w, h = c["at"]
        x0, y0 = width * x // cols, height * y // rows
        out.append((c["control"], x0, y0, width * (x + w) // cols - x0, height * (y + h) // rows - y0))
    return out
