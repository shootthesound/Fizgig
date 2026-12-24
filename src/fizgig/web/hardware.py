"""The page's side of the hardware layer: Preferences > Stream Deck and Status screen, the two editors
(static/deck_editor.js) and the decks drawn in a browser (static/deck.html). server.py hands /api/hardware* here:
get(path, qs) and post(path, body) return (what to send as JSON, status)."""
import base64
import functools
import io
import json
import os
import threading

from fizgig.hal import device as hal, keys as K, layouts, setups
from fizgig.hal.device import DECK
from fizgig.web.deck.manager import MANAGER, WEB, folder

_DEMO = [None]
_draw_lock = threading.Lock()
_look = {"at": 0.0}
MAX_FILE = 400_000                 # a setup is a few KB


def demo():
    from fizgig.hal.feed import DemoFeed
    if _DEMO[0] is None:
        _DEMO[0] = DemoFeed()
    return _DEMO[0]


def _png(im):
    b = io.BytesIO()
    im.convert("RGB").save(b, "JPEG", quality=88, subsampling=0)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def _hex(c):
    return "#%02x%02x%02x" % tuple(c)


# ---- what there is to choose from ---------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def catalogue():
    """Every action, dial, card, icon and colour, with a small picture of each: what the editors offer."""
    from fizgig.hal.controls import CONTROLS
    from fizgig.web.deck import render as R

    def option(o):
        if isinstance(o.choices, tuple):
            return {"key": o.key, "label": o.label, "kind": "number", "min": o.choices[0], "max": o.choices[1], "default": o.default}
        if o.choices == "pages":
            return {"key": o.key, "label": o.label, "kind": "page"}
        return {"key": o.key, "label": o.label, "kind": "pick", "choices": o.choices, "default": o.default}

    def one(a):
        return {"key": a.key, "label": a.label, "group": a.group, "hint": a.hint, "icon": a.icon, "colour": _hex(a.colour),
                "screen": a.screen, "holds": a.holds, "options": [option(o) for o in a.options],
                "pic": _png(R.tile(44, a.icon, "", a.colour))}
    return {"groups": K.GROUPS, "actions": [one(a) for a in K.ACTIONS.values()], "dials": [one(a) for a in K.DIALS.values()],
            "cards": [{"key": c.key, "label": c.label, "hint": c.hint, "size": list(c.size), "plain": c.plain} for c in CONTROLS.values()],
            "icons": [{"key": n, "pic": _png(R.tile(44, n, "", R.MUTED))} for n in K.ICONS],
            "colours": [{"key": n, "hex": _hex(c)} for n, c in K.COLOURS.items()],
            "tabs": [{"key": t[0], "label": t[1], "icon": t[2]} for t in K.TABS]}


def _files(what):
    """[{key, name, for, own, grid, ...}] Fizgig's own first, then the user's; and {file: why it can't be read}."""
    if what == "deck":
        out = [{"key": k, "name": s["name"], "for": s["for"], "own": True} for k, s in ((k, f()) for k, f in setups.BUILT_IN.items())]
    else:
        out = [{"key": k, "name": v["name"], "for": v.get("for") or "", "own": True, "grid": v["grid"]}
               for k, v in sorted(layouts.built_in().items(), key=lambda kv: ("status" not in kv[0], kv[0] != "status_wide", kv[0]))]
    good, bad = setups.read_folder(folder(what))
    check = setups.problems if what == "deck" else layouts.problems
    for k, v in good.items():
        p = check(v)
        out.append({"key": k, "name": str(v.get("name") or k)[:60], "for": str(v.get("for") or "")[:200], "own": False,
                    "grid": v.get("grid"), "problem": p[0] if p else ""})
    return out, bad


def status(fresh=False):
    """Everything Preferences shows: the devices (plugged in, or switched on and missing), the setups and layouts, and
    any driver or file that couldn't be read."""
    import time
    if fresh or time.time() - _look["at"] > 4:
        _look["at"] = time.time()
        MANAGER.look()
    conf, out = MANAGER.settings.read(), {"decks": [], "screens": []}
    for k, (drv, info) in MANAGER.seen.items():
        what = "decks" if hal.kind_of(info) == DECK else "screens"
        s = MANAGER.settings.get(what, k)
        d = {"key": k, "name": info["name"], "driver": drv.label, "connected": True, **s, "status": MANAGER.status(k, s["on"]),
             "running": k in MANAGER.running and MANAGER.running[k].ctl is not None and not MANAGER.running[k].done}
        d.update({n: info.get(n) for n in (("cols", "rows", "px", "dials", "serial") if what == "decks" else ("width", "height"))})
        if what == "decks":
            d["untried"] = info.get("tested") is False
        out[what].append(d)
    for what in ("decks", "screens"):
        for k, s in (conf.get(what) or {}).items():
            if isinstance(s, dict) and s.get("on") and k not in MANAGER.seen:
                out[what].append({"key": k, "name": s.get("name") or "A device", "connected": False,
                                  **MANAGER.settings.get(what, k), "status": "Not connected"})
    decks, bad = _files("deck")
    lays, bad2 = _files("screen")
    from fizgig.hal.drivers import streamdeck
    screen = hal.drivers().get("screen")
    return {**out, "setups": decks, "layouts": lays, "unreadable": {**bad, **bad2}, "errors": dict(hal.ERRORS),
            "installed": streamdeck.hid_module() is not None, "screens_unavailable": screen.available() if screen else "",
            "folder": folder("deck")}


# ---- the editors ----------------------------------------------------------------------------------------------------------
def _grid(b):
    return max(1, min(16, int(b.get("cols") or 5))), max(1, min(16, int(b.get("rows") or 3)))


def load_setup(key, cols, rows):
    """A setup to open in the editor: Fizgig's fitted to the grid, the user's as it was saved."""
    if key in setups.BUILT_IN:
        return setups.BUILT_IN[key](cols, rows)
    good, _bad = setups.read_folder(folder("deck"))
    if key not in good or setups.fatal(good[key]):
        raise ValueError("That setup isn't there any more, or it can't be read.")
    return setups.clean(good[key])


def load_layout(key, width, height):
    own = layouts.built_in()
    if not key or key in own:
        return own[key or layouts.shape_default(width, height)]
    good, _bad = setups.read_folder(folder("screen"))
    if key not in good or layouts.problems(good[key]):
        raise ValueError("That layout isn't there any more, or it can't be read.")
    return layouts.clean(good[key])


def _own_keys(what):
    return set(setups.BUILT_IN if what == "deck" else layouts.built_in())


def _stem(what, key):
    """A user's file by its key (never a path), or an error."""
    good, bad = setups.read_folder(folder(what))
    if key not in good and f"{key}.json" not in bad:
        raise ValueError("That one isn't there any more.")
    return key


def save(what, key, data):
    """Save an edit. A new one (or an edit of Fizgig's own) gets a file of its own: returns its key."""
    if len(json.dumps(data)) > MAX_FILE:
        raise ValueError("That file is too big to be one of these.")
    bad = setups.fatal(data) if what == "deck" else (layouts.problems(data) or [""])[0]
    if bad:
        raise ValueError("It can't be saved: " + bad)
    data = setups.clean(data) if what == "deck" else layouts.clean(data)
    if not key or key in _own_keys(what):
        key = setups.free_stem(folder(what), data["name"], _own_keys(what))
    else:
        _stem(what, key)
    setups.write(folder(what), key, data)
    return key


def delete(what, key):
    """Remove a user's file; the devices that used it go back to Fizgig's own."""
    os.remove(os.path.join(folder(what), _stem(what, key) + ".json"))
    part, field = ("decks", "setup") if what == "deck" else ("screens", "layout")
    for dev, s in (MANAGER.settings.read().get(part) or {}).items():
        if isinstance(s, dict) and s.get(field) == key:
            MANAGER.set(part, dev, **{field: ""})


def draw_setup(b):
    from fizgig.web.deck.controller import draw_page
    cols, rows = _grid(b)
    s = setups.clean(_valid(b.get("setup")))
    with _draw_lock:
        ims = draw_page(s, str(b.get("page") or ""), cols, rows, max(48, min(144, int(b.get("px") or 96))), demo())
    return {"keys": {k: _png(im) for k, im in ims.items()}}


def _valid(s):
    bad = setups.fatal(s)
    if bad:
        raise ValueError(bad)
    return s


def draw_layout(b):
    from fizgig.hal.panel import draw_items
    lay = b.get("layout")
    p = layouts.problems(lay)
    if p:
        raise ValueError(p[0])
    w, h = max(200, min(1920, int(b.get("width") or 1280))), max(200, min(1920, int(b.get("height") or 720)))
    with _draw_lock:
        return {"items": [_png(im) for im in draw_items(layouts.clean(lay), w, h, demo())]}


# ---- requests ---------------------------------------------------------------------------------------------------------------
def get(path, qs):
    q = lambda n, d="": (qs.get(n) or [d])[0]
    if path == "/api/hardware":
        return status(q("fresh") == "1"), 200
    if path == "/api/hardware/catalogue":
        return catalogue(), 200
    try:
        if path == "/api/hardware/setup":
            cols, rows = _grid({"cols": q("cols"), "rows": q("rows")})
            return {"setup": load_setup(q("key"), cols, rows)}, 200
        if path == "/api/hardware/layout":
            return {"layout": load_layout(q("key"), int(q("width", "1280") or 1280), int(q("height", "720") or 720))}, 200
        if path == "/api/hardware/web":                         # a browser deck waits here for its keys' pictures
            one = WEB.get(q("sid"))
            return (one[0].since(int(q("v", "0") or 0)), 200) if one else ({"error": "gone"}, 410)
    except (ValueError, OSError) as e:
        return {"error": str(e)}, 400
    return {"error": "not found"}, 404


def post(path, b):
    try:
        return _post(path, b if isinstance(b, dict) else {}), 200
    except (ValueError, OSError, KeyError, TypeError) as e:
        return {"error": str(e) or type(e).__name__}, 400


def _device(b):
    what, key, ch = ("decks" if b.get("what") == "decks" else "screens"), str(b.get("key") or ""), {}
    if not key:
        raise ValueError("Which device?")
    if "on" in b:
        ch["on"] = bool(b["on"])
        if key in MANAGER.seen:
            ch["name"] = MANAGER.seen[key][1]["name"]         # so it has a name while it's unplugged
    if what == "decks":
        if "setup" in b:
            ch["setup"] = str(b["setup"] or "")
        if "brightness" in b:
            ch["brightness"] = max(10, min(100, int(b["brightness"])))
        if "dim" in b:
            ch["dim"] = max(0, min(240, int(b["dim"])))
    elif "layout" in b:
        ch["layout"] = str(b["layout"] or "")
    MANAGER.set(what, key, **ch)
    return {"ok": True}


def _open_web(b):
    """A deck in the browser: a phone or tablet running a saved setup, or the editor's Try it (made-up data, nothing
    real pressed)."""
    from fizgig.hal.feed import FEED
    cols, rows = _grid(b)
    px = max(60, min(180, int(b.get("px") or 120)))
    if b.get("try"):
        s = setups.fit(setups.clean(_valid(b.get("setup"))), cols, rows)
        from fizgig.hal.feed import DemoFeed
        return {"sid": WEB.open(cols, rows, px, lambda c, r: (s, ""), False, DemoFeed(), str(b.get("page") or ""))}
    key = str(b.get("key") or "")
    from fizgig.web import server
    follow = bool(b.get("follow"))                      # it opens on the page for the tab Fizgig is on, as a plugged-in deck does
    tab = str(server._page_tab["tab"] or server.load_state().get("tab") or "") if follow else ""
    return {"sid": WEB.open(cols, rows, px, lambda c, r: setups.get(key, c, r, folder("deck")), follow, FEED, tab=tab)}


def _post(path, b):
    what = "screen" if b.get("what") == "screen" else "deck"
    if path == "/api/hardware/device":
        return _device(b)
    if path == "/api/hardware/draw":
        return draw_layout(b) if what == "screen" else draw_setup(b)
    if path == "/api/hardware/save":
        key = save(what, str(b.get("key") or ""), b.get("data"))
        return {"key": key}
    if path == "/api/hardware/delete":
        delete(what, str(b.get("key") or ""))
        return {"ok": True}
    if path == "/api/hardware/fit":                             # a setup made for another deck, on this one
        cols, rows = _grid(b)
        return {"setup": setups.fit(setups.clean(_valid(b.get("setup"))), cols, rows)}
    if path == "/api/hardware/editing":
        return MANAGER.editing(str(b.get("device") or ""), str(b.get("key") or ""), str(b.get("page") or ""), int(b.get("sel", -1)))
    if path == "/api/hardware/web":
        op = b.get("op")
        if op == "open":
            return _open_web(b)
        one = WEB.get(str(b.get("sid") or ""))
        if one is None:
            raise ValueError("gone")
        if op in ("press", "held"):
            k = int(b["k"])
            if 0 <= k < one[0].grid.count:
                one[0].held(k) if op == "held" else one[0].press(k, bool(b.get("down")))
        elif op == "close":
            WEB.shut(b["sid"])
        return {"ok": True}
    raise ValueError("not found")


