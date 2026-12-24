"""What a hardware device is to Fizgig, and what a driver provides.

A DEVICE is a set of SURFACES to draw on and INPUTS to read. A Stream Deck is 15 small surfaces with a key under
each; a Loupedeck is a grid of keys, a strip or two, and dials; a spare HDMI screen is one big surface, with touch as
its input when it has a touch panel. Fizgig draws PIL pictures on surfaces and gets Events back - it never sees USB
reports, window messages or a vendor's protocol.

A DRIVER is a module with one Driver subclass, registered with @register: in hal/drivers/ (Fizgig's own) or in
user_data/hal_drivers/ (yours, which an update never touches). It answers two questions: which of my devices are
plugged in (find), and open this one (open -> a Device). Everything Fizgig shows on a device - the pages of a key deck
(web/deck/controller.py), a screen's panel of controls (hal/panel.py) - is written once against Device, so a new driver
brings a new piece of hardware to all of it: an info with "cols" and "rows" is a key deck, one with "width" and
"height" a status screen.

Threads: one thread owns a device (draws and polls); draw() and poll() need not be re-entrant."""
from dataclasses import dataclass, field

KEY, SCREEN, STRIP = "key", "screen", "strip"          # a surface's kind
DIAL, TOUCH = "dial", "touch"                           # an input's kind (and KEY)


@dataclass(frozen=True)
class Surface:
    """Somewhere to draw. kind: KEY (a small square with a key under it), SCREEN (a display), STRIP (a long thin
    display beside keys or dials). col / row: its place in a key grid, when it is part of one."""
    id: int
    width: int
    height: int
    kind: str = KEY
    col: int = -1
    row: int = -1


@dataclass(frozen=True)
class Input:
    """Something to read. kind: KEY (down / up), DIAL (turned by steps, and pressed), TOUCH (a finger or a mouse on a
    surface). surface: the surface it sits under (a key's own picture, a touch panel's screen), or -1."""
    id: int
    kind: str = KEY
    surface: int = -1


@dataclass(frozen=True)
class Event:
    """One thing the user did. KEY: id, down. DIAL: id, and either steps (turned: + clockwise) or down (pressed /
    let go). TOUCH: surface, x, y in that surface's pixels, phase "down" / "move" / "up"."""
    kind: str
    id: int = -1
    down: bool = False
    steps: int = 0
    surface: int = -1
    x: int = 0
    y: int = 0
    phase: str = ""


@dataclass(frozen=True)
class KeyGrid:
    """A device's grid of picture keys (surface and input ids 0..cols*rows-1, row by row from the top left)."""
    cols: int
    rows: int
    px: int

    @property
    def count(self):
        return self.cols * self.rows


class Device:
    """One open device. A driver subclasses this: set name, surfaces and inputs, and implement draw / poll / close
    (brightness and reset where the hardware has them)."""
    name = "Device"
    surfaces = ()
    inputs = ()
    grid = None                 # a KeyGrid when the device has a grid of picture keys

    def draw(self, surface, image):
        """Show a PIL image on a surface (resized to it when it isn't the surface's size)."""
        raise NotImplementedError

    def poll(self, timeout_ms=100):
        """The Events since the last call, waiting up to timeout_ms for the first."""
        return []

    def brightness(self, percent):
        """The device's backlight, 0-100, where it has one."""

    def reset(self):
        """Back to the device's own idle look (a deck's logo, a blank screen): Fizgig is letting go of it."""

    def close(self):
        pass

    def surface(self, sid):
        return next((s for s in self.surfaces if s.id == sid), None)


class Driver:
    """One kind of hardware. key: a short id kept in prefs. label: its name in Preferences."""
    key = ""
    label = ""

    def available(self):
        """"" when this driver can run here, else why not in plain words (a library that isn't installed, the
        wrong operating system)."""
        return ""

    def busy(self):
        """Why Fizgig should keep off these devices right now (the maker's own app is driving them), or ""."""
        return ""

    def find(self):
        """[info dict] for each device of this kind that is connected: at least {"id", "name"}, and "cols", "rows",
        "px" (a key deck; "dials": how many, "strip": [width, height], when it has them) or "width", "height" (a
        screen). id is stable for one physical device (a serial number, a monitor's device name), so a setting can
        name it."""
        return []

    def open(self, info):
        """The Device for one of find()'s infos. RuntimeError with a plain message when it can't be opened."""
        raise NotImplementedError


DRIVERS = {}
ERRORS = {}                 # {driver file: why it couldn't be loaded}, shown in Preferences
_scanned = [False]
DECK, STATUS = "deck", "screen"          # what a device is used as (kind_of)


def register(cls):
    DRIVERS[cls.key] = cls()
    return cls


def user_folder():
    from fizgig import user_data
    return user_data.user_file("hal_drivers")


def load_user_drivers(folder):
    """Each .py in the folder imported as a driver; one that fails is named in ERRORS and never takes another down."""
    import importlib.util
    import os
    import sys
    if not os.path.isdir(folder):
        return
    for n in sorted(os.listdir(folder)):
        if not n.endswith(".py") or n.startswith("_"):
            continue
        name = f"fizgig_user_driver_{n[:-3]}"
        try:
            spec = importlib.util.spec_from_file_location(name, os.path.join(folder, n))
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            spec.loader.exec_module(mod)
            ERRORS.pop(n, None)
        except Exception as e:
            ERRORS[n] = f"{type(e).__name__}: {e}"[:200]


def drivers():
    """Every driver, by key (importing hal/drivers/ and user_data/hal_drivers/ on first use: a module there registers
    itself)."""
    if not _scanned[0]:                    # once: a driver imported directly earlier doesn't hide the others
        _scanned[0] = True
        import importlib
        import pkgutil
        from fizgig.hal import drivers as pkg
        for m in pkgutil.iter_modules(pkg.__path__):
            try:
                importlib.import_module(f"{pkg.__name__}.{m.name}")
            except Exception as e:         # one broken driver never takes the others down
                ERRORS[m.name + ".py"] = f"{type(e).__name__}: {e}"[:200]
        load_user_drivers(user_folder())
    return DRIVERS


def kind_of(info):
    """DECK (a grid of picture keys), STATUS (a screen to lay controls on), or "" for neither."""
    return DECK if info.get("cols") and info.get("rows") else STATUS if info.get("width") and info.get("height") else ""


def device_key(drv, info):
    """What a setting calls one physical device."""
    return f"{drv.key}:{info['id']}"


def find_all(kind=""):
    """[(key, driver, info)] for every connected device (of one kind) of every driver that can run here."""
    out = []
    for drv in list(drivers().values()):
        try:
            if drv.available():
                continue
            out += [(device_key(drv, i), drv, i) for i in drv.find() if not kind or kind_of(i) == kind]
            ERRORS.pop(drv.key, None)
        except Exception as e:
            ERRORS[drv.key] = f"{type(e).__name__}: {e}"[:200]
    return out
