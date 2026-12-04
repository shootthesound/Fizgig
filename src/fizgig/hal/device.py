"""What a hardware device is to Fizgig, and what a driver provides.

A DEVICE is a set of SURFACES to draw on and INPUTS to read. A Stream Deck is 15 small surfaces with a key under
each; a Loupedeck is a grid of keys, a strip or two, and dials; a spare HDMI screen is one big surface, with touch as
its input when it has a touch panel. Fizgig draws PIL pictures on surfaces and gets Events back - it never sees USB
reports, window messages or a vendor's protocol.

A DRIVER is a module in hal/drivers/ with one Driver subclass, registered with @register. It answers two questions:
which of my devices are plugged in (find), and open this one (open -> a Device). Everything Fizgig shows on a device -
the pages of a key deck (web/deck/controller.py), a screen's panel of controls (hal/panel.py) - is written once
against Device, so a new driver brings a new piece of hardware to all of it.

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
        """[info dict] for each device of this kind that is connected: at least {"id", "name"}. id is stable for
        one physical device (a serial number, a monitor's device name), so a pref can name it."""
        return []

    def open(self, info):
        """The Device for one of find()'s infos. RuntimeError with a plain message when it can't be opened."""
        raise NotImplementedError


DRIVERS = {}
_scanned = [False]


def register(cls):
    DRIVERS[cls.key] = cls()
    return cls


def drivers():
    """Every driver, by key (importing hal/drivers/ on first use: a module there registers itself)."""
    if not _scanned[0]:                    # once: a driver imported directly earlier doesn't hide the others
        _scanned[0] = True
        import importlib
        import pkgutil
        from fizgig.hal import drivers as pkg
        for m in pkgutil.iter_modules(pkg.__path__):
            try:
                importlib.import_module(f"{pkg.__name__}.{m.name}")
            except Exception:              # one broken driver never takes the others down
                pass
    return DRIVERS


def find_all():
    """[(driver, info)] for every connected device of every driver that can run here."""
    out = []
    for drv in drivers().values():
        if drv.available():
            continue
        try:
            out += [(drv, info) for info in drv.find()]
        except Exception:
            pass
    return out
