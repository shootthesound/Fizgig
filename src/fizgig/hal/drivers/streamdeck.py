"""A Stream Deck driven directly over USB HID (no Elgato software): find it, draw a key, read the keys, set the
brightness. The protocol of the 15-key Original V2 / MK.2 and the 32-key XL (JPEG keys, 1024-byte image reports),
as python-elgato-streamdeck (MIT) documents it; the transport is the `hidapi` package, whose wheels carry the HID
library itself, so there is no DLL to install. The HID library opens the deck shared, so the Elgato app and Fizgig
could both drive it at once (each drawing over the other, a press reaching both): Fizgig keeps off it while the Elgato
app runs (elgato_running)."""
import io
import threading
import time

ELGATO = 0x0FD9
# product id -> (name, columns, rows, key pixels)
MODELS = {
    0x006D: ("Stream Deck", 5, 3, 72),              # Original V2
    0x0080: ("Stream Deck MK.2", 5, 3, 72),
    0x00A5: ("Stream Deck MK.2", 5, 3, 72),         # MK.2 (2024 revision)
    0x006C: ("Stream Deck XL", 8, 4, 96),
    0x008F: ("Stream Deck XL", 8, 4, 96),
}
_REPORT = 1024
_HEADER = 8


def hid_module():
    """The hidapi module, or None when it isn't installed (the Stream Deck needs it; nothing else does)."""
    try:
        import hid
        return hid
    except Exception:
        return None


def find():
    """[{path, product_id, name, serial, cols, rows, px}] for each supported deck plugged in."""
    hid = hid_module()
    if hid is None:
        return []
    out = []
    for d in hid.enumerate(ELGATO):
        m = MODELS.get(d.get("product_id"))
        if m:
            out.append({"path": d["path"], "product_id": d["product_id"], "name": m[0],
                        "serial": d.get("serial_number") or "", "cols": m[1], "rows": m[2], "px": m[3]})
    return out


ELGATO_BUSY = ("The Elgato Stream Deck app is using your deck: quit it (its tray icon > Quit) to use the deck "
               "with Fizgig")
_ELGATO_EXES = {"streamdeck.exe", "stream deck", "streamdeck"}   # Windows; macOS's app; its helper's name
_elgato = [0.0, False]


def elgato_running():
    """Is Elgato's own Stream Deck app running (looked up at most every 2 s)?"""
    now = time.time()
    if now - _elgato[0] < 2.0:
        return _elgato[1]
    try:
        import psutil
        hit = any((p.info.get("name") or "").lower() in _ELGATO_EXES for p in psutil.process_iter(["name"]))
    except Exception:
        hit = False
    _elgato[:] = [now, hit]
    return hit


def clear():
    """Every plugged-in deck back to its own logo: for the app window, whose stop of the server (TerminateProcess on
    Windows) skips the server's own reset at exit. Not while the Elgato app runs: the deck is showing its keys."""
    if elgato_running():
        return
    for info in find():
        try:
            d = Deck(info)
        except RuntimeError:
            continue
        try:
            d.reset()
        except Exception:
            pass
        d.close()


class Deck:
    """One open deck. Thread-safe writes; read_keys() blocks up to `timeout_ms` for the next key report."""

    def __init__(self, info):
        hid = hid_module()
        self.info = info
        self.cols, self.rows, self.px = info["cols"], info["rows"], info["px"]
        self.count = self.cols * self.rows
        self._lock = threading.Lock()
        self._dev = hid.device()
        try:
            self._dev.open_path(info["path"])
        except Exception as e:
            raise RuntimeError("the Stream Deck is in use by another program (close the Elgato Stream Deck app) "
                               f"or can't be opened ({e})") from None
        self._states = [False] * self.count

    def close(self):
        with self._lock:
            try:
                self._dev.close()
            except Exception:
                pass

    def _feature(self, data):
        payload = bytearray(32)
        payload[:len(data)] = bytes(data)
        with self._lock:
            self._dev.send_feature_report(list(payload))

    def reset(self):
        """Back to the deck's own logo screen."""
        self._feature([0x03, 0x02])

    def brightness(self, percent):
        self._feature([0x03, 0x08, max(0, min(100, int(percent)))])

    def jpeg(self, image):
        """A PIL image as the key's JPEG (sized to the key, flipped both ways as these decks show it)."""
        from PIL import Image
        im = image.convert("RGB")
        if im.size != (self.px, self.px):
            im = im.resize((self.px, self.px), Image.LANCZOS)
        im = im.transpose(Image.FLIP_LEFT_RIGHT).transpose(Image.FLIP_TOP_BOTTOM)
        b = io.BytesIO()
        im.save(b, "JPEG", quality=94, subsampling=0)
        return b.getvalue()

    def set_key(self, key, data):
        """Show `data` (JPEG bytes from jpeg()) on key `key` (0 = top left, row by row)."""
        if not 0 <= key < self.count:
            return
        page, sent, left = 0, 0, len(data)
        with self._lock:
            while left > 0:
                n = min(left, _REPORT - _HEADER)
                header = [0x02, 0x07, key, 1 if n == left else 0, n & 0xFF, n >> 8, page & 0xFF, page >> 8]
                payload = bytes(header) + data[sent:sent + n]
                self._dev.write(list(payload + bytes(_REPORT - len(payload))))
                sent += n
                left -= n
                page += 1

    def read_keys(self, timeout_ms=100):
        """[(key, pressed)] for keys whose state changed, from one report (empty when none came in time)."""
        with self._lock:
            data = self._dev.read(4 + self.count, timeout_ms)
        if not data or len(data) < 4 + self.count:
            return []
        now = [bool(x) for x in data[4:4 + self.count]]
        changed = [(k, now[k]) for k in range(self.count) if now[k] != self._states[k]]
        self._states = now
        return changed


# ---- the hardware layer's driver (hal/device.py) ------------------------------------------------------------------
from fizgig.hal.device import KEY, Device, Driver, Event, Input, KeyGrid, Surface, register   # noqa: E402


class StreamDeckDevice(Device):
    """A Stream Deck as a hardware-layer device: a grid of picture keys."""

    def __init__(self, info):
        self._deck = Deck(info)
        d = self._deck
        self.name = info["name"]
        self.grid = KeyGrid(d.cols, d.rows, d.px)
        self.surfaces = tuple(Surface(k, d.px, d.px, KEY, k % d.cols, k // d.cols) for k in range(d.count))
        self.inputs = tuple(Input(k, KEY, k) for k in range(d.count))

    def draw(self, surface, image):
        self._deck.set_key(surface, self._deck.jpeg(image))

    def poll(self, timeout_ms=100):
        return [Event(KEY, id=k, down=down) for k, down in self._deck.read_keys(timeout_ms)]

    def brightness(self, percent):
        self._deck.brightness(percent)

    def reset(self):
        self._deck.reset()

    def close(self):
        self._deck.close()


@register
class StreamDeckDriver(Driver):
    key = "streamdeck"
    label = "Elgato Stream Deck"

    def available(self):
        return "" if hid_module() is not None else "The Stream Deck support isn't installed (run the updater)"

    def busy(self):
        return ELGATO_BUSY if elgato_running() else ""

    def find(self):
        return [{**d, "id": d["serial"] or str(d["product_id"])} for d in find()]

    def open(self, info):
        return StreamDeckDevice(info)
