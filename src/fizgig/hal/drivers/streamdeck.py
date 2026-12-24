"""A Stream Deck driven directly over USB HID (no Elgato software): find it, draw a key, read the keys and dials, set
the brightness. The protocol as python-elgato-streamdeck (MIT) documents it: 1024-byte image reports, JPEG keys (the
Mini: a turned BMP), a strip above the dials on the Stream Deck +, an info screen and two touch points on the Neo. Tried
on a real 15-key deck; the +, Neo, Mini and XL follow the documented protocol (TESTED says which). The transport is the `hidapi` package, whose wheels carry the HID
library itself, so there is no DLL to install. The HID library opens the deck shared, so the Elgato app and Fizgig
could both drive it at once (each drawing over the other, a press reaching both): Fizgig keeps off it while the Elgato
app runs (elgato_running)."""
import io
import threading
import time

ELGATO = 0x0FD9
# product id -> (name, columns, rows, key pixels, kind)
MODELS = {
    0x006D: ("Stream Deck", 5, 3, 72, ""),              # Original V2
    0x0080: ("Stream Deck MK.2", 5, 3, 72, ""),
    0x00A5: ("Stream Deck MK.2", 5, 3, 72, ""),         # MK.2 (scissor keys)
    0x00B9: ("Stream Deck MK.2", 5, 3, 72, ""),         # MK.2 (module)
    0x006C: ("Stream Deck XL", 8, 4, 96, ""),
    0x008F: ("Stream Deck XL", 8, 4, 96, ""),
    0x00BA: ("Stream Deck XL", 8, 4, 96, ""),           # XL (module)
    0x0084: ("Stream Deck +", 4, 2, 120, "plus"),
    0x009A: ("Stream Deck Neo", 4, 2, 96, "neo"),
    0x0063: ("Stream Deck Mini", 3, 2, 80, "mini"),
    0x0090: ("Stream Deck Mini", 3, 2, 80, "mini"),     # Mini MK.2
    0x00B3: ("Stream Deck Mini", 3, 2, 80, "mini"),
    0x00B8: ("Stream Deck Mini", 3, 2, 80, "mini"),     # Mini (module)
}
TESTED = {0x006D}                        # tried on the real thing
DIALS_OF = {"plus": 4}
STRIP_OF = {"plus": (800, 100), "neo": (248, 58)}
STRIP = 1000                             # the strip's surface id (keys count from 0)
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
                        "serial": d.get("serial_number") or "", "cols": m[1], "rows": m[2], "px": m[3], "model": m[4],
                        "tested": d["product_id"] in TESTED, "dials": DIALS_OF.get(m[4], 0), "strip": STRIP_OF.get(m[4])})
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
        self.model = info.get("model") or ""
        self._lock = threading.Lock()
        self._dev = hid.device()
        try:
            self._dev.open_path(info["path"])
        except Exception as e:
            raise RuntimeError("the Stream Deck is in use by another program (close the Elgato Stream Deck app) "
                               f"or can't be opened ({e})") from None
        self._states = [False] * self.count
        self._dials = [False] * 4

    def close(self):
        with self._lock:
            try:
                self._dev.close()
            except Exception:
                pass

    def _feature(self, data):
        payload = bytearray(17 if self.model == "mini" else 32)
        payload[:len(data)] = bytes(data)
        with self._lock:
            self._dev.send_feature_report(list(payload))

    def reset(self):
        """Back to the deck's own logo screen."""
        self._feature([0x0B, 0x63] if self.model == "mini" else [0x03, 0x02])

    def brightness(self, percent):
        p = max(0, min(100, int(percent)))
        self._feature([0x05, 0x55, 0xAA, 0xD1, 0x01, p] if self.model == "mini" else [0x03, 0x08, p])

    def jpeg(self, image):
        """A PIL image as the key's file (sized to the key, turned the way that model shows it)."""
        from PIL import Image
        im = image.convert("RGB")
        if im.size != (self.px, self.px):
            im = im.resize((self.px, self.px), Image.LANCZOS)
        b = io.BytesIO()
        if self.model == "mini":
            im.rotate(90).transpose(Image.FLIP_TOP_BOTTOM).save(b, "BMP")
            return b.getvalue()
        if self.model != "plus":                  # the + shows its keys the right way up
            im = im.transpose(Image.ROTATE_180)
        im.save(b, "JPEG", quality=94, subsampling=0)
        return b.getvalue()

    def set_strip(self, image):
        """Show a PIL image on the strip (the +'s, above its dials; the Neo's info screen)."""
        from PIL import Image
        w, h = STRIP_OF[self.model]
        im = image.convert("RGB")
        if im.size != (w, h):
            im = im.resize((w, h), Image.LANCZOS)
        if self.model == "neo":
            im = im.transpose(Image.ROTATE_180)
        b = io.BytesIO()
        im.save(b, "JPEG", quality=94, subsampling=0)
        data = b.getvalue()
        if self.model == "neo":
            self._send(data, 8, lambda n, last, page: [0x02, 0x0B, 0, last, n & 0xFF, n >> 8, page & 0xFF, page >> 8])
        else:
            self._send(data, 16, lambda n, last, page: [0x02, 0x0C, 0, 0, 0, 0, w & 0xFF, w >> 8, h & 0xFF, h >> 8, last,
                                                       page & 0xFF, page >> 8, n & 0xFF, n >> 8, 0])

    def _send(self, data, head, header):
        """`data` in 1024-byte reports, each starting with header(bytes in it, 1 on the last, page)."""
        sent, page = 0, 0
        with self._lock:
            while sent < len(data):
                n = min(len(data) - sent, _REPORT - head)
                payload = bytes(header(n, 1 if sent + n == len(data) else 0, page)) + data[sent:sent + n]
                self._dev.write(list(payload + bytes(_REPORT - len(payload))))
                sent, page = sent + n, page + 1

    def set_key(self, key, data):
        """Show `data` (JPEG bytes from jpeg()) on key `key` (0 = top left, row by row)."""
        if not 0 <= key < self.count:
            return
        if self.model == "mini":
            self._send(data, 16, lambda n, last, page: [0x02, 0x01, page, 0, last, key + 1] + [0] * 10)
        else:
            self._send(data, _HEADER, lambda n, last, page: [0x02, 0x07, key, last, n & 0xFF, n >> 8, page & 0xFF, page >> 8])

    def _keys_now(self, now):
        changed = [(k, now[k]) for k in range(self.count) if now[k] != self._states[k]]
        self._states = now
        return changed

    def read(self, timeout_ms=100):
        """What one report says: ("key", k, down) for each key that changed, ("turn", dial, steps), ("push", dial, down),
        ("tap", x, y) on the strip. Empty when none came in time."""
        size = {"mini": 1 + self.count, "plus": 14, "neo": 4 + self.count + 2}.get(self.model, 4 + self.count)
        with self._lock:
            data = self._dev.read(size, timeout_ms)
        if not data:
            return []
        if self.model == "mini":
            return [("key", k, d) for k, d in self._keys_now([bool(x) for x in data[1:1 + self.count]])] \
                if len(data) >= 1 + self.count else []
        if self.model == "plus" and len(data) > 1 and data[1] in (2, 3):
            if data[1] == 2:                                    # the strip: a short or a long touch
                return [("tap", data[6] | data[7] << 8, data[8] | data[9] << 8)] if len(data) >= 10 and data[4] in (1, 2) else []
            if len(data) < 9:
                return []
            if data[4] == 1:                                    # turned: signed clicks
                return [("turn", i, v - 256 if v > 127 else v) for i, v in enumerate(data[5:9]) if v]
            now = [bool(v) for v in data[5:9]]
            out = [("push", i, now[i]) for i in range(4) if now[i] != self._dials[i]]
            self._dials = now
            return out
        if len(data) < 4 + self.count:
            return []
        return [("key", k, d) for k, d in self._keys_now([bool(x) for x in data[4:4 + self.count]])]


# ---- the hardware layer's driver (hal/device.py) ------------------------------------------------------------------
from fizgig.hal.device import DIAL, KEY, TOUCH, Device, Driver, Event, Input, KeyGrid, Surface, register   # noqa: E402
from fizgig.hal.device import STRIP as STRIP_KIND                                                          # noqa: E402


class StreamDeckDevice(Device):
    """A Stream Deck as a hardware-layer device: a grid of picture keys, and the +'s dials and strip."""

    def __init__(self, info):
        self._deck = Deck(info)
        d = self._deck
        self.name = info["name"]
        self.grid = KeyGrid(d.cols, d.rows, d.px)
        self.surfaces = tuple(Surface(k, d.px, d.px, KEY, k % d.cols, k // d.cols) for k in range(d.count))
        self.inputs = tuple(Input(k, KEY, k) for k in range(d.count))
        self.inputs += tuple(Input(i, DIAL) for i in range(info.get("dials") or 0))
        if info.get("strip"):
            self.surfaces += (Surface(STRIP, *info["strip"], STRIP_KIND),)
            if d.model == "plus":
                self.inputs += (Input(STRIP, TOUCH, STRIP),)

    def draw(self, surface, image):
        if surface == STRIP:
            self._deck.set_strip(image)
        else:
            self._deck.set_key(surface, self._deck.jpeg(image))

    def poll(self, timeout_ms=100):
        out = []
        for what, a, b in self._deck.read(timeout_ms):
            if what == "key":
                out.append(Event(KEY, id=a, down=b))
            elif what == "turn":
                out.append(Event(DIAL, id=a, steps=b))
            elif what == "push":
                out.append(Event(DIAL, id=a, down=b))
            else:                                              # a touch on the strip: the deck reports it once, done
                out += [Event(TOUCH, surface=STRIP, x=a, y=b, phase="down", down=True),
                        Event(TOUCH, surface=STRIP, x=a, y=b, phase="up")]
        return out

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
