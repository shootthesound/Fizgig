"""A monitor as a hardware-layer device (Windows): one SCREEN surface the size of the monitor, and TOUCH events from a
finger on a touch panel or the mouse. Fizgig's own borderless window covers the monitor and shows the pictures it is
given - no browser, no page. The monitor stays part of the Windows desktop (a monitor taken off the desktop and driven
directly is another driver's job: see docs/HARDWARE_LAYER.md).

Everything Windows-side happens on the window's own thread (a window's messages go to the thread that made it): draw()
hands the picture over and asks for a repaint; poll() takes the events that thread queued."""
import ctypes
import queue
import sys
import threading
import time

from fizgig.hal.device import SCREEN, TOUCH, Device, Driver, Event, Input, Surface, register

_WIN = sys.platform == "win32"


def _monitors():
    """[{id, name, x, y, width, height, primary}] in real pixels, whatever each monitor's scaling."""
    from ctypes import wintypes
    user = ctypes.windll.user32

    class MONITORINFOEX(ctypes.Structure):
        _fields_ = [("cbSize", wintypes.DWORD), ("rcMonitor", wintypes.RECT), ("rcWork", wintypes.RECT),
                    ("dwFlags", wintypes.DWORD), ("szDevice", wintypes.WCHAR * 32)]

    out = []
    proc = ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(wintypes.RECT),
                              ctypes.c_void_p)

    def each(hmon, _dc, _rc, _l):
        mi = MONITORINFOEX()
        mi.cbSize = ctypes.sizeof(mi)
        if user.GetMonitorInfoW(ctypes.c_void_p(hmon), ctypes.byref(mi)):
            r = mi.rcMonitor
            out.append({"id": mi.szDevice.rsplit("\\", 1)[-1], "x": r.left, "y": r.top, "width": r.right - r.left,
                        "height": r.bottom - r.top, "primary": bool(mi.dwFlags & 1)})
        return 1

    old = user.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))      # per-monitor: real pixels, this thread only
    try:
        user.EnumDisplayMonitors(0, 0, proc(each), 0)
    finally:
        if old:
            user.SetThreadDpiAwarenessContext(ctypes.c_void_p(old))
    out.sort(key=lambda m: (not m["primary"], m["id"]))
    for n, m in enumerate(out, 1):
        m["name"] = f"Screen {n} ({m['width']} x {m['height']}{', main' if m['primary'] else ''})"
    return out


class ScreenDevice(Device):
    def __init__(self, info):
        self.info = info
        self.name = info["name"]
        self.width, self.height = info["width"], info["height"]
        self.surfaces = (Surface(0, self.width, self.height, SCREEN),)
        self.inputs = (Input(0, TOUCH, 0),)
        self._events = queue.Queue()
        self._frame = None                     # (bytes BGRA top-down, w, h) the window paints
        self._lock = threading.Lock()
        self._hwnd = None
        self._ready = threading.Event()
        self._error = ""
        self._looked = time.monotonic()
        self._thread = threading.Thread(target=self._window, name="hal-screen", daemon=True)
        self._thread.start()
        self._ready.wait(5.0)
        if not self._hwnd:
            raise RuntimeError(self._error or "the screen's window couldn't be opened")

    # ---- the device ---------------------------------------------------------------------------------------------
    def draw(self, surface, image):
        from PIL import Image
        im = image.convert("RGB")
        if im.size != (self.width, self.height):
            im = im.resize((self.width, self.height), Image.LANCZOS)
        data = im.tobytes("raw", "BGRX")
        with self._lock:
            self._frame = (data, self.width, self.height)
        if self._hwnd:
            ctypes.windll.user32.InvalidateRect(self._hwnd, None, False)

    def poll(self, timeout_ms=100):
        now = time.monotonic()
        if now - self._looked > 2.0:           # unplugged, or another resolution: closed, and opened again as it now is
            self._looked = now
            if not any(all(m[k] == self.info[k] for k in ("id", "x", "y", "width", "height")) for m in _monitors()):
                raise RuntimeError("Not connected")
        out = []
        try:
            out.append(self._events.get(timeout=max(0.0, timeout_ms / 1000.0)))
            while True:
                out.append(self._events.get_nowait())
        except queue.Empty:
            pass
        return out

    def reset(self):
        from PIL import Image
        self.draw(0, Image.new("RGB", (self.width, self.height), (0, 0, 0)))

    def close(self):
        if self._hwnd:
            ctypes.windll.user32.PostMessageW(self._hwnd, 0x0010, 0, 0)       # WM_CLOSE
        self._thread.join(2.0)
        self._hwnd = None

    # ---- the window's thread ------------------------------------------------------------------------------------
    def _window(self):
        from ctypes import wintypes
        user, gdi, kernel = ctypes.windll.user32, ctypes.windll.gdi32, ctypes.windll.kernel32
        user.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))
        LRESULT = ctypes.c_ssize_t
        WNDPROC = ctypes.WINFUNCTYPE(LRESULT, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)
        user.DefWindowProcW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
        user.DefWindowProcW.restype = LRESULT

        class WNDCLASS(ctypes.Structure):
            _fields_ = [("style", wintypes.UINT), ("lpfnWndProc", WNDPROC), ("cbClsExtra", ctypes.c_int),
                        ("cbWndExtra", ctypes.c_int), ("hInstance", wintypes.HINSTANCE), ("hIcon", wintypes.HICON),
                        ("hCursor", wintypes.HANDLE), ("hbrBackground", wintypes.HBRUSH),
                        ("lpszMenuName", wintypes.LPCWSTR), ("lpszClassName", wintypes.LPCWSTR)]

        class PAINTSTRUCT(ctypes.Structure):
            _fields_ = [("hdc", wintypes.HDC), ("fErase", wintypes.BOOL), ("rcPaint", wintypes.RECT),
                        ("fRestore", wintypes.BOOL), ("fIncUpdate", wintypes.BOOL), ("rgbReserved", ctypes.c_byte * 32)]

        class BITMAPINFOHEADER(ctypes.Structure):
            _fields_ = [("biSize", wintypes.DWORD), ("biWidth", ctypes.c_long), ("biHeight", ctypes.c_long),
                        ("biPlanes", wintypes.WORD), ("biBitCount", wintypes.WORD), ("biCompression", wintypes.DWORD),
                        ("biSizeImage", wintypes.DWORD), ("biXPelsPerMeter", ctypes.c_long),
                        ("biYPelsPerMeter", ctypes.c_long), ("biClrUsed", wintypes.DWORD),
                        ("biClrImportant", wintypes.DWORD)]

        down = [False]

        def xy(lp):
            return ctypes.c_short(lp & 0xFFFF).value, ctypes.c_short((lp >> 16) & 0xFFFF).value

        def proc(hwnd, msg, wp, lp):
            if msg == 0x000F:                                   # WM_PAINT
                ps = PAINTSTRUCT()
                dc = user.BeginPaint(hwnd, ctypes.byref(ps))
                with self._lock:
                    fr = self._frame
                if fr:
                    bi = BITMAPINFOHEADER(ctypes.sizeof(BITMAPINFOHEADER), fr[1], -fr[2], 1, 32, 0, 0, 0, 0, 0, 0)
                    gdi.SetDIBitsToDevice(dc, 0, 0, fr[1], fr[2], 0, 0, 0, fr[2], fr[0], ctypes.byref(bi), 0)
                user.EndPaint(hwnd, ctypes.byref(ps))
                return 0
            if msg == 0x0014:                                   # WM_ERASEBKGND: the picture covers it all
                return 1
            if msg == 0x0201:                                   # WM_LBUTTONDOWN (a touch arrives as this too)
                down[0] = True
                user.SetCapture(hwnd)
                x, y = xy(lp)
                self._events.put(Event(TOUCH, surface=0, x=x, y=y, phase="down", down=True))
                return 0
            if msg == 0x0200 and down[0]:                       # WM_MOUSEMOVE, while down
                x, y = xy(lp)
                self._events.put(Event(TOUCH, surface=0, x=x, y=y, phase="move", down=True))
                return 0
            if msg == 0x0202:                                   # WM_LBUTTONUP
                down[0] = False
                user.ReleaseCapture()
                x, y = xy(lp)
                self._events.put(Event(TOUCH, surface=0, x=x, y=y, phase="up"))
                return 0
            if msg == 0x0010:                                   # WM_CLOSE
                user.DestroyWindow(hwnd)
                return 0
            if msg == 0x0002:                                   # WM_DESTROY
                user.PostQuitMessage(0)
                return 0
            return user.DefWindowProcW(hwnd, msg, wp, lp)

        self._proc = WNDPROC(proc)                              # kept: Windows calls it for the window's whole life
        hinst = kernel.GetModuleHandleW(None)
        cls = WNDCLASS()
        cls.lpfnWndProc = self._proc
        cls.hInstance = hinst
        cls.lpszClassName = f"FizgigHalScreen{id(self)}"
        user.LoadCursorW.restype = wintypes.HANDLE
        cls.hCursor = user.LoadCursorW(None, ctypes.c_void_p(32512))    # the arrow
        if not user.RegisterClassW(ctypes.byref(cls)):
            self._error = "the screen's window class couldn't be registered"
            self._ready.set()
            return
        user.CreateWindowExW.restype = wintypes.HWND
        user.CreateWindowExW.argtypes = [wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
                                         ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.HWND,
                                         wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID]
        i = self.info
        # WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE: no taskbar button, and a tap never takes the keyboard from the page
        hwnd = user.CreateWindowExW(0x00000080 | 0x08000000, cls.lpszClassName, "Fizgig", 0x80000000,   # WS_POPUP
                                    i["x"], i["y"], i["width"], i["height"], None, None, hinst, None)
        if not hwnd:
            self._error = "the screen's window couldn't be made"
            self._ready.set()
            return
        # no press-and-hold gesture: Windows would keep a finger's press back until it lifts, and no hold could work
        gesture = (wintypes.DWORD * 3)(0, 0, 1)                 # GESTURECONFIG: every gesture, want none, block all
        user.SetGestureConfig.argtypes = [wintypes.HWND, wintypes.DWORD, wintypes.UINT, ctypes.c_void_p, wintypes.UINT]
        user.SetGestureConfig(hwnd, 0, 1, gesture, ctypes.sizeof(gesture))
        self._hwnd = hwnd
        user.ShowWindow(hwnd, 4)                                # SW_SHOWNOACTIVATE
        self._ready.set()
        msg = wintypes.MSG()
        while user.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            user.TranslateMessage(ctypes.byref(msg))
            user.DispatchMessageW(ctypes.byref(msg))
        user.UnregisterClassW(cls.lpszClassName, hinst)


@register
class ScreenDriver(Driver):
    key = "screen"
    label = "A monitor (HDMI / DisplayPort screen, touch or not)"

    def available(self):
        return "" if _WIN else "Screens as devices need Windows for now"

    def find(self):
        return _monitors() if _WIN else []

    def open(self, info):
        return ScreenDevice(info)
