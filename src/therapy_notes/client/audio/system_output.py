"""Read and switch the Mac's default sound output (CoreAudio via ctypes).

The client's voice is only recorded if Zoom plays into the Multi-Output Device
("Therapy Output") that copies audio to BlackHole. macOS quietly moves the
default output elsewhere (headphones connecting, or the user picking speakers
again because volume keys don't work on a Multi-Output Device), and then the
client track records pure digital silence. This module lets the app check the
current output live (sounddevice only sees the device list from start-up) and
switch to "Therapy Output" for the length of a session.

Every function is best effort: on non-macOS or any CoreAudio error it returns
None/False rather than raising, so recording never depends on it.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import logging
import sys
from dataclasses import dataclass

log = logging.getLogger(__name__)


def _fourcc(code: str) -> int:
    return int.from_bytes(code.encode("ascii"), "big")


_SYSTEM_OBJECT = 1
_DEVICES = _fourcc("dev#")
_DEFAULT_OUTPUT = _fourcc("dOut")
_NAME = _fourcc("lnam")
_STREAMS = _fourcc("stm#")
_SCOPE_GLOBAL = _fourcc("glob")
_SCOPE_OUTPUT = _fourcc("outp")
_ELEMENT_MAIN = 0
_SUB_DEVICES = _fourcc("agrp")      # active sub-devices of a Multi-Output / aggregate device
_VIRTUAL_VOLUME = _fourcc("vmvc")   # what the volume keys move: one 0–1 value for the device
_VOLUME = _fourcc("volm")           # per-element volume, for devices without the virtual one
_MUTE = _fourcc("mute")
_UTF8 = 0x08000100


class _Address(ctypes.Structure):
    _fields_ = [("selector", ctypes.c_uint32), ("scope", ctypes.c_uint32), ("element", ctypes.c_uint32)]


_ca = _cf = None
if sys.platform == "darwin":
    try:
        _ca = ctypes.cdll.LoadLibrary(ctypes.util.find_library("CoreAudio"))
        _cf = ctypes.cdll.LoadLibrary(ctypes.util.find_library("CoreFoundation"))
        _ca.AudioObjectGetPropertyDataSize.argtypes = [
            ctypes.c_uint32, ctypes.POINTER(_Address), ctypes.c_uint32, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32)]
        _ca.AudioObjectGetPropertyData.argtypes = [
            ctypes.c_uint32, ctypes.POINTER(_Address), ctypes.c_uint32, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p]
        _ca.AudioObjectSetPropertyData.argtypes = [
            ctypes.c_uint32, ctypes.POINTER(_Address), ctypes.c_uint32, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_void_p]
        for fn in ("AudioObjectGetPropertyDataSize", "AudioObjectGetPropertyData", "AudioObjectSetPropertyData"):
            getattr(_ca, fn).restype = ctypes.c_int32
        _cf.CFStringGetCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_long, ctypes.c_uint32]
        _cf.CFStringGetCString.restype = ctypes.c_bool
        _cf.CFRelease.argtypes = [ctypes.c_void_p]
    except (OSError, AttributeError, TypeError):
        log.warning("CoreAudio unavailable; sound output checks disabled", exc_info=True)
        _ca = _cf = None


def available() -> bool:
    return _ca is not None


def _addr(selector: int, scope: int = _SCOPE_GLOBAL) -> _Address:
    return _Address(selector, scope, _ELEMENT_MAIN)


def _data_size(obj: int, selector: int, scope: int = _SCOPE_GLOBAL) -> int | None:
    size = ctypes.c_uint32(0)
    a = _addr(selector, scope)
    if _ca.AudioObjectGetPropertyDataSize(obj, ctypes.byref(a), 0, None, ctypes.byref(size)) != 0:
        return None
    return size.value


def _device_ids() -> list[int]:
    size = _data_size(_SYSTEM_OBJECT, _DEVICES)
    if not size:
        return []
    ids = (ctypes.c_uint32 * (size // 4))()
    io = ctypes.c_uint32(size)
    a = _addr(_DEVICES)
    if _ca.AudioObjectGetPropertyData(_SYSTEM_OBJECT, ctypes.byref(a), 0, None, ctypes.byref(io), ids) != 0:
        return []
    return list(ids)[: io.value // 4]


def _device_name(dev: int) -> str | None:
    ref = ctypes.c_void_p()
    io = ctypes.c_uint32(ctypes.sizeof(ref))
    a = _addr(_NAME)
    if _ca.AudioObjectGetPropertyData(dev, ctypes.byref(a), 0, None, ctypes.byref(io), ctypes.byref(ref)) != 0:
        return None
    if not ref.value:
        return None
    try:
        buf = ctypes.create_string_buffer(512)
        return buf.value.decode("utf-8") if _cf.CFStringGetCString(ref, buf, len(buf), _UTF8) else None
    finally:
        _cf.CFRelease(ref)


def _has_output(dev: int) -> bool:
    return bool(_data_size(dev, _STREAMS, _SCOPE_OUTPUT))


def _default_output_id() -> int | None:
    dev = ctypes.c_uint32(0)
    io = ctypes.c_uint32(4)
    a = _addr(_DEFAULT_OUTPUT)
    if _ca.AudioObjectGetPropertyData(_SYSTEM_OBJECT, ctypes.byref(a), 0, None, ctypes.byref(io),
                                      ctypes.byref(dev)) != 0:
        return None
    return dev.value or None


def output_devices() -> list[str]:
    """Names of devices that can play sound."""
    if not available():
        return []
    try:
        return [n for d in _device_ids() if _has_output(d) and (n := _device_name(d))]
    except Exception:  # noqa: BLE001
        log.warning("could not list output devices", exc_info=True)
        return []


def default_output() -> str | None:
    """Name of the current default sound output, or None if unknown."""
    if not available():
        return None
    try:
        dev = _default_output_id()
        return _device_name(dev) if dev else None
    except Exception:  # noqa: BLE001
        log.warning("could not read default output", exc_info=True)
        return None


def set_default_output(name: str) -> bool:
    """Make the output device called *name* the default. True on success."""
    if not available():
        return False
    try:
        for d in _device_ids():
            if _device_name(d) == name and _has_output(d):
                dev = ctypes.c_uint32(d)
                a = _addr(_DEFAULT_OUTPUT)
                ok = _ca.AudioObjectSetPropertyData(_SYSTEM_OBJECT, ctypes.byref(a), 0, None, 4,
                                                    ctypes.byref(dev)) == 0
                return ok and default_output() == name
    except Exception:  # noqa: BLE001
        log.warning("could not set default output", exc_info=True)
    return False


# ── Volume ────────────────────────────────────────────────────────────────────
#
# macOS disables the volume keys and the menu-bar slider while a Multi-Output
# Device is the default output. Its sub-devices (the speakers or headphones)
# still have their own volume, so the app offers a slider that sets it there.
# The loopback sub-device is never touched: its level is the recording level.


def _get_f32(dev: int, selector: int, element: int) -> float | None:
    val = ctypes.c_float(0)
    io = ctypes.c_uint32(4)
    a = _Address(selector, _SCOPE_OUTPUT, element)
    if _ca.AudioObjectGetPropertyData(dev, ctypes.byref(a), 0, None, ctypes.byref(io), ctypes.byref(val)) != 0:
        return None
    return float(val.value)


def _set_f32(dev: int, selector: int, element: int, value: float) -> bool:
    val = ctypes.c_float(value)
    a = _Address(selector, _SCOPE_OUTPUT, element)
    return _ca.AudioObjectSetPropertyData(dev, ctypes.byref(a), 0, None, 4, ctypes.byref(val)) == 0


def _unmute(dev: int) -> None:
    for element in (0, 1, 2):
        val = ctypes.c_uint32(0)
        a = _Address(_MUTE, _SCOPE_OUTPUT, element)
        _ca.AudioObjectSetPropertyData(dev, ctypes.byref(a), 0, None, 4, ctypes.byref(val))


def _device_volume(dev: int) -> float | None:
    for selector, elements in ((_VIRTUAL_VOLUME, (0,)), (_VOLUME, (0,)), (_VOLUME, (1, 2))):
        values = [v for e in elements if (v := _get_f32(dev, selector, e)) is not None]
        if values:
            return max(values)
    return None


def _set_device_volume(dev: int, value: float) -> bool:
    for selector, elements in ((_VIRTUAL_VOLUME, (0,)), (_VOLUME, (0,)), (_VOLUME, (1, 2))):
        if any([_set_f32(dev, selector, e, value) for e in elements]):
            if value > 0:
                _unmute(dev)
            return True
    return False


def _sub_devices(dev: int) -> list[int]:
    size = _data_size(dev, _SUB_DEVICES)
    if not size:
        return []
    ids = (ctypes.c_uint32 * (size // 4))()
    io = ctypes.c_uint32(size)
    a = _addr(_SUB_DEVICES)
    if _ca.AudioObjectGetPropertyData(dev, ctypes.byref(a), 0, None, ctypes.byref(io), ids) != 0:
        return []
    return list(ids)[: io.value // 4]


def _is_capture(name: str | None, exclude: tuple[str, ...]) -> bool:
    name = (name or "").lower()
    return "blackhole" in name or any(x and x.lower() in name for x in exclude)


def _listening_devices(exclude: tuple[str, ...]) -> list[int]:
    """The device(s) the user actually hears through the current output."""
    dev = _default_output_id()
    if not dev:
        return []
    subs = _sub_devices(dev)
    if not subs:
        return [] if _is_capture(_device_name(dev), exclude) else [dev]
    return [d for d in subs if not _is_capture(_device_name(d), exclude) and _device_volume(d) is not None]


def output_volume(exclude: tuple[str, ...] = ()) -> float | None:
    """Listening volume (0–1) of the current output, or None if it can't be read.

    *exclude* names capture devices (the loopback) whose level must stay as is.
    """
    if not available():
        return None
    try:
        values = [v for d in _listening_devices(exclude) if (v := _device_volume(d)) is not None]
        return max(values) if values else None
    except Exception:  # noqa: BLE001
        log.warning("could not read output volume", exc_info=True)
        return None


def set_output_volume(value: float, exclude: tuple[str, ...] = ()) -> bool:
    """Set the listening volume (0–1) of the current output. True if any device took it."""
    if not available():
        return False
    value = min(1.0, max(0.0, value))
    try:
        return any([_set_device_volume(d, value) for d in _listening_devices(exclude)])
    except Exception:  # noqa: BLE001
        log.warning("could not set output volume", exc_info=True)
        return False


@dataclass
class OutputCheck:
    ok: bool
    current: str | None
    message: str = ""


class SessionOutput:
    """Routes system sound to the capture device for one session, then puts it back.

    engage() switches to *target* (when auto_switch) and reports whether
    sound is going there; restore() switches back to the previous output, but
    only if the user hasn't picked another one themselves in the meantime.
    """

    def __init__(self, target: str, auto_switch: bool = True) -> None:
        self.target = target
        self.auto_switch = auto_switch
        self._previous: str | None = None

    def engage(self) -> OutputCheck:
        self._previous = None
        current = default_output()
        if current is None:  # can't tell (not macOS, CoreAudio error): don't nag
            return OutputCheck(True, None)
        if current == self.target:
            return OutputCheck(True, current)
        if self.target not in output_devices():
            return OutputCheck(False, current,
                               f"'{self.target}' sound output not found — the client's voice won't be "
                               "recorded. Run Setup.")
        if self.auto_switch and set_default_output(self.target):
            self._previous = current
            log.info("sound output switched from %r to %r for the session", current, self.target)
            return OutputCheck(True, self.target)
        return OutputCheck(False, current,
                           f"Sound output is '{current}', not '{self.target}' — "
                           "the client's voice won't be recorded.")

    def check(self) -> OutputCheck:
        """Is sound still going to the target? (macOS can move it mid-session.)"""
        current = default_output()
        if current is None or current == self.target:
            return OutputCheck(True, current)
        return OutputCheck(False, current,
                           f"Sound output changed to '{current}' — the client's voice isn't being recorded. "
                           f"Switch it back to '{self.target}'.")

    def restore(self) -> None:
        previous, self._previous = self._previous, None
        if previous and default_output() == self.target:
            if set_default_output(previous):
                log.info("sound output restored to %r", previous)
