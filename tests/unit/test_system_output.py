"""Session sound-output routing: switch to the capture device, warn, restore."""
from __future__ import annotations

import numpy as np
import pytest

from therapy_notes.client.audio import system_output as so


class FakeMac:
    def __init__(self, current="MacBook Air Speakers", devices=("MacBook Air Speakers", "Therapy Output"),
                 can_switch=True):
        self.current, self.devices, self.can_switch, self.switches = current, list(devices), can_switch, []

    def install(self, monkeypatch):
        monkeypatch.setattr(so, "default_output", lambda: self.current)
        monkeypatch.setattr(so, "output_devices", lambda: self.devices)
        monkeypatch.setattr(so, "set_default_output", self.set)

    def set(self, name):
        if not self.can_switch or name not in self.devices:
            return False
        self.switches.append(name)
        self.current = name
        return True


def test_switches_for_session_and_restores(monkeypatch):
    mac = FakeMac()
    mac.install(monkeypatch)
    out = so.SessionOutput("Therapy Output")
    assert out.engage().ok and mac.current == "Therapy Output"
    assert out.check().ok
    out.restore()
    assert mac.current == "MacBook Air Speakers"
    assert mac.switches == ["Therapy Output", "MacBook Air Speakers"]


def test_already_on_target_changes_nothing(monkeypatch):
    mac = FakeMac(current="Therapy Output")
    mac.install(monkeypatch)
    out = so.SessionOutput("Therapy Output")
    assert out.engage().ok
    out.restore()
    assert mac.switches == []


def test_user_change_mid_session_is_flagged_and_respected(monkeypatch):
    mac = FakeMac()
    mac.install(monkeypatch)
    out = so.SessionOutput("Therapy Output")
    out.engage()
    mac.current = "AirPods"  # headphones connected mid-session
    check = out.check()
    assert not check.ok and "AirPods" in check.message
    out.restore()
    assert mac.current == "AirPods"  # don't override the user's own choice


def test_warn_only_mode(monkeypatch):
    mac = FakeMac()
    mac.install(monkeypatch)
    check = so.SessionOutput("Therapy Output", auto_switch=False).engage()
    assert not check.ok and "MacBook Air Speakers" in check.message
    assert mac.switches == []


@pytest.mark.parametrize("devices,can_switch,needle", [
    (("MacBook Air Speakers",), True, "not found"),
    (("MacBook Air Speakers", "Therapy Output"), False, "not 'Therapy Output'"),
])
def test_missing_device_or_failed_switch_warns(monkeypatch, devices, can_switch, needle):
    FakeMac(devices=devices, can_switch=can_switch).install(monkeypatch)
    check = so.SessionOutput("Therapy Output").engage()
    assert not check.ok and needle in check.message


def test_unknown_output_does_not_nag(monkeypatch):
    FakeMac(current=None).install(monkeypatch)
    out = so.SessionOutput("Therapy Output")
    assert out.engage().ok and out.check().ok


def test_recorder_tracks_loopback_peak_without_int16_overflow(tmp_path):
    from therapy_notes.client.audio.recorder import AudioRecorder

    rec = AudioRecorder(tmp_path)
    rec._recording = True
    rec._loopback_cb(np.zeros((160, 1), dtype=np.int16), 160, None, None)
    assert rec.loopback_peak == 0  # unrouted BlackHole: pure digital zero
    rec._loopback_cb(np.array([[3], [-32768]], dtype=np.int16), 2, None, None)
    assert rec.loopback_peak == 32768
