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


class FakeVolumes:
    """A Multi-Output Device (id 1) made of speakers (2) and BlackHole (3); AirPods (4) stand alone."""

    names = {1: "Therapy Output", 2: "MacBook Air Speakers", 3: "BlackHole 2ch", 4: "AirPods"}

    def __init__(self, default=1):
        self.default, self.levels = default, {2: 0.3, 3: 1.0, 4: 0.5}

    def install(self, monkeypatch):
        monkeypatch.setattr(so, "available", lambda: True)
        monkeypatch.setattr(so, "_default_output_id", lambda: self.default)
        monkeypatch.setattr(so, "_device_name", self.names.get)
        monkeypatch.setattr(so, "_sub_devices", lambda d: [2, 3] if d == 1 else [])
        monkeypatch.setattr(so, "_device_volume", self.levels.get)
        monkeypatch.setattr(so, "_set_device_volume", self.set)

    def set(self, dev, value):
        if dev not in self.levels:
            return False
        self.levels[dev] = value
        return True


def test_volume_goes_to_the_speakers_inside_the_multi_output_never_the_loopback(monkeypatch):
    mac = FakeVolumes()
    mac.install(monkeypatch)
    assert so.output_volume() == 0.3
    assert so.set_output_volume(0.8)
    assert mac.levels == {2: 0.8, 3: 1.0, 4: 0.5}  # BlackHole's level is the recording level
    assert so.set_output_volume(7) and mac.levels[2] == 1.0  # clamped


def test_volume_of_a_plain_output_and_of_a_capture_only_output(monkeypatch):
    mac = FakeVolumes(default=4)
    mac.install(monkeypatch)
    assert so.output_volume() == 0.5 and so.set_output_volume(0.2) and mac.levels[4] == 0.2
    mac.default = 3  # sound going only to the loopback: nothing to listen through
    assert so.output_volume() is None and not so.set_output_volume(0.9) and mac.levels[3] == 1.0


def test_recorder_tracks_loopback_peak_without_int16_overflow(tmp_path):
    from therapy_notes.client.audio.recorder import AudioRecorder

    rec = AudioRecorder(tmp_path)
    rec._recording = True
    rec._loopback_cb(np.zeros((160, 1), dtype=np.int16), 160, None, None)
    assert rec.loopback_peak == 0  # unrouted BlackHole: pure digital zero
    rec._loopback_cb(np.array([[3], [-32768]], dtype=np.int16), 2, None, None)
    assert rec.loopback_peak == 32768
