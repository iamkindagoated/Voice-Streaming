"""Focused tests for the narrow Bridge adapter."""

from __future__ import annotations

import importlib

import pytest

from qnova.bridge import ArduinoBridge, BridgeError, FakeBridge, load_bridge


class _Backend:
    def call(self, name: str, *args: object) -> object:
        if name == "broken":
            raise OSError("serial link down")
        return (name, args)


def test_arduino_bridge_preserves_results_and_adds_rpc_context() -> None:
    bridge = ArduinoBridge(_Backend())

    assert bridge.call("set_relay", 2, True) == ("set_relay", (2, True))
    with pytest.raises(BridgeError, match="broken"):
        bridge.call("broken")


def test_fake_bridge_records_calls_and_supports_handlers() -> None:
    bridge = FakeBridge({"sum": lambda left, right: int(left) + int(right)})

    assert bridge.call("sum", 2, 3) == 5
    assert bridge.calls[0].name == "sum"
    assert bridge.calls[0].args == (2, 3)
    with pytest.raises(BridgeError, match="missing"):
        bridge.call("missing")


def test_laptop_bridge_defaults_to_not_reporting(monkeypatch: pytest.MonkeyPatch) -> None:
    def unavailable(_name: str) -> object:
        raise ImportError("not on App Lab")

    monkeypatch.setattr(importlib, "import_module", unavailable)

    bridge = load_bridge()

    assert isinstance(bridge, FakeBridge)
    assert bridge.call("get_temp") == -1
    assert bridge.call("get_gas_alarm") == -1
    assert bridge.call("get_relays") == -1
