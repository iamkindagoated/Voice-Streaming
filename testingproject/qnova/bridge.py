"""Narrow Bridge RPC boundary and a deterministic laptop implementation."""

from __future__ import annotations

import importlib
import logging
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Protocol, cast, runtime_checkable

LOGGER = logging.getLogger(__name__)


class BridgeError(RuntimeError):
    """Raised when a Bridge RPC cannot be completed."""


@runtime_checkable
class BridgeProtocol(Protocol):
    """The sole Bridge operation used by the Linux-side application."""

    def call(self, name: str, *args: object) -> object:
        """Invoke a named STM32 RPC and return its unmodified result."""


class _ArduinoBridgeObject(Protocol):
    def call(self, name: str, *args: object) -> object: ...


@dataclass(frozen=True, slots=True)
class BridgeCall:
    """One call captured by :class:`FakeBridge` for assertions and diagnostics."""

    name: str
    args: tuple[object, ...]


class ArduinoBridge:
    """Adapt the App Lab Bridge object without leaking it into domain code."""

    def __init__(self, backend: _ArduinoBridgeObject) -> None:
        self._backend = backend

    def call(self, name: str, *args: object) -> object:
        """Invoke one RPC and add the RPC name to any raised error."""

        try:
            return self._backend.call(name, *args)
        except Exception as exc:
            raise BridgeError(f"Bridge RPC {name!r} failed: {exc}") from exc


BridgeHandler = Callable[..., object]


class FakeBridge:
    """Thread-safe laptop Bridge whose sensor defaults mean "not reporting".

    Callers opt into any actual reading by supplying a response.  This keeps the
    default fake from silently presenting made-up environmental measurements.
    """

    _DEFAULT_RESPONSES: Mapping[str, object] = {
        "get_temp": -1,
        "get_hum": -1,
        "get_lpg": -1,
        "get_aqi": -1,
        "get_amps": -1,
        "get_watts": -1,
        "get_vib": -1,
        "get_relays": -1,
        "get_gas_alarm": -1,
        "get_warmup": -1,
        "set_relay": None,
        "set_relay_packed": None,
    }

    def __init__(
        self,
        responses: Mapping[str, object | BridgeHandler] | None = None,
    ) -> None:
        self._responses: dict[str, object | BridgeHandler] = dict(self._DEFAULT_RESPONSES)
        if responses is not None:
            self._responses.update(responses)
        self._calls: list[BridgeCall] = []
        self._lock = threading.Lock()

    @property
    def calls(self) -> tuple[BridgeCall, ...]:
        """Return an immutable snapshot of calls made so far."""

        with self._lock:
            return tuple(self._calls)

    def set_response(self, name: str, response: object | BridgeHandler) -> None:
        """Set a fixed response or callable handler for a named RPC."""

        with self._lock:
            self._responses[name] = response

    def call(self, name: str, *args: object) -> object:
        """Record a call and resolve its configured response."""

        with self._lock:
            self._calls.append(BridgeCall(name, args))
            try:
                response = self._responses[name]
            except KeyError as exc:
                raise BridgeError(f"Fake Bridge has no response for RPC {name!r}") from exc
        return response(*args) if callable(response) else response


def load_bridge() -> BridgeProtocol:
    """Return the App Lab Bridge on-board, or a no-reading fake on a laptop."""

    try:
        module = importlib.import_module("arduino.app_utils")
        backend = cast(_ArduinoBridgeObject, vars(module)["Bridge"])
    except (ImportError, KeyError):
        LOGGER.info("Arduino Bridge unavailable; using laptop fake")
        return FakeBridge()
    LOGGER.info("Arduino Bridge available")
    return ArduinoBridge(backend)
