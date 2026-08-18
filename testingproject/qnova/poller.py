"""Resilient Bridge polling at the deterministic hardware/data boundary."""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum

from qnova.bridge import BridgeProtocol, FakeBridge
from qnova.config import SensorConfig
from qnova.db import Database
from qnova.models import DataSource, GasEvent, Reading, RelayEvent, VibEvent

LOGGER = logging.getLogger(__name__)


class SensorReadMode(StrEnum):
    """The Bridge sensor acquisition path selected for this poller process."""

    BULK = "bulk"
    INDIVIDUAL = "individual"


@dataclass(frozen=True, slots=True)
class SensorSnapshot:
    """One board snapshot after unit conversion and sentinel filtering."""

    values: Mapping[str, float]
    relay_mask: int | None = None
    vibration_mask: int | None = None
    gas_alarm: int | None = None
    warmup: int | None = None


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    if result == -1.0 or not math.isfinite(result):
        return None
    return result


def _mask(value: object) -> int | None:
    number = _number(value)
    if number is None or not number.is_integer() or number < 0:
        return None
    return int(number)


def _bulk_values(payload: Mapping[str, object]) -> dict[str, float]:
    rules = {
        "temp": ("temp", 0.1),
        "hum": ("hum", 1.0),
        "lpg": ("lpg", 1.0),
        "aqi": ("aqi", 1.0),
        "watts": ("watts", 1.0),
    }
    values: dict[str, float] = {}
    for raw_name, (sensor, scale) in rules.items():
        number = _number(payload.get(raw_name))
        if number is not None:
            values[sensor] = number * scale

    # Bulk JSON is already expressed in amperes.  The legacy singular field is
    # circuit one; inventing a second circuit value would violate provenance.
    amps1 = _number(payload.get("amps1"))
    if amps1 is None:
        amps1 = _number(payload.get("amps"))
    if amps1 is not None:
        values["amps1"] = amps1
    amps2 = _number(payload.get("amps2"))
    if amps2 is not None:
        values["amps2"] = amps2
    return values


def _snapshot_from_bulk(raw: object) -> SensorSnapshot:
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    if isinstance(raw, str):
        raw = json.loads(raw)
    if not isinstance(raw, dict):
        raise ValueError("get_sensors did not return a JSON object")
    payload: Mapping[str, object] = raw
    warmup_value = payload.get("warm", payload.get("warmup"))
    return SensorSnapshot(
        values=_bulk_values(payload),
        relay_mask=_mask(payload.get("relays")),
        vibration_mask=_mask(payload.get("vib")),
        gas_alarm=_mask(payload.get("gas")),
        warmup=_mask(warmup_value),
    )


class SensorReader:
    """Select bulk JSON once, falling back permanently if unsupported at startup."""

    def __init__(self, bridge: BridgeProtocol) -> None:
        self._bridge = bridge
        self._mode: SensorReadMode | None = None

    @property
    def mode(self) -> SensorReadMode | None:
        """Return the selected read path, or ``None`` before the first read."""

        return self._mode

    def read(self) -> SensorSnapshot:
        """Read and convert one complete snapshot through the selected path."""

        if self._mode is SensorReadMode.BULK:
            return _snapshot_from_bulk(self._bridge.call("get_sensors"))
        if self._mode is SensorReadMode.INDIVIDUAL:
            return self._read_individual()
        try:
            snapshot = _snapshot_from_bulk(self._bridge.call("get_sensors"))
        except Exception as exc:
            self._mode = SensorReadMode.INDIVIDUAL
            LOGGER.info("Bridge sensor path: individual RPCs (%s)", exc)
            return self._read_individual()
        self._mode = SensorReadMode.BULK
        LOGGER.info("Bridge sensor path: bulk JSON")
        return snapshot

    def _optional_call(self, name: str) -> tuple[bool, object | None]:
        try:
            return True, self._bridge.call(name)
        except Exception as exc:
            LOGGER.warning("Bridge sensor RPC %s failed: %s", name, exc)
            return False, None

    def _read_individual(self) -> SensorSnapshot:
        readings = (
            ("get_temp", "temp", 0.1),
            ("get_hum", "hum", 1.0),
            ("get_lpg", "lpg", 1.0),
            ("get_aqi", "aqi", 1.0),
            ("get_amps", "amps1", 0.001),
            ("get_watts", "watts", 1.0),
        )
        values: dict[str, float] = {}
        successful = False
        for rpc, sensor, scale in readings:
            ok, raw = self._optional_call(rpc)
            successful = successful or ok
            number = _number(raw)
            if number is not None:
                values[sensor] = number * scale
        states, state_success = self._read_individual_states()
        if not successful and not state_success:
            raise RuntimeError("all individual Bridge sensor RPCs failed")
        return SensorSnapshot(values=values, **states)

    def _read_individual_states(self) -> tuple[dict[str, int | None], bool]:
        fields = {
            "relay_mask": "get_relays",
            "vibration_mask": "get_vib",
            "gas_alarm": "get_gas_alarm",
            "warmup": "get_warmup",
        }
        result: dict[str, int | None] = {}
        successful = False
        for field, rpc in fields.items():
            ok, raw = self._optional_call(rpc)
            successful = successful or ok
            result[field] = _mask(raw)
        return result, successful


class SensorPoller:
    """Poll sensors in a daemon thread and persist only observed board facts."""

    def __init__(
        self,
        database: Database,
        bridge: BridgeProtocol,
        config: SensorConfig,
        *,
        source: DataSource = "board",
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._database = database
        self._reader = SensorReader(bridge)
        self._hardware_connected = not isinstance(bridge, FakeBridge)
        self._config = config
        self._source = source
        self._clock = clock
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._runtime_prefix = "poller" if source == "board" else f"poller.{source}"
        self._last_seen = self._load_last_seen()
        self._relay_mask = self._load_runtime_int("relay_mask")
        self._vibration_mask = self._load_runtime_int("vibration_mask")
        self._gas_alarm = self._load_runtime_int("gas_alarm")

    @property
    def read_mode(self) -> SensorReadMode | None:
        """Return the currently selected Bridge read path."""

        return self._reader.mode

    @property
    def last_seen(self) -> Mapping[str, int]:
        """Return the newest successfully stored timestamp for each sensor."""

        return dict(self._last_seen)

    @property
    def is_running(self) -> bool:
        """Return whether the daemon polling thread is alive."""

        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        """Start one daemon polling thread; repeated calls are idempotent."""

        if self.is_running:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="qnova-poller", daemon=True)
        self._thread.start()

    def stop(self, timeout_s: float | None = None) -> None:
        """Request shutdown and wait briefly for the daemon to exit."""

        self._stop.set()
        if self._thread is not None:
            timeout = timeout_s if timeout_s is not None else self._config.poll_interval_s + 1.0
            self._thread.join(timeout=max(0.0, timeout))

    def poll_once(self) -> bool:
        """Run one failure-contained poll and return whether the Bridge read worked."""

        try:
            snapshot = self._reader.read()
            ts = int(self._clock())
            self._store_snapshot(snapshot, ts)
            self._set_runtime("connected", self._hardware_connected)
            self._set_runtime("last_poll_ts", ts)
            self._set_runtime("read_mode", self._reader.mode.value if self._reader.mode else None)
            return True
        except Exception:
            LOGGER.exception("Sensor poll failed; the polling loop will continue")
            self._set_runtime("connected", False)
            return False

    def _run(self) -> None:
        while not self._stop.is_set():
            self.poll_once()
            self._stop.wait(self._config.poll_interval_s)

    def _store_snapshot(self, snapshot: SensorSnapshot, ts: int) -> None:
        readings = [Reading(ts, name, value, self._source) for name, value in snapshot.values.items()]
        try:
            self._database.insert_readings(readings)
        except Exception:
            LOGGER.exception("Could not persist sensor readings at %s", ts)
        else:
            self._last_seen.update({item.sensor: ts for item in readings})
            self._set_runtime("last_seen", self._last_seen)
        self._observe_relays(snapshot.relay_mask, ts)
        self._observe_vibration(snapshot.vibration_mask, ts)
        self._observe_gas_alarm(snapshot.gas_alarm, ts)
        if snapshot.warmup is not None:
            self._set_runtime("warmup", snapshot.warmup)
            warmup_key = self._runtime_key("warmup_started_ts")
            if snapshot.warmup == 1 and self._database.get_runtime(warmup_key) is None:
                self._set_runtime("warmup_started_ts", ts)
            elif snapshot.warmup == 0:
                self._set_runtime("warmup_started_ts", None)

    def _observe_relays(self, current: int | None, ts: int) -> None:
        if current is None:
            return
        current &= 0b1111
        previous = self._relay_mask
        if previous is not None:
            changed = previous ^ current
            for channel in range(4):
                if changed & (1 << channel):
                    self._store_relay_transition(channel, bool(current & (1 << channel)), ts)
        self._relay_mask = current
        self._set_runtime("relay_mask", current)

    def _store_relay_transition(self, channel: int, state: bool, ts: int) -> None:
        intent = self._matching_intent(channel, state, ts)
        trigger = "board" if intent is None else intent[1]
        try:
            self._database.insert_relay_event(
                RelayEvent(ts, channel, state, trigger, self._source)
            )
        except Exception:
            LOGGER.exception("Could not persist relay %s transition", channel)
            return
        if intent is not None:
            try:
                self._database.execute(
                    "UPDATE relay_intents SET observed=1 WHERE id=? AND observed=0",
                    (intent[0],),
                )
            except Exception:
                LOGGER.exception("Could not mark relay intent %s observed", intent[0])

    def _matching_intent(self, channel: int, state: bool, ts: int) -> tuple[int, str] | None:
        if self._source != "board":
            return None
        cutoff = ts - max(1, math.ceil(self._config.poll_interval_s * 2.0))
        try:
            rows = self._database.query(
                "SELECT id,trigger FROM relay_intents WHERE source='board' AND observed=0 "
                "AND channel=? AND state=? AND ts>=? AND ts<=? ORDER BY ts DESC,id DESC LIMIT 1",
                (channel, int(state), cutoff, ts),
            )
        except Exception:
            LOGGER.exception("Could not correlate relay intent")
            return None
        if not rows:
            return None
        return int(rows[0]["id"]), str(rows[0]["trigger"])

    def _observe_vibration(self, current: int | None, ts: int) -> None:
        if current is None:
            return
        current &= 0b11
        previous = self._vibration_mask
        if previous is not None:
            rising = current & ~previous
            for bit in range(2):
                if rising & (1 << bit):
                    try:
                        self._database.insert_vib_event(VibEvent(ts, bit + 1, self._source))
                    except Exception:
                        LOGGER.exception("Could not persist vibration sensor %s trip", bit + 1)
        self._vibration_mask = current
        self._set_runtime("vibration_mask", current)

    def _observe_gas_alarm(self, current: int | None, ts: int) -> None:
        if current is None:
            return
        current = int(bool(current))
        if self._source == "board" and current == 1 and self._gas_alarm != 1:
            LOGGER.critical(
                "STM32 gas alarm latched: hardware has cut the relays; ventilate and avoid flames"
            )
            try:
                self._database.upsert_gas_event(
                    GasEvent(ts, None, None, None, "alarm", board_latched=True)
                )
            except Exception:
                LOGGER.exception("Could not persist hardware-latched gas event")
        self._gas_alarm = current
        self._set_runtime("gas_alarm", current)

    def _runtime_key(self, suffix: str) -> str:
        return f"{self._runtime_prefix}.{suffix}"

    def _set_runtime(self, suffix: str, value: object) -> None:
        try:
            self._database.set_runtime(self._runtime_key(suffix), value)
        except Exception:
            LOGGER.exception("Could not persist poller runtime state %s", suffix)

    def _load_runtime_int(self, suffix: str) -> int | None:
        try:
            value = self._database.get_runtime(self._runtime_key(suffix))
        except Exception:
            LOGGER.exception("Could not load poller runtime state %s", suffix)
            return None
        return int(value) if isinstance(value, (bool, int)) else None

    def _load_last_seen(self) -> dict[str, int]:
        try:
            value = self._database.get_runtime(self._runtime_key("last_seen"))
        except Exception:
            LOGGER.exception("Could not load sensor last-seen state")
            return {}
        if not isinstance(value, dict):
            return {}
        return {
            str(sensor): int(ts)
            for sensor, ts in value.items()
            if isinstance(sensor, str) and isinstance(ts, int) and not isinstance(ts, bool)
        }
