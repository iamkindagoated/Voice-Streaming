# QNova agentic intelligence layer

QNova adds deterministic history, reports, and bounded read-only questions to the
existing Arduino UNO Q voice project. The STM32 remains responsible for realtime
control and gas safety. Linux/Python polls Bridge RPCs, stores reported observations,
computes every metric, and optionally asks an LLM to phrase already-computed facts.

## Safety boundary

The LLM is not in the gas alarm path.

- The STM32 compares gas readings with its own threshold, cuts relays, and latches the
  alarm without Linux, a network, or an API response.
- The poller records `get_gas_alarm()` transitions immediately. The red status view is
  selected from that hardware-derived latch state, without an LLM call.
- Python computes baselines, drift, event timing, kWh, costs, projections, and advice
  figures. The LLM receives those facts only as narration input.
- Every model response passes a numeric guard. A timeout, HTTP failure, missing key,
  malformed response, or invented number selects a deterministic local template.
- A gas-safety question in `qnova ask` is routed directly to recorded history and the
  STM32 safety statement; its wording is never sent to the LLM.

This separation is deliberate: a generative model and venue Wi-Fi are unsuitable
dependencies for a safety action. Configuration values such as `warn_ppm` and
`alarm_ppm` control Linux-side analysis and display; they do not reconfigure the
STM32 cutoff logic.

## Architecture

```text
STM32 sensors and relay safety
            │ Bridge RPC
            ▼
poller ──> SQLite (UTC timestamps, WAL, board/sim provenance)
            │
            ├── pure gas, energy, and comfort metrics
            │       └── feature facts ──> guarded LLM or local template
            │
            ├── Rich CLI reports and live hardware-alarm status
            └── bounded read-only agent tools (iteration cap)
```

The poller drops the board's `-1` no-reading sentinel before persistence. A legitimate
zero remains a measurement. Display code labels old readings as stale and never turns
a missing reading into zero. SQLite stores Unix seconds in UTC; local-day and
hour-of-day bucketing uses the configured timezone.

Energy reports keep two estimates separate:

- measured energy integrates the reported ACS712 circuits and caps sampling gaps;
- virtual energy integrates relay runtime using the configured four-device wattages.

Neither estimate is silently substituted for the other.

## Relay identity

Configuration and reports use this fixed channel order:

| Channel | Pin | Device | Voice phrase |
|---:|---|---|---|
| 0 | D2 | room light | `make the room brighter` |
| 1 | D3 | back light | `turn on the backlight` |
| 2 | D4 | pc back light | `turn on the pc light` |
| 3 | D5 | lamp | `turn on the lamp` |

Confirm the deployed sketch and voice app use this same map before enabling relay
logging.

## Install

Run these commands from the Python application directory on the UNO Q, expected to be
`~/ArduinoApps/QNova/python` in App Lab:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
cp qnova.toml.example qnova.toml
```

For development tools instead of a runtime-only install:

```bash
python -m pip install -e ".[dev]"
```

The CLI can then be invoked as either `qnova` or `python -m qnova.cli`. Examples below
use the module form so they also work before console-script path changes take effect.

## Configure

Precedence is: environment variable, then the selected TOML file, then the dataclass
default. The CLI accepts `--config PATH`; otherwise `QNOVA_CONFIG` or `./qnova.toml`
is used. The default database is
`~/ArduinoApps/QNova/data/qnova.db` and the default timezone is `Asia/Kolkata`.

Copy and edit `qnova.toml.example`. Device wattages and tariff slabs must match the
actual installation and current EB tariff; the shipped values are configuration
defaults, not a utility quotation. A live energy projection also needs an explicit
open billing-cycle row. If none exists, the report says that billing is not configured
instead of inventing a cycle.

OpenWeather has no default household location. Set both coordinates before requesting
weather, either in TOML or through:

```bash
export QNOVA_LATITUDE="YOUR_LATITUDE"
export QNOVA_LONGITUDE="YOUR_LONGITUDE"
```

The following are secrets and are read from the environment only. Never add them to
TOML, logs, the database, or source control:

```bash
export OPENAI_API_KEY="..."
export OPENWEATHER_API_KEY="..."
```

`OPENAI_API_KEY` is optional: gas, energy, summary, and ask commands still produce
template output without it. `OPENWEATHER_API_KEY` is optional only when usable cached
weather already exists; otherwise weather-dependent advice is marked unavailable.
The weather client currently calls OpenWeather One Call 3.0, so the supplied key/account
must be entitled to that endpoint.

Useful deployment overrides include:

| Variable | Purpose |
|---|---|
| `QNOVA_DB_PATH` | Select the live or isolated demo SQLite file |
| `QNOVA_TIMEZONE` | Local bucketing/display IANA timezone |
| `QNOVA_DEVICE_WATTS` | JSON array of four wattages in channel order |
| `QNOVA_TARIFF_SLABS` | JSON slab pairs; use `null` for the unbounded final limit |
| `QNOVA_LLM_MODEL` | OpenAI model used for narration |
| `QNOVA_POLL_INTERVAL_S`, `QNOVA_STALE_S` | Poll cadence and display staleness |
| `QNOVA_LATITUDE`, `QNOVA_LONGITUDE` | Required household weather coordinates |

For example, an environment tariff override has JSON syntax:

```bash
export QNOVA_TARIFF_SLABS='[[100,0],[200,2.35],[null,4.7]]'
```

For tariff slabs in TOML, use the string `"unbounded"` as the final limit. The JSON
environment override uses `null` for that same final unbounded slab.

### Create a live billing cycle

There is currently no billing-cycle CLI subcommand. Provision one explicitly through
the typed database API, replacing the date and opening meter units:

```bash
python - <<'PY'
from qnova.config import load_config
from qnova.db import Database
from qnova.models import BillingCycle

config = load_config()
database = Database(config.database)
try:
    database.create_billing_cycle(BillingCycle("2026-08-01", None, 0.0))
finally:
    database.close()
PY
```

Do this once per actual cycle. The simulation command creates its own simulated cycle
in the isolated demo database.

## Diagnostics and live polling

Start with:

```bash
python -m qnova.cli doctor
```

`doctor` reports database reachability and row counts, schema version, Bridge/read
path, key presence without printing either key, weather-cache age, and last-seen
sensor timestamps.

For a standalone live view that also polls the board in-process:

```bash
python -m qnova.cli --with-poller status
```

Global options such as `--config` and `--with-poller` must appear before the command.
Without Arduino's `arduino.app_utils.Bridge`, QNova uses a laptop fake whose sensor
defaults mean not reporting; it does not invent environmental values. `--with-poller`
does not start against that fake, and it also refuses a database containing simulated
history, so neither condition can masquerade as a live board connection.

## Isolated demo sequence

Never seed the live database. Use a distinct path:

```bash
export QNOVA_DB_PATH="$PWD/data/qnova-demo.db"
unset OPENAI_API_KEY
unset OPENWEATHER_API_KEY

python -m qnova.cli simulate --days 30 --reset
python -m qnova.cli gas --days 30
python -m qnova.cli energy
python -m qnova.cli summary
python -m qnova.cli ask "why was my bill high last week?"
```

The deterministic seed marks every historical row `source='sim'`, creates the demo
billing cycle, and includes two gas excursions for reporting. Reports and status show
a visible simulated-data banner. Simulation refuses to run if the selected database
contains board history or poller runtime state, even with `--reset`. `--reset` replaces
only existing simulated rows.

Offline reports show `source: template` and remain complete. To demonstrate guarded
online narration, set the keys and refresh cached feature reports:

```bash
export OPENAI_API_KEY="..."
export OPENWEATHER_API_KEY="..."
export QNOVA_LATITUDE="YOUR_LATITUDE"
export QNOVA_LONGITUDE="YOUR_LONGITUDE"

python -m qnova.cli gas --days 30 --refresh
python -m qnova.cli energy --refresh
python -m qnova.cli summary --refresh
python -m qnova.cli ask "why was my bill high last week?"
```

The facts panels remain Python-computed in both modes. `ask` streams each read-only
tool invocation. Its loop is capped by `max_tool_iterations`; if the cap or service
fails, it returns gathered data with a fallback reason.

## Optional voice hooks — integration warning

This checkout does **not** contain the deployed voice pipeline described in the
implementation brief. Its `main.py` is an older single-`set_backlight` program;
`main(1).py` and `new.py` are separate variants with relay maps that also differ from
the required map above. None contains the stated acknowledgement thread/two-pass
pipeline. They were therefore left untouched.

Apply the following only to the verified deployed `main.py`, after confirming its
channel map. Import the hooks once:

```python
from qnova.hooks import log_relay_change, log_voice_command
```

Then add these two optional call-site lines at the indicated seams:

```python
# Seam 1: immediately after a local Bridge relay request succeeds.
log_relay_change(int(channel), bool(state), "voice")

# Seam 2: once per transcript, after matching has determined all four values.
log_voice_command(transcript, matched, matched_channel, matched_state)
```

For an unmatched transcript, pass `False, None, None` for the last three arguments.
Both hooks catch their own failures and enqueue onto a bounded daemon writer; they do
not claim that hardware changed. The poller records the relay transition only after
observing the board bitmask.

## Test and quality checks

From this directory with the development dependencies installed:

```bash
python -m pytest
python -m ruff check .
python -m mypy --strict qnova
```

For a sandboxed Windows checkout where the normal temporary directory is inaccessible,
point pytest at a writable workspace directory with `--basetemp`.

## Operational notes

- Report results are cached by kind and period with a hash of their exact facts.
  Gas and energy automatically invalidate stale facts; use `--refresh` to deliberately
  replace narration (and for a completed daily summary after late-arriving data).
- The default gas/energy/summary output is useful without a key; LLM prose is an
  enhancement, not a dependency.
- Do not infer current state from simulation. Live gas status queries board-sourced
  readings, and the alert layout follows the hardware latch only.
- Use `doctor` first when the board, sensor path, cache, configuration, or key setup is
  unclear.
