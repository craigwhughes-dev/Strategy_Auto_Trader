"""Live daemon — persistent automated paper trading process.

Runs continuously, screening tickers overnight, then cycling through in-scope
tickers during trading hours. Prioritizes open positions (checked every hour),
round-robins through the rest, respecting a per-cycle time budget to avoid
overloading the system.

Usage:
    uv run python -m Strategy_Auto_Trader.markov_cli.live_daemon
"""

from __future__ import annotations

import json
import logging
import math
import os
import subprocess
import sys
import time
from collections.abc import Callable
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

try:
    import psutil
except ImportError:
    psutil = None

from ..core.market_holidays import early_close, is_market_holiday
from ..core.profiles import (
    active_profile_name,
    list_profile_state_dirs,
    resolve_profile,
)

# Profile is resolved from the environment at import and never reassigned, so
# these stay real constants — a daemon cannot change which ledger it owns
# halfway through its life. See core/profiles.py; --profile only asserts the
# caller's intent matches what $SAT_PROFILE already selected.
PROFILE = resolve_profile()
ROOT = PROFILE.root
CONFIG_DIR = PROFILE.config_dir
STATE_DIR = PROFILE.state_dir
DATA_DIR = PROFILE.data_dir
LOGS_DIR = PROFILE.logs_dir

# How long to wait between failed ibkr_data_reconcile attempts before retrying.
# Without this, every 60s poll re-enters the function when TWS is down during
# the run window (last_ibkr_data_reconcile_date is only written on success).
_RECONCILE_RETRY_INTERVAL_SECS = 600


class _DailyFileHandler(logging.Handler):
    """FileHandler that swaps to a fresh daemon_<date>_<pid>.log at local midnight.

    Daemon runs for weeks between restarts (Task Scheduler auto-restart), so a
    date computed once at setup_logging() call time goes stale — every line
    after midnight would land in yesterday's file. Date is rechecked per emit
    instead of relying on rollover-on-interval like TimedRotatingFileHandler,
    so the naming stays daemon_<date>_<pid>.log rather than a numbered/suffixed
    file. PID is fixed for the process lifetime, so a restart always starts a
    clean file and it's obvious from the filename which process wrote it.
    """

    def __init__(self):
        super().__init__()
        self._pid = os.getpid()
        self._current_date = None
        self._stream = None

    def _ensure_current_file(self):
        today = datetime.now().date().isoformat()
        if today != self._current_date:
            if self._stream is not None:
                self._stream.close()
            log_path = LOGS_DIR / f"daemon_{today}_{self._pid}.log"
            self._stream = open(log_path, "a", encoding="utf-8")
            self._current_date = today

    def emit(self, record):
        try:
            self._ensure_current_file()
            msg = self.format(record)
            self._stream.write(msg + "\n")
            self._stream.flush()
        except Exception:
            self.handleError(record)

    def close(self):
        if self._stream is not None:
            self._stream.close()
        super().close()


def setup_logging() -> logging.Logger:
    """Set up daily log that rolls over to a new file at local midnight."""
    from ..core.cli_logging import install_ibkr_transient_filter, install_overnight_gateway_filter
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("live_daemon")
    logger.setLevel(logging.DEBUG)
    # This logger's own records go straight to its handlers below; stop them
    # also propagating to root (which gets the *same* handlers attached, for
    # every other module's logging.getLogger(__name__) logger) or every
    # live_daemon line would be written twice.
    logger.propagate = False

    # Suppress ib_async/ib_insync internal Trade/Fill repr spam.
    logging.getLogger("ib_async").setLevel(logging.WARNING)
    logging.getLogger("ib_insync").setLevel(logging.WARNING)
    # Root is WARNING, so without this the adapter's INFO lines (order accepted / filled) are dropped
    logging.getLogger("Strategy_Auto_Trader.broker.t212_adapter").setLevel(logging.INFO)

    handler = _DailyFileHandler()
    handler.setFormatter(logging.Formatter(
        "%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    ))
    logger.addHandler(handler)

    console = logging.StreamHandler()
    console.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
    logger.addHandler(console)

    # broker/quant_hmm/strategy modules each use logging.getLogger(__name__),
    # not "live_daemon" — attach the same handlers to root so their
    # warnings/errors (e.g. ibkr_adapter's "Stop order not accepted") land in
    # the daemon log file too, instead of vanishing to root's default
    # stderr-only lastResort handler.
    root = logging.getLogger()
    root.addHandler(handler)
    root.addHandler(console)

    install_ibkr_transient_filter(handler, console)
    install_overnight_gateway_filter(handler, console)
    return logger


# Handle to the held lock file. Must stay open for the daemon's lifetime:
# the OS releases the lock the instant this process dies, so a held lock
# always means a live daemon — no PID-liveness guessing.
_lock_handle = None
_last_reconnect_failure: float = 0.0  # epoch secs; suppresses repeated reconnect attempts
_stop_failures: dict[str, int] = {}       # consecutive stop re-place failures per ticker
_stop_retry_after: dict[str, float] = {}  # epoch secs; suppress re-place until this time
_market_closed_logged: dict[str, float] = {}  # market_name -> last_log_time (epoch secs); rate-limit "market closed" logs

_DAEMON_CMDLINE_MARKERS = ("markov_cli.live_daemon",
                           "markov_cli\\live_daemon.py",
                           "markov_cli/live_daemon.py")


def _is_daemon_cmdline(cmdline: list[str] | None) -> bool:
    joined = " ".join(cmdline or [])
    return any(m in joined for m in _DAEMON_CMDLINE_MARKERS)


def _under_root(path_str: str | None, root: Path) -> bool:
    """Whether `path_str` names `root` itself or something inside it.

    Compared with normcase (Windows paths are case-insensitive) and a trailing
    separator, so a sibling checkout like `.../Trader2` is not read as being
    inside `.../Trader`.
    """
    if not path_str:
        return False
    base = os.path.normcase(str(root)).rstrip(os.sep)
    target = os.path.normcase(str(path_str)).rstrip(os.sep)
    return target == base or target.startswith(base + os.sep)


def _is_same_checkout(proc, root: Path | None = None) -> bool | None:
    """Whether `proc` belongs to this checkout. None if not determinable.

    Only positive matches prove ownership: a working directory, interpreter or
    cmdline argument inside `root`. Absence proves nothing except from `cwd`,
    the one signal the launcher controls (`run_daemon.bat` does `cd /d %~dp0`).
    In particular `exe` is useless as negative evidence here — `.venv` on
    Windows resolves to the shared uv-managed interpreter outside the
    checkout, so a same-checkout daemon reports a foreign exe.

    None means "unattributable", and callers must not kill what they cannot
    attribute: an unrelated checkout may be another account's daemon.
    """
    root = root if root is not None else ROOT

    def _read(getter):
        try:
            return getter()
        except Exception:
            return None

    for value in (_read(getattr(proc, "cwd", lambda: None)),
                  _read(getattr(proc, "exe", lambda: None))):
        if value and _under_root(value, root):
            return True
    cmdline = _read(getattr(proc, "cmdline", lambda: None)) or []
    try:
        if any(_under_root(arg, root) for arg in cmdline):
            return True
    except TypeError:
        cmdline = []

    # Negative verdict only from a readable cwd; everything else is unknown.
    cwd = _read(getattr(proc, "cwd", lambda: None))
    return False if cwd else None


def _try_lock(handle) -> bool:
    """Take a non-blocking exclusive OS lock on *handle*. True on success."""
    try:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


def _read_holder_pid() -> int | None:
    """PID recorded by the current/most recent lock holder, if readable."""
    record = _read_pid_record(STATE_DIR / "daemon.pid")
    return record["pid"] if record else None


def _read_pid_record(pid_path: Path) -> dict | None:
    """Parse a `daemon.pid` file: "pid|started_at|client_id|account".

    Older files carry only the first two fields; the extra ones are optional
    so a daemon written by a previous version still reads cleanly.
    """
    try:
        parts = pid_path.read_text(encoding="utf-8").strip().split("|")
    except FileNotFoundError:
        return None
    except Exception as e:
        logging.getLogger("live_daemon").warning("daemon.pid unreadable: %s", e)
        return None
    try:
        pid = int(parts[0])
    except (IndexError, ValueError):
        return None
    client_id = None
    if len(parts) > 2 and parts[2].strip():
        try:
            client_id = int(parts[2])
        except ValueError:
            client_id = None
    account = parts[3].strip() if len(parts) > 3 and parts[3].strip() else None
    return {"pid": pid, "started_at": parts[1] if len(parts) > 1 else "",
            "client_id": client_id, "account": account}


def _pid_is_live_daemon(pid: int) -> bool:
    """Whether `pid` is currently a running live_daemon from this checkout."""
    if psutil is None:
        return False
    try:
        proc = psutil.Process(pid)
        return (_is_daemon_cmdline(proc.cmdline())
                and _is_same_checkout(proc) is not False)
    except Exception:
        return False


def check_profile_collisions(
    client_id: int,
    account: str | None,
    logger: logging.Logger,
    state_dirs: dict[str, Path] | None = None,
) -> list[str]:
    """Conflicts with live daemons running under OTHER profiles of this checkout.

    Two daemons sharing a broker client id silently disconnect each other from
    IBKR; two driving the same account double-trade it. Both are the natural
    result of copying a profile config and editing only some of it, so they are
    checked before any order can be placed rather than diagnosed afterwards.

    Returns a list of human-readable conflicts (empty when clear).
    """
    if state_dirs is None:
        state_dirs = list_profile_state_dirs(ROOT)
    conflicts: list[str] = []
    for name, state_dir in state_dirs.items():
        if name == PROFILE.name:
            continue
        record = _read_pid_record(state_dir / "daemon.pid")
        if not record or not _pid_is_live_daemon(record["pid"]):
            continue
        if record["client_id"] is not None and record["client_id"] == client_id:
            conflicts.append(
                f"profile {name!r} (PID {record['pid']}) is already using broker "
                f"client_id {client_id} — change broker.client_id in one of them")
        if account and record["account"] and record["account"] == account:
            conflicts.append(
                f"profile {name!r} (PID {record['pid']}) is already trading account "
                f"{account} — two daemons on one account will double-trade it")
    if conflicts:
        for c in conflicts:
            logger.critical(f"Profile collision: {c}")
    return conflicts


def _kill_daemon_process(pid: int, logger: logging.Logger) -> bool:
    """Kill *pid* and its subtree, but only if its cmdline is a live_daemon.

    The cmdline check guards against PID reuse — never kill an unrelated
    process that happens to have inherited a recorded PID.
    """
    if psutil is None:
        logger.error("psutil unavailable — cannot kill other daemon instances")
        return False
    try:
        proc = psutil.Process(pid)
        if not _is_daemon_cmdline(proc.cmdline()):
            logger.warning(f"PID {pid} is not a live_daemon process "
                           f"({proc.name()}); refusing to kill")
            return False
        if _is_same_checkout(proc) is not True:
            logger.warning(f"PID {pid} is a live_daemon from a different or "
                           f"unattributable checkout (this one is {ROOT}); "
                           f"refusing to kill")
            return False
        victims = [proc] + proc.children(recursive=True)
        for p in victims:
            try:
                p.terminate()
            except psutil.NoSuchProcess:
                pass
        gone, alive = psutil.wait_procs(victims, timeout=5)
        for p in alive:
            try:
                p.kill()
            except psutil.NoSuchProcess:
                pass
        psutil.wait_procs(alive, timeout=5)
        logger.warning(f"Killed daemon instance PID {pid} "
                       f"(+{len(victims) - 1} child processes)")
        return True
    except psutil.NoSuchProcess:
        return True
    except psutil.AccessDenied:
        logger.error(f"Access denied killing PID {pid} — it may be running "
                     f"elevated; kill it from an elevated shell")
        return False
    except Exception as e:
        logger.error(f"Failed to kill PID {pid}: {e}")
        return False


def kill_stray_daemons(logger: logging.Logger) -> int:
    """Kill orphan live_daemon processes that aren't part of this instance.

    An orphan is any python process with a live_daemon cmdline that belongs to
    THIS checkout and is not this process, an ancestor (the uv/venv shim
    chain), or a descendant. Daemons from another checkout are left alone:
    they may be a different account's instance, and the process lock — not
    this sweep — is what prevents two daemons sharing one state directory.
    Call only while holding the process lock — the lock holder is the single
    authority allowed to kill others.
    """
    if psutil is None:
        logger.warning("psutil unavailable — skipping orphan daemon sweep")
        return 0

    me = psutil.Process()
    keep = {me.pid}
    keep.update(p.pid for p in me.parents())
    keep.update(p.pid for p in me.children(recursive=True))

    killed = 0
    for proc in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            if proc.pid in keep:
                continue
            if not (proc.info["name"] or "").lower().startswith("python"):
                continue
            if not _is_daemon_cmdline(proc.info["cmdline"]):
                continue
            same = _is_same_checkout(proc)
            if same is not True:
                logger.warning(
                    f"Ignoring live_daemon PID {proc.pid}: "
                    + ("belongs to another checkout" if same is False
                       else "checkout could not be determined")
                    + " — not ours to kill")
                continue
            logger.warning(f"Found stray daemon process PID {proc.pid}")
            if _kill_daemon_process(proc.pid, logger):
                killed += 1
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    if killed:
        logger.warning(f"Orphan sweep killed {killed} stray daemon instance(s)")
    return killed


def acquire_process_lock(logger: logging.Logger, takeover: bool = False) -> bool:
    """Acquire the exclusive daemon lock to prevent multiple instances.

    Holds an OS-level file lock for the process lifetime; it cannot go stale
    (the OS drops it on process death) and cannot be stolen by a second
    instance while the holder is alive.

    With takeover=True (used by the Task Scheduler start command), a live
    holder is killed and the lock taken over — the supervisor-started
    instance always wins. Without it, this instance backs off.

    Returns True if lock acquired. On False, another daemon is running.
    """
    global _lock_handle
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    lock_path = STATE_DIR / "daemon.lock"

    tried_takeover = False
    deadline = time.time() + 15
    while True:
        handle = open(lock_path, "a+", encoding="utf-8")
        if _try_lock(handle):
            break
        handle.close()

        holder = _read_holder_pid()
        if not takeover:
            logger.error(f"Daemon already running (PID {holder or 'unknown'}). "
                         f"Exiting; rerun with --takeover to replace it.")
            return False
        if not tried_takeover:
            tried_takeover = True
            logger.warning(f"Lock held by PID {holder or 'unknown'} — taking over")
            if holder is not None and not _kill_daemon_process(holder, logger):
                logger.critical("Takeover failed: could not kill lock holder")
                return False
            # _kill_daemon_process can itself take ~10s (wait_procs timeouts);
            # give the retry loop its own fresh window to observe the lock
            # release instead of inheriting whatever remains of the pre-kill
            # deadline, which could already be exhausted by a slow kill.
            deadline = time.time() + 15
            continue
        if time.time() > deadline:
            logger.critical("Takeover failed: lock still held after kill")
            return False
        # OS may take a moment to release the dead holder's lock
        time.sleep(0.5)

    try:
        pid_path = STATE_DIR / "daemon.pid"
        pid_path.write_text(f"{os.getpid()}|{datetime.now().isoformat()}\n",
                            encoding="utf-8")
    except Exception as e:
        logger.warning(f"Could not write daemon.pid: {e}")

    _lock_handle = handle
    logger.info(f"Process lock acquired (PID {os.getpid()})")
    return True


def record_daemon_identity(
    client_id: int, account: str | None, logger: logging.Logger
) -> None:
    """Add broker identity to this profile's pid file.

    Written after config load rather than at lock time, because the lock is
    taken before the config is read. Sibling profiles read these fields to
    detect a shared client id or account.
    """
    record = _read_pid_record(STATE_DIR / "daemon.pid")
    started_at = record["started_at"] if record else datetime.now().isoformat()
    try:
        (STATE_DIR / "daemon.pid").write_text(
            f"{os.getpid()}|{started_at}|{client_id}|{account or ''}\n",
            encoding="utf-8")
    except Exception as e:
        logger.warning(f"Could not record daemon identity in daemon.pid: {e}")


def release_process_lock(logger: logging.Logger) -> None:
    """Release the process lock on shutdown."""
    global _lock_handle
    try:
        if _lock_handle is not None:
            if os.name == "nt":
                import msvcrt
                _lock_handle.seek(0)
                msvcrt.locking(_lock_handle.fileno(), msvcrt.LK_UNLCK, 1)
            _lock_handle.close()
            _lock_handle = None
        (STATE_DIR / "daemon.pid").unlink(missing_ok=True)
        logger.info("Process lock released")
    except Exception as e:
        logger.error(f"Failed to release lock: {e}")


def real_money_marker_present(config_dir: Path) -> bool:
    """Whether this checkout has explicitly confirmed it may trade real money.

    config/overnight_strategy.json is tracked by git and shared across checkouts (e.g. this one
    and StrategyAutoTrader_Prod) — a real-money config change meant for one checkout can silently
    reach another via a routine `git pull`, as happened 2026-12-11 (see CLAUDE.md/memory). This
    marker file is deliberately untracked (gitignored) and per-checkout, so `execution.real_money`
    alone is never enough to go live: each checkout must independently opt in on its own disk.
    """
    return (config_dir / "REAL_MONEY_CONFIRMED").exists()


def validate_startup_environment(logger: logging.Logger) -> bool:
    """Validate that startup is possible. Fail loudly if not.

    Checks:
    - Necessary directories exist and are writable
    - SMTP credentials are set (needed for email alerts)

    Returns True if environment is valid, False if startup should abort.
    """
    errors: list[str] = []

    # Test directory access
    for dirname, dirpath in [("state", STATE_DIR), ("logs", LOGS_DIR), ("config", CONFIG_DIR)]:
        try:
            dirpath.mkdir(parents=True, exist_ok=True)
            test_file = dirpath / ".write_test"
            test_file.write_text("test")
            test_file.unlink()
        except Exception as e:
            errors.append(f"{dirname} directory not writable: {e}")

    # Check SMTP credentials
    smtp_user = os.environ.get("SMTP_USER", "").strip()
    smtp_password = os.environ.get("SMTP_PASSWORD", "").strip()
    if not smtp_user:
        errors.append("SMTP_USER environment variable not set — email alerts will fail")
    if not smtp_password:
        errors.append("SMTP_PASSWORD environment variable not set — email alerts will fail")

    if errors:
        for err in errors:
            logger.critical(f"Startup validation failed: {err}")
        return False

    logger.info("Startup environment validation OK")
    return True


def cleanup_incomplete_runs(data_dir: Path, logger: logging.Logger,
                             min_age_seconds: float = 600) -> int:
    """Remove run directories that only have inputData.csv (incomplete backtests).

    Skips directories younger than min_age_seconds — an orphaned run_single
    child from a crashed prior daemon can still be actively writing to its
    run_dir (inputData.csv written, compositeBacktest.csv not yet); it isn't
    caught by kill_stray_daemons (that only matches live_daemon cmdlines, not
    worker children), so without an age gate a fresh-looking in-progress run
    gets rmtree'd out from under it, and the worker's later to_csv() call
    fails with "non-existent directory".

    Returns count of directories cleaned up.
    """
    if not data_dir.exists():
        return 0

    cleaned = 0
    cleaned_names = []
    now = time.time()
    for run_dir in data_dir.glob("*_*"):
        if not run_dir.is_dir():
            continue

        files = set(f.name for f in run_dir.glob("*"))
        has_output = "compositeBacktest.csv" in files or "qualityGate.json" in files

        if "inputData.csv" in files and not has_output:
            age = now - (run_dir / "inputData.csv").stat().st_mtime
            if age < min_age_seconds:
                continue
            try:
                import shutil
                shutil.rmtree(run_dir)
                cleaned += 1
                cleaned_names.append(run_dir.name)
            except Exception as e:
                logger.warning(f"Failed to remove incomplete run {run_dir.name}: {e}")

    if cleaned > 0:
        # Names logged (not just count) — these are orphaned runs, often left
        # by a mid-cycle daemon kill, and are otherwise the only trace that a
        # specific ticker's evaluation was interrupted rather than just slow.
        logger.info(
            f"Cleaned up {cleaned} incomplete run director(y/ies): "
            f"{', '.join(cleaned_names)}"
        )
    return cleaned


def load_config() -> dict:
    """Load overnight_strategy.json."""
    config_path = PROFILE.config_path
    with open(config_path, encoding="utf-8") as f:
        return json.load(f)


def load_daemon_state() -> dict:
    """Load daemon_state.json, or return empty dict if not yet created."""
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    state_path = STATE_DIR / "daemon_state.json"
    if state_path.exists():
        try:
            with open(state_path, encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logging.getLogger("live_daemon").warning(
                "daemon_state.json unreadable (%s) — starting with empty state. "
                "Halt flags and cursors reset.", e
            )
    return {
        "last_overnight_date": None,
        "cursors": {},
    }


def save_daemon_state(state: dict) -> None:
    """Save daemon_state.json (atomically)."""
    from ..core.atomic_io import atomic_write_json
    state_path = STATE_DIR / "daemon_state.json"
    atomic_write_json(state_path, state)


def get_market_currency(market_name: str, config: dict) -> str:
    """Get currency code for a market (FTSE=GBP, SP500=USD, etc.)."""
    # Map market names to currencies. Can be extended per config later.
    market_currencies = {
        "ftse": "GBP",
        "ftse100": "GBP",
        "sp500": "USD",
        "usa": "USD",
    }
    return market_currencies.get(market_name.lower(), "")


def _exchange_market_name_for_ticker(ticker: str) -> str:
    """Map a ticker to the market whose trading hours actually gate it.

    LSE-listed tickers (.L suffix, e.g. ISF.L/CSH2.L/EQGB.L) trade on the
    ftse market's hours regardless of which market's daemon cycle is
    currently running them (e.g. the multi-tier allocator can be evaluated
    from the sp500 cycle but still target an LSE ticker).
    """
    return "ftse" if ticker.endswith(".L") else "sp500"


def _crash_recovery_override_status(daemon_state: dict, config: dict) -> dict | None:
    """app_status.json's crash_recovery_override block, or None when the feature has no
    config section at all (vs. {"enabled": false} once a config exists but the owner
    hasn't opted in — still shown so the UI can display the thresholds)."""
    section = config.get("crash_recovery_override")
    if section is None:
        return None
    from ..allocation import crash_recovery_override
    cfg = crash_recovery_override.load_config(section)
    return crash_recovery_override.app_status_dict(daemon_state, cfg)


def write_app_status_snapshot(
    portfolio: object,
    daemon_state: dict,
    config: dict,
    last_cycle_hour: dict,
    logger: logging.Logger,
    allocation_mgr: object | None = None,
    tier_mode: bool = False,
) -> None:
    """Write app_status.json snapshot atomically every poll loop (~60s).

    This is the app's only window into daemon state. Includes heartbeat,
    positions with market/currency/cost_value, daemon health flags, and
    trading hours status per market.
    """
    from ..core.atomic_io import atomic_write_json

    now_utc = datetime.now(timezone.utc).isoformat()
    pid = os.getpid()

    trades_today = portfolio._state.get("trades_today", {
        "date": datetime.now(timezone.utc).date().isoformat(),
        "buys": 0,
        "sells": 0,
    })

    # Snapshot positions with all needed fields
    positions_snapshot = {}
    for ticker, pos in portfolio.positions.items():
        positions_snapshot[ticker] = {
            "entry_date": pos.get("entry_date", ""),
            "fill_price": pos.get("fill_price", 0.0),
            "quantity": pos.get("quantity", 0),
            "cost_value": pos.get("cost_value", 0.0),
            "market": pos.get("market", ""),
            "currency": pos.get("currency", ""),
            "stop_level": pos.get("stop_level", 0.0),
            "target_level": pos.get("target_level", 0.0),
            "kelly_fraction": pos.get("kelly_fraction", 0.0),
        }

    # Market trading hours status
    markets_status = {}
    now = datetime.now(timezone.utc)
    for market_name, market_cfg in config.get("markets", {}).items():
        in_trading = is_trading_hours(market_cfg, logger, market_name=market_name, quiet=True)
        last_hour = last_cycle_hour.get(market_name, -1)
        markets_status[market_name] = {
            "in_trading_hours": in_trading,
            "last_cycle_hour": last_hour,
        }

    snapshot = {
        "schema_version": 1,
        "heartbeat_utc": now_utc,
        "daemon_pid": pid,
        "dry_run": config.get("execution", {}).get("dry_run", True),
        "halt_new_entries": daemon_state.get("halt_new_entries", False),
        "halt_top_k_stale": daemon_state.get("halt_top_k_stale", False),
        "paused_by_user": daemon_state.get("paused_by_user", False),
        "tier_mode": tier_mode,
        "reconciliation_discrepancies": daemon_state.get("reconciliation_discrepancies", []),
        "last_reconcile_date": daemon_state.get("last_reconcile_date", ""),
        "trades_today": trades_today,
        "interest_accrued": portfolio.interest_accrued,
        "markets": markets_status,
        "positions": positions_snapshot,
        "allocation": allocation_mgr.app_status_dict(daemon_state) if allocation_mgr is not None else None,
        "shadow_benchmark": daemon_state.get("shadow_benchmark"),
        "crash_recovery_override": _crash_recovery_override_status(daemon_state, config),
    }

    STATE_DIR.mkdir(parents=True, exist_ok=True)
    status_path = STATE_DIR / "app_status.json"
    try:
        atomic_write_json(status_path, snapshot)
    except PermissionError:
        # AV/Defender holds the file past the atomic-rename retry budget.
        # Direct write is safe for this heartbeat file — a torn read gives stale data,
        # not corrupt trade state.
        try:
            with open(status_path, "w", encoding="utf-8") as f:
                json.dump(snapshot, f, indent=2)
            logger.debug("app_status.json: direct fallback write (atomic rename blocked by file lock)")
        except PermissionError:
            logger.debug("app_status.json: write skipped this cycle (file locked by external process)")


def _write_app_status_snapshot_safe(
    portfolio: object,
    daemon_state: dict,
    config: dict,
    last_cycle_hour: dict,
    logger: logging.Logger,
    allocation_mgr: object | None = None,
    tier_mode: bool = False,
) -> None:
    """write_app_status_snapshot(), swallowing errors so a snapshot failure
    can't interrupt the ticker-processing loop it's interleaved into."""
    try:
        write_app_status_snapshot(
            portfolio, daemon_state, config, last_cycle_hour, logger,
            allocation_mgr=allocation_mgr, tier_mode=tier_mode,
        )
    except Exception as e:
        logger.error(f"Failed to write app_status.json: {e}", exc_info=True)


def is_trading_hours(
    market_cfg: dict,
    logger: logging.Logger,
    *,
    now: datetime | None = None,
    market_name: str | None = None,
    quiet: bool = False,
) -> bool:
    """Check if market is currently in trading hours.

    When quiet=False and market is closed, logs only once per hour per market
    to avoid log noise during off-hours polls.
    """
    label = market_name or market_cfg["timezone"]
    tz = ZoneInfo(market_cfg["timezone"])
    if now is None:
        now = datetime.now(tz)

    weekday = now.weekday()
    if weekday >= 5:
        if not quiet:
            logger.debug(f"  Market {label}: weekend, skipping")
        return False

    start_str = market_cfg["trading_start"]
    end_str = market_cfg["trading_end"]
    start_time = datetime.strptime(start_str, "%H:%M").time()
    end_time = datetime.strptime(end_str, "%H:%M").time()

    holiday = is_market_holiday(market_cfg["timezone"], now.date())
    half_day_close = early_close(market_cfg["timezone"], now.date())
    if half_day_close is not None and half_day_close < end_time:
        end_time = half_day_close
        end_str = f"{half_day_close:%H:%M} early close"

    is_open = not holiday and start_time <= now.time() <= end_time
    if not is_open and not quiet:
        # Rate-limit "market closed" logs to once per hour per market
        _MARKET_CLOSED_LOG_INTERVAL = 3600  # seconds
        now_epoch = time.time()
        last_logged = _market_closed_logged.get(label, 0.0)
        if now_epoch - last_logged >= _MARKET_CLOSED_LOG_INTERVAL:
            reason = "exchange holiday" if holiday else f"outside hours ({start_str}-{end_str})"
            logger.debug(f"  Market {label}: {reason}, skipping")
            _market_closed_logged[label] = now_epoch
    return is_open


def load_in_scope_tickers(market_name: str, logger: logging.Logger) -> list[str]:
    """Load in_scope_<market>.json."""
    scope_path = STATE_DIR / f"in_scope_{market_name}.json"
    if not scope_path.exists():
        logger.warning(f"  No in_scope_{market_name}.json yet, run overnight_scope first")
        return []
    try:
        with open(scope_path, encoding="utf-8") as f:
            result = json.load(f)
        return result.get("kept", [])
    except Exception as e:
        logger.error(f"  Error loading in_scope_{market_name}.json: {e}")
        return []


def load_ticker_overrides(market_name: str, logger: logging.Logger) -> dict[str, dict]:
    """Load per-ticker strategy overrides from in_scope_<market>.json."""
    scope_path = STATE_DIR / f"in_scope_{market_name}.json"
    if not scope_path.exists():
        return {}
    try:
        with open(scope_path, encoding="utf-8") as f:
            result = json.load(f)
        return result.get("overrides", {})
    except Exception as e:
        logger.error(f"  Error loading overrides from in_scope_{market_name}.json: {e}")
        return {}


def get_open_positions(market_name: str, logger: logging.Logger) -> list[str]:
    """Get tickers with open positions in this market, scoped by each
    position's own recorded "market" field — not by watchlist membership,
    which breaks silently if a ticker is dropped from its watchlist while a
    position on it is still open (a position missing the field defaults to
    matching the current market, the permissive/safe default for legacy data)."""
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    state_path = STATE_DIR / "execution_state.json"
    if not state_path.exists():
        return []
    try:
        with open(state_path, encoding="utf-8") as f:
            exec_state = json.load(f)
        positions = exec_state.get("positions", {})
        open_in_market = [
            t for t, p in positions.items()
            if p.get("market", market_name) == market_name
        ]
        return sorted(open_in_market)
    except Exception as e:
        logger.error(f"  Error loading execution_state.json: {e}")
        return []


def next_round_robin_slice(
    market_name: str,
    in_scope: list[str],
    daemon_state: dict,
    logger: logging.Logger,
) -> tuple[list[str], int]:
    """Get remaining round-robin candidates starting from the persisted cursor.

    Does NOT advance the cursor — the caller may not get through the whole
    slice within its time budget, so the cursor is only advanced afterwards
    via advance_round_robin_cursor(), by however many tickers were actually
    attempted. Returns (candidates, cursor_start).
    """
    if not in_scope:
        return [], 0

    cursors = daemon_state.setdefault("cursors", {})
    today = datetime.now().date().isoformat()
    key = f"{market_name}:{today}"

    cursor = cursors.get(key, 0)
    if cursor >= len(in_scope):
        cursor = 0

    return in_scope[cursor:], cursor


def advance_round_robin_cursor(
    market_name: str,
    in_scope_len: int,
    cursor_start: int,
    n_attempted: int,
    daemon_state: dict,
    logger: logging.Logger,
) -> int:
    """Persist how far the round-robin actually got this cycle, so the next
    cycle resumes there instead of restarting from the top of the list.

    Returns the new cursor position (for cycle-summary logging).
    """
    cursors = daemon_state.setdefault("cursors", {})
    today = datetime.now().date().isoformat()
    key = f"{market_name}:{today}"

    new_cursor = cursor_start + n_attempted
    if new_cursor >= in_scope_len:
        new_cursor = 0
        logger.debug(f"  {market_name}: round-robin wrapped")
    cursors[key] = new_cursor
    return new_cursor


def execute_signals_with_retry(
    market_name: str,
    ticker_list: list[str],
    data_dir: Path,
    portfolio: object,
    limit_tracker: object,
    broker: object,
    allow_new_entries: bool,
    logger: logging.Logger,
    max_retries: int = 3,
    market_currency: str = "",
    daemon_state: dict | None = None,
    protective_stops: bool = False,
    stop_buffer_pct: float = 1.5,
    *,
    execute_signals: Callable | None = None,
    save_state: Callable | None = None,
    send_interrupt_alert: Callable | None = None,
) -> tuple[list[str], list[str], list[str]]:
    """Execute signals with automatic reconnect and retry on socket errors.

    Detects connection failures (socket disconnect, timeout, etc.) and attempts
    to reconnect the broker before retrying signal execution. Non-connection
    errors are raised immediately.

    Returns (buys, sells, skipped) tuple. On connection failure after max_retries,
    returns empty results and continues (doesn't halt daemon).
    """
    from .execute import ExecutionInterrupted
    if execute_signals is None:
        from .execute import execute_signals as _execute_signals
        execute_signals = _execute_signals
    if save_state is None:
        save_state = save_daemon_state

    for attempt in range(max_retries):
        try:
            return execute_signals(
                ticker_list, data_dir, portfolio, limit_tracker, broker,
                allow_new_entries=allow_new_entries,
                market_name=market_name,
                market_currency=market_currency,
                protective_stops=protective_stops,
                stop_buffer_pct=stop_buffer_pct,
            )
        except ExecutionInterrupted as exc:
            # exc.unresolved always contains at least the ticker that was being
            # processed when the exception hit — its broker-call outcome is
            # unknown (order may have reached IB before the ack was lost).
            # There is no "nothing happened yet, safe to retry" case here.
            logger.critical(
                f"[{market_name}] Execution interrupted — outcome of {exc.unresolved} "
                f"unknown (broker call may have gone through before the connection "
                f"dropped). {len(exc.buys)} buy(s)/{len(exc.sells)} sell(s) confirmed "
                f"placed before the interrupt. Halting new entries, not retrying. "
                f"Error: {exc.original}"
            )
            if daemon_state is not None:
                daemon_state["halt_new_entries"] = True
                # A mid-run interrupt leaves an in-flight marker exactly like a
                # startup crash does. Flag it so the main loop re-enters the
                # startup-reconciliation retry branch (which verifies against
                # the broker's open orders before clearing) on its own, instead
                # of requiring a manual daemon restart to recover.
                daemon_state["needs_reconciliation"] = True
                # Remember which tickers never got a resolved outcome so they
                # can be re-evaluated fresh (not replayed at a stale price) the
                # moment reconciliation clears, instead of waiting for next
                # hour's cycle. A second interrupt in the same market before
                # the first is retried just overwrites — the newest unresolved
                # set is the authoritative one.
                daemon_state.setdefault("pending_retry_tickers", {})[market_name] = exc.unresolved
                save_state(daemon_state)
            # No immediate email here — run_startup_reconciliation fires within
            # one poll cycle (~60s) and emails only if recovery fails (broker
            # unreachable or stale order still live). Recovered interrupts are
            # silent: log is the record, inbox stays clean.
            return exc.buys, exc.sells, exc.skipped + exc.unresolved
        except (ConnectionError, OSError, TimeoutError) as e:
            if attempt < max_retries - 1:
                wait_secs = 2 ** attempt
                logger.warning(
                    f"[{market_name}] Connection error (attempt {attempt + 1}/{max_retries}): {e}. "
                    f"Reconnecting in {wait_secs}s..."
                )
                time.sleep(wait_secs)
                try:
                    broker.disconnect()
                    time.sleep(0.5)
                    broker.connect()
                    logger.info(f"[{market_name}] Broker reconnected successfully")
                except Exception as reconnect_err:
                    logger.warning(
                        f"[{market_name}] Reconnect attempt failed: {reconnect_err} "
                        f"(will retry execute)"
                    )
            else:
                logger.error(
                    f"[{market_name}] Connection error persists after {max_retries} attempts. "
                    f"Skipping signals for this cycle. Error: {e}"
                )
                return [], [], ticker_list
        except Exception as e:
            error_msg = str(e).lower()
            is_socket_error = (
                "socket" in error_msg or
                "disconnect" in error_msg or
                "ib_async" in error_msg
            )

            if is_socket_error:
                if attempt < max_retries - 1:
                    wait_secs = 2 ** attempt
                    logger.warning(
                        f"[{market_name}] Socket error (attempt {attempt + 1}/{max_retries}): {e}. "
                        f"Reconnecting in {wait_secs}s..."
                    )
                    time.sleep(wait_secs)
                    try:
                        broker.disconnect()
                        time.sleep(0.5)
                        broker.connect()
                        logger.info(f"[{market_name}] Broker reconnected successfully")
                    except Exception as reconnect_err:
                        logger.warning(
                            f"[{market_name}] Reconnect attempt failed: {reconnect_err}"
                        )
                else:
                    logger.error(
                        f"[{market_name}] Socket error persists after {max_retries} attempts. "
                        f"Skipping signals for this cycle. Error: {e}"
                    )
                    return [], [], ticker_list
            else:
                raise

    return [], [], ticker_list


def _evaluate_ticker(
    ticker: str,
    overrides: dict[str, dict],
    defaults: dict,
    logger: logging.Logger,
    market_name: str,
    *,
    pin_open_strategy: bool,
    state_lock=None,
    tier_mode: bool = False,
) -> dict:
    """Build ticker_cfg and run process_ticker for a single ticker.

    pin_open_strategy=True carries an already-open position's strategy
    forward over a watchlist override (must-run / retry paths); the
    round-robin candidate scan leaves it False since nothing is open yet.
    """
    from .batch import process_ticker

    ticker_cfg = {"ticker": ticker, **overrides.get(ticker, {})}
    if tier_mode:
        ticker_cfg["tier_mode"] = True
    if pin_open_strategy:
        from ..output.trade_state import get_open_strategy
        pinned_strategy = get_open_strategy(ticker)
        if pinned_strategy:
            ticker_cfg["strategy"] = pinned_strategy
    # Phase-1 signal alerts fire off trade_state.json's own "did we alert a BUY"
    # memory, not the broker's real fill state — Phase 2 (execute_signals) can
    # decline an admitted BUY on cash/quota/hours, so an alerted SELL can arrive
    # for a position never actually opened. Emails off; state (record_buy/
    # record_sell, needed by pin_open_strategy above) still updates.
    pt_kwargs = {"state_lock": state_lock} if state_lock is not None else {}
    result = process_ticker(ticker_cfg, defaults, send_email=False, **pt_kwargs)
    if not str(result.get("status", "")).startswith("OK"):
        logger.warning(f"[{market_name}] {ticker} processing failed: {result.get('status')}")
    else:
        _log_ticker_snapshot(logger, ticker, result.get("result"))
    return result


def _log_ticker_snapshot(logger: logging.Logger, ticker: str, r: dict | None) -> None:
    """One DEBUG line per ticker with every component that fed the decision."""
    if not r:
        return
    sma_flags = (
        f"sma20={'Y' if r.get('above_sma20') else 'N'}"
        f" sma50={'Y' if r.get('above_sma50') else 'N'}"
        f" sma200={'?' if r.get('above_sma200') is None else ('Y' if r.get('above_sma200') else 'N')}"
    )
    logger.debug(
        f"    {ticker}: flag={r.get('quality_gate') or r.get('current_signal', '?')}"
        f" (raw={r.get('signal_flag', '?')}) score={r.get('score', 0.0):.1f}"
        f" p_bull={r.get('p_bull', 0.0):.2f} p_bull_smooth={r.get('p_bull_smooth', 0.0):.2f}"
        f" hmm_vote={r.get('hmm_vote')} rsi={r.get('rsi', 0.0):.1f} {sma_flags}"
        f" vol_ratio={r.get('volume_ratio', 0.0):.2f} kelly={r.get('kelly_fraction', 0.0):.3f}"
        f" gate_reason={r.get('quality_gate_reason') or '-'}"
    )


def _execute_processed_tickers(
    market_name: str,
    processed: list[dict],
    config: dict,
    daemon_state: dict,
    portfolio: object,
    broker: object,
    logger: logging.Logger,
    protective_stops: bool = False,
    stop_buffer_pct: float = 1.5,
) -> None:
    """Execute signals once for a batch of already-processed tickers."""
    if not processed:
        return
    # Include all tickers with OK status. signal_reader will validate files exist.
    # SELL signals are prioritized (safer to exit existing positions) over strict validation.
    ticker_list = [p["ticker"] for p in processed if p.get("status") == "OK"]
    if not ticker_list:
        return

    # Gate new entries to top-k tickers; existing open positions always pass.
    # top_k_universe.json is written nightly by compute_global_top_k() and is
    # the canonical execution filter — vol-screened tickers not in top-k are
    # evaluated during the cycle but blocked here at execution time.
    top_k_path = STATE_DIR / "top_k_universe.json"
    try:
        top_k_data = json.loads(top_k_path.read_text(encoding="utf-8"))
        top_k_set = set(top_k_data.get("tickers", []))
    except Exception:
        top_k_set = None

    if top_k_set is not None:
        open_pos = set(daemon_state.get("positions", {}).keys())
        allowed = top_k_set | open_pos
        filtered = [t for t in ticker_list if t in allowed]
        n_gated = len(ticker_list) - len(filtered)
        if n_gated:
            logger.info(
                f"[{market_name}] top_k gate: {n_gated}/{len(ticker_list)} evaluated tickers "
                f"not in top_k — skipping execution"
            )
        ticker_list = filtered
        if not ticker_list:
            return

    # Dry-run broker fills at supplied prices — feed it this cycle's closes
    # so the trade log records real prices instead of 0.0.
    if hasattr(broker, "set_prices"):
        broker.set_prices({
            p["ticker"]: p["result"]["close"]
            for p in processed
            if p.get("result") and p["result"].get("close")
        })
    logger.info(f"[{market_name}] Executing signals for {len(ticker_list)} processed tickers...")
    try:
        limit_tracker = portfolio.get_limit_tracker()
        allow_new_entries = not (
            daemon_state.get("halt_new_entries")
            or daemon_state.get("halt_top_k_stale")
            or daemon_state.get("paused_by_user")
        )
        if daemon_state.get("halt_new_entries"):
            logger.warning(f"[{market_name}] Reconciliation mismatch unresolved — new entries blocked")
        if daemon_state.get("halt_top_k_stale"):
            logger.warning(f"[{market_name}] top_k_screen stale/missing — new entries blocked")
        if daemon_state.get("paused_by_user"):
            logger.info(f"[{market_name}] Buying paused by user — new entries blocked")

        # VIX entry gate: block new entries when ^VIX >= strategy-owned threshold.
        # Uses hourly VIX data for real-time gating. Fail open if fetch fails.
        if allow_new_entries:
            from ..strategy.base.registry import STRATEGY_REGISTRY
            from ..quant_hmm.sentiment import fetch_vix_hourly
            strategy_name = config.get("markets", {}).get(market_name, {}).get("defaults", {}).get("strategy", "")
            entry_cls = STRATEGY_REGISTRY.get(strategy_name, {}).get("entry")
            vix_threshold = getattr(entry_cls, "vix_entry_gate_threshold", None)
            if vix_threshold is not None:
                vix_df = fetch_vix_hourly()
                vix_current = float(vix_df["Close"].iloc[-1]) if vix_df is not None and not vix_df.empty else None
                if vix_current is not None and vix_current >= vix_threshold:
                    allow_new_entries = False
                    logger.warning(
                        f"[{market_name}] VIX gate: VIX={vix_current:.1f} >= {vix_threshold:.0f} "
                        f"— new entries blocked"
                    )
                elif vix_current is not None:
                    logger.info(f"[{market_name}] VIX gate: VIX={vix_current:.1f} < {vix_threshold:.0f} — entries open")
                else:
                    logger.warning(f"[{market_name}] VIX gate: fetch failed — entries allowed (fail open)")

        market_currency = get_market_currency(market_name, config)
        buys, sells, skipped = execute_signals_with_retry(
            market_name, ticker_list, DATA_DIR, portfolio, limit_tracker, broker,
            allow_new_entries, logger,
            market_currency=market_currency,
            daemon_state=daemon_state,
            protective_stops=protective_stops,
            stop_buffer_pct=stop_buffer_pct,
        )
        # HOLD entries are bare tickers; rejected-signal entries carry a "(reason)"
        # suffix (see execute.py) — split on that to report HOLD separately from
        # real BUY/SELL signals blocked downstream (capacity, qty, entries-halted).
        hold_count = sum(1 for s in skipped if "(" not in s)
        rejected_count = len(skipped) - hold_count
        logger.info(f"  BUY:  {len(buys)}, SELL: {len(sells)}, HOLD: {hold_count}, REJECTED: {rejected_count}")
        for b in buys:
            logger.info(f"    BUY: {b}")
        for s in sells:
            logger.info(f"    SELL: {s}")
        portfolio.save()
    except Exception as e:
        logger.error(f"  Error executing signals (unrecoverable): {e}", exc_info=True)


def retry_pending_tickers(
    config: dict,
    daemon_state: dict,
    portfolio: object,
    broker: object,
    logger: logging.Logger,
    protective_stops: bool = False,
    stop_buffer_pct: float = 1.5,
) -> None:
    """Re-evaluate and execute tickers left unresolved by an execution interrupt.

    Runs immediately once reconciliation confirms clear, rather than waiting
    for that market's next hourly cycle. Re-evaluates fresh (not a replay of
    the stale signal) so a long outage naturally reflects whatever's true now
    instead of firing at a stale price. One-shot: the pending record is
    popped *before* the attempt (consumed), not after — a fresh interrupt
    during the retry writes its own new pending_retry_tickers entry (via
    execute_signals_with_retry's own interrupt handler), and popping after
    the attempt would clobber that fresh write. This is bounded by requiring
    reconciliation to clear again before the next attempt fires, not a loop.
    """
    pending = daemon_state.get("pending_retry_tickers", {})
    if not pending:
        return

    for market_name in list(pending.keys()):
        market_cfg = config.get("markets", {}).get(market_name)
        if market_cfg is None:
            daemon_state.get("pending_retry_tickers", {}).pop(market_name, None)
            continue
        if not is_trading_hours(market_cfg, logger, market_name=market_name):
            logger.info(f"[{market_name}] Market closed — deferring interrupted-ticker retry to next open")
            continue

        tickers = daemon_state.get("pending_retry_tickers", {}).pop(market_name, [])
        in_scope = load_in_scope_tickers(market_name, logger)
        overrides = load_ticker_overrides(market_name, logger)
        # ibkr_backfill_universe.py completed 2026-08-14 (589/603 tickers,
        # see HANDOFF.md) — back on the local IBKR-backed cache.
        defaults = {"signal_reports_only": True, "source": "ibkr", **market_cfg.get("defaults", {})}
        defaults["backtest_timeout_seconds"] = config.get("daytime", {}).get("backtest_timeout_seconds", 600)
        retry_tickers = [t for t in tickers if t in in_scope]
        if not retry_tickers:
            save_daemon_state(daemon_state)
            continue

        logger.info(f"[{market_name}] Retrying previously-interrupted ticker(s) immediately: {retry_tickers}")
        retried = [
            _evaluate_ticker(ticker, overrides, defaults, logger, market_name, pin_open_strategy=True)
            for ticker in retry_tickers
        ]
        _execute_processed_tickers(
            market_name, retried, config, daemon_state, portfolio, broker, logger,
            protective_stops=protective_stops, stop_buffer_pct=stop_buffer_pct,
        )
        save_daemon_state(daemon_state)


def process_cycle(
    market_name: str,
    market_cfg: dict,
    config: dict,
    daemon_state: dict,
    portfolio: object,
    broker: object,
    logger: logging.Logger,
    last_cycle_hour: dict | None = None,
    protective_stops: bool = False,
    stop_buffer_pct: float = 1.5,
    workers: int = 1,
    allocation_mgr: object | None = None,
    tier_mode: bool = False,
) -> int:
    """Run one market cycle: prioritize open positions, then round-robin through candidates.

    In tier_mode, skip round-robin and only manage tier rebalancing.

    Returns number of tickers processed.
    """
    if last_cycle_hour is None:
        last_cycle_hour = {}

    in_scope = load_in_scope_tickers(market_name, logger)
    overrides = load_ticker_overrides(market_name, logger)
    if not in_scope and not tier_mode:
        logger.debug(f"  {market_name}: no in-scope tickers")
        return 0

    # Open positions always run first — unconditionally, not filtered by
    # in_scope, which can lag behind execution_state.json if a ticker was
    # dropped from its watchlist since the last overnight_scope run (see
    # get_open_positions()'s docstring).
    # In tier_mode, positions are managed exclusively by the tier allocator;
    # running HMM on tier assets (ISF.L, EQGB.L, etc.) would waste CPU and
    # could fire conflicting SELL orders that diverge allocation_mgr.current_asset.
    if tier_mode:
        open_positions = []
        must_run = []
    else:
        open_positions = get_open_positions(market_name, logger)
        must_run = list(open_positions)

    # Remaining budget for candidates
    max_seconds = config.get("daytime", {}).get("max_seconds_per_cycle", 1500)
    cycle_start = time.time()

    # Daemon cycles skip chart/HTML rendering unless a signal fires; a market
    # config can override by setting defaults.signal_reports_only = false.
    # ibkr_backfill_universe.py completed 2026-08-14 (589/603 tickers,
    # see HANDOFF.md) — back on the local IBKR-backed cache.
    defaults = {"signal_reports_only": True, "source": "ibkr", **market_cfg.get("defaults", {})}
    defaults["backtest_timeout_seconds"] = config.get("daytime", {}).get("backtest_timeout_seconds", 600)
    processed = []
    skipped_budget = []

    # Stage 1: must-run (open positions)
    logger.info(f"[{market_name}] Must-run ({len(must_run)} positions):")
    for ticker in must_run:
        remaining = max_seconds - (time.time() - cycle_start)
        if remaining <= 0:
            logger.debug(f"  {ticker}: budget exhausted")
            skipped_budget.append(ticker)
            break

        # Check for manual sell/pause commands between tickers rather than only
        # once per full market pass — a user-initiated sell shouldn't queue
        # behind an entire round-robin scan (can run ~20+ min).
        process_manual_commands_wrapper(config, portfolio, broker, logger, daemon_state)
        _write_app_status_snapshot_safe(portfolio, daemon_state, config, last_cycle_hour, logger,
                                       allocation_mgr=allocation_mgr, tier_mode=tier_mode)

        logger.debug(f"  Processing {ticker}")
        result = _evaluate_ticker(ticker, overrides, defaults, logger, market_name, pin_open_strategy=True, tier_mode=tier_mode)
        processed.append(result)

    # Stage 2: candidates (round-robin through rest) — skipped in tier_mode
    remaining_budget = max_seconds - (time.time() - cycle_start)
    buffer_secs = config.get("daytime", {}).get("cycle_buffer_minutes", 5) * 60
    cursor_start = cursor_end = round_robin_universe_len = None
    if not tier_mode and remaining_budget > buffer_secs:
        remaining_budget -= buffer_secs
        round_robin_universe = [t for t in in_scope if t not in must_run]
        round_robin_universe_len = len(round_robin_universe)
        candidates, cursor_start = next_round_robin_slice(
            market_name,
            round_robin_universe,
            daemon_state,
            logger,
        )

        logger.info(f"[{market_name}] Round-robin ({len(candidates)} candidates, {remaining_budget:.0f}s budget, workers={workers}):")
        n_attempted = 0
        if workers > 1:
            import threading
            from concurrent.futures import ThreadPoolExecutor, as_completed
            state_lock = threading.Lock()
            process_manual_commands_wrapper(config, portfolio, broker, logger, daemon_state)
            _write_app_status_snapshot_safe(portfolio, daemon_state, config, last_cycle_hour, logger,
                                           allocation_mgr=allocation_mgr, tier_mode=tier_mode)
            with ThreadPoolExecutor(max_workers=workers) as executor:
                futures = {
                    executor.submit(
                        _evaluate_ticker, t, overrides, defaults, logger,
                        market_name, pin_open_strategy=False, state_lock=state_lock, tier_mode=tier_mode,
                    ): t
                    for t in candidates
                }
                for future in as_completed(futures):
                    processed.append(future.result())
                    n_attempted += 1
                    process_manual_commands_wrapper(config, portfolio, broker, logger, daemon_state)
                    _write_app_status_snapshot_safe(portfolio, daemon_state, config, last_cycle_hour, logger,
                                                   allocation_mgr=allocation_mgr, tier_mode=tier_mode)
                    now_remaining = max_seconds - (time.time() - cycle_start)
                    if now_remaining <= buffer_secs:
                        cancelled = [ticker for f, ticker in futures.items() if f.cancel()]
                        skipped_budget.extend(cancelled)
                        if cancelled:
                            logger.info(
                                f"[{market_name}] Parallel budget exhausted "
                                f"({now_remaining:.0f}s left), cancelled {len(cancelled)} pending"
                            )
                        break
            process_manual_commands_wrapper(config, portfolio, broker, logger, daemon_state)
            _write_app_status_snapshot_safe(portfolio, daemon_state, config, last_cycle_hour, logger,
                                           allocation_mgr=allocation_mgr, tier_mode=tier_mode)
        else:
            for ticker in candidates:
                now_remaining = max_seconds - (time.time() - cycle_start)
                if now_remaining <= buffer_secs:
                    logger.debug(f"  {ticker}: budget near exhausted ({now_remaining:.0f}s left)")
                    skipped_budget.append(ticker)
                    break

                process_manual_commands_wrapper(config, portfolio, broker, logger, daemon_state)
                _write_app_status_snapshot_safe(portfolio, daemon_state, config, last_cycle_hour, logger,
                                               allocation_mgr=allocation_mgr, tier_mode=tier_mode)

                logger.debug(f"  Processing {ticker}")
                result = _evaluate_ticker(ticker, overrides, defaults, logger, market_name, pin_open_strategy=False, tier_mode=tier_mode)
                processed.append(result)
                n_attempted += 1

        cursor_end = advance_round_robin_cursor(
            market_name, round_robin_universe_len, cursor_start, n_attempted, daemon_state, logger
        )

    # Execute signals once for all processed tickers this cycle.
    # Skipped in tier_mode: no HMM-managed positions; tier allocator handles all orders below.
    if not tier_mode:
        _execute_processed_tickers(
            market_name, processed, config, daemon_state, portfolio, broker, logger,
            protective_stops=protective_stops, stop_buffer_pct=stop_buffer_pct,
        )

    # Multi-tier allocation rebalance — runs once per cycle, after main signal execution.
    # 4-tier rebalance: Nasdaq/EQGB.L (VXN), VUSA (VIX≤15), ISF.L (15<VIX≤17.5), CSH2.L (VIX>17.5).
    if allocation_mgr is not None:
        # RAW bar-start stamps, not the :30-relabelled frames: IndexFeed decides whether a bar has ended from its stamp.
        from ..quant_hmm.sentiment import fetch_vix_hourly_raw as _fetch_vix_hourly, fetch_vxn_hourly_raw as _fetch_vxn_hourly
        logger.debug(f"[{market_name}] Allocation: getting VIX/VXN latest completed hourly bars")

        vix_current = allocation_mgr._get_vix_current(_fetch_vix_hourly)
        vxn_current = allocation_mgr._get_vxn_current(_fetch_vxn_hourly)

        # Both indices gone for longer than the outage limit: keep going with both readings None so the
        # signal falls to cash, instead of skipping the block and holding Nasdaq blind.
        data_lost, data_newly_lost = allocation_mgr.data_outage()
        if data_newly_lost:
            outage_hours = allocation_mgr.outage_limit_hours
            logger.error(f"[{market_name}] Allocation: VIX and VXN both unavailable for over {outage_hours:g}h — forcing cash")
            try:
                from ..output.emailer import send_data_outage_alert
                send_data_outage_alert(outage_hours, allocation_mgr.current_asset)
            except Exception as _e:
                logger.error(f"Data outage alert send failed: {_e}")

        if vix_current is not None:
            logger.debug(f"[{market_name}] Allocation: VIX current = {vix_current:.2f}")
        if vxn_current is not None:
            logger.debug(f"[{market_name}] Allocation: VXN current = {vxn_current:.2f}")

        if vix_current is not None or vxn_current is not None or data_lost:
            from datetime import date as _date
            today = _date.today()
            vvix_band = update_vvix_band(
                daemon_state,
                allocation_mgr.vvix_edge_low, allocation_mgr.vvix_edge_high,
                n_confirm=allocation_mgr.vvix_confirm_days, logger=logger,
            )

            from ..allocation import crash_recovery_override
            cro_cfg = crash_recovery_override.load_config(config.get("crash_recovery_override"))
            force_tier1 = False
            if cro_cfg["enabled"]:
                cro_state = daemon_state.get("crash_override", {})
                override_holding = bool(cro_state.get("fired")) and not cro_state.get("resolved")
                if vxn_current is not None:
                    # While the override holds EQGB.L the un-overridden base book is notionally
                    # still in cash, so "base caught up" must be judged at the ENTRY gate — the
                    # actual current_asset would select the wider hold/exit deadband gate and
                    # resolve the override far earlier than the backtested mechanism.
                    force_tier1 = crash_recovery_override.update_and_decide(
                        daemon_state, today, cro_cfg,
                        base_would_pick_nasdaq=allocation_mgr.would_pick_nasdaq(
                            vxn_current, vvix_band,
                            assume_asset="CSH2.L" if override_holding else None,
                        ),
                        logger=logger,
                    )
                elif override_holding and not data_lost:
                    # Transient VXN gap mid-override: pin the forced position rather than letting
                    # tier 1 fail on "VXN unavailable" and round-trip the book for one bad quote
                    # fetch. A prolonged VIX+VXN outage (data_lost) still falls to cash.
                    force_tier1 = True
                    logger.warning(
                        f"[{market_name}] Crash-recovery override active but VXN unavailable this "
                        "cycle — holding the forced Nasdaq position through the data gap"
                    )

            try:
                required_tickers = ["EQGB.L", "VUSA", "ISF.L", "CSH2.L"]

                # Skip price fetch if broker disconnected (avoids 4 ERROR lines per cycle).
                if not broker.is_connected():
                    logger.debug(f"[{market_name}] Allocation: broker not connected — skipping price fetch")
                    current_prices = {t: None for t in required_tickers}
                else:
                    # Fetch current prices from broker (4 tickers × ~2s each = ~8s latency).
                    # TODO: optimize with cached quotes or batch fetch if cycle latency becomes issue.
                    from ..broker.symbols import sizing_price
                    current_prices = {}
                    enabled_now = set(allocation_mgr.enabled_assets())
                    held_now = broker.get_open_positions()
                    seed_buys_allowed = not (
                        daemon_state.get("halt_new_entries") or daemon_state.get("paused_by_user")
                    )
                    # Shares retry_cold_start_seed_buys' own cooldown timestamp so a cash-exhausted
                    # seed buy (unfunded tier asset that can never clear MIN_TRADE_UNITS) doesn't
                    # retry — and ERROR-log — every single hourly cycle forever on top of that
                    # function's own 5-minute retries (2026-10-21/22 prod: VUSA/ISF.L burned cash
                    # 642.72 -> 1.33 seeding, then repeated this every cycle with no cooldown).
                    seed_retry_at = daemon_state.get("next_seed_buy_retry_at")
                    seed_buy_in_cooldown = bool(seed_retry_at) and datetime.now(timezone.utc) < datetime.fromisoformat(seed_retry_at)
                    for ticker in required_tickers:
                        # Disabled tiers (e.g. lower_tiers_enabled=false) with no existing position
                        # need no price at all — skip the broker call entirely instead of raising
                        # and error-logging every cycle forever (2026-10-23 prod: VUSA/ISF.L spam).
                        if ticker not in enabled_now and not held_now.get(ticker):
                            current_prices[ticker] = None
                            continue
                        try:
                            price = sizing_price(ticker, broker.get_last_price(ticker))
                            current_prices[ticker] = price if price > 0 else None
                        except Exception as _price_err:
                            seeded = None
                            is_cold_start_candidate = (
                                ticker in enabled_now and not held_now.get(ticker) and seed_buys_allowed
                            )
                            if is_cold_start_candidate and not seed_buy_in_cooldown:
                                seeded = _seed_tier_price(ticker, broker, portfolio, config, market_name, logger)
                                if seeded is None:
                                    daemon_state["next_seed_buy_retry_at"] = (
                                        datetime.now(timezone.utc) + timedelta(seconds=_SEED_BUY_RETRY_COOLDOWN_SECONDS)
                                    ).isoformat()
                                    save_daemon_state(daemon_state)
                            current_prices[ticker] = seeded
                            if seeded is None:
                                if is_cold_start_candidate:
                                    logger.warning(
                                        f"[{market_name}] {ticker} still unpriced (cold-start seed buy "
                                        f"pending/cooling down, insufficient cash so far) — will retry: {_price_err}"
                                    )
                                else:
                                    logger.error(f"[{market_name}] Failed to fetch price for {ticker}: {_price_err}")

                # Disabled tiers are held at the minimum but must not block the enabled tiers' rebalance
                required_prices = set(allocation_mgr.enabled_assets())

                if all(current_prices.get(t) is not None for t in required_prices):
                    # Tier holdings live at the broker, not in the ledger, so the broker is the source of truth
                    broker_cash = broker.get_available_cash()
                    alloc_positions = broker.get_open_positions()
                    # Ledger follows the broker for tier holdings before anything is placed against them
                    from ..allocation.allocation_manager import ASSET_TIERS
                    allocation_mgr.note_unseen_fills(
                        {t: (portfolio.positions.get(t) or {}).get("quantity", 0.0) for t in ASSET_TIERS},
                        alloc_positions, current_prices)
                    alloc_cash = allocation_mgr.spendable_cash(broker_cash)
                    tier_notes = portfolio.sync_tier_positions(
                        alloc_positions, current_prices, list(ASSET_TIERS), market_name, "GBP")
                    for note in tier_notes:
                        logger.warning(f"[{market_name}] Tier ledger corrected: {note}")
                    if tier_notes:
                        portfolio.save()
                    orders = allocation_mgr.rebalance(
                        today=today,
                        vxn=vxn_current,
                        vix=vix_current,
                        current_price=current_prices,
                        available_cash=alloc_cash,
                        positions=alloc_positions,
                        vvix_band=vvix_band,
                        logger=logger,
                        force_tier1=force_tier1,
                        ivi=get_current_ivi(config, daemon_state, logger),
                    )
                    daemon_state["tier_allocation_last"] = allocation_mgr.to_persisted_dict()
                    save_daemon_state(daemon_state)
                    if daemon_state.get("last_shadow_update_date") != today.isoformat():
                        tier_since = daemon_state["tier_allocation_last"].get("tier_active_since")
                        if tier_since:
                            try:
                                from ..allocation.shadow_benchmark import compute_shadow_benchmark
                                shadow = compute_shadow_benchmark(_date.fromisoformat(tier_since), today)
                                if shadow is not None:
                                    daemon_state["shadow_benchmark"] = shadow
                            except Exception as _shadow_err:
                                logger.warning(f"Shadow benchmark update failed: {_shadow_err}")
                        daemon_state["last_shadow_update_date"] = today.isoformat()
                        save_daemon_state(daemon_state)
                    def _between_orders() -> None:
                        # A single order's own fill-poll can block up to fill_timeout, so refresh the
                        # heartbeat and pick up manual commands before each one, not only after
                        # the whole orders list (and whole cycle) has resolved.
                        process_manual_commands_wrapper(config, portfolio, broker, logger, daemon_state)
                        _write_app_status_snapshot_safe(portfolio, daemon_state, config, last_cycle_hour, logger,
                                                       allocation_mgr=allocation_mgr, tier_mode=tier_mode)

                    _execute_allocation_orders(
                        orders, allocation_mgr, broker, portfolio, config, daemon_state,
                        current_prices, market_name, logger, before_order=_between_orders,
                    )
                else:
                    _missing = [t for t in required_prices if current_prices.get(t) is None]
                    logger.warning(f"[{market_name}] Allocation: missing required prices for {_missing} — skipping rebalance")
            except Exception as _alloc_err:
                logger.error(f"[{market_name}] Allocation rebalance error: {_alloc_err}")
        else:
            logger.debug(f"[{market_name}] Allocation: VIX and VXN unavailable — skipping rebalance")

    elapsed = time.time() - cycle_start
    n_timeouts = sum(
        1 for p in processed
        if "TIMEOUT" in str(p.get("status", ""))
    )
    cursor_summary = (
        f"cursor {cursor_start}->{cursor_end} of {round_robin_universe_len}"
        if cursor_start is not None else "cursor n/a (no budget for round-robin)"
    )
    logger.info(f"[{market_name}] Cycle done: {len(processed)} tickers processed, "
                f"{len(skipped_budget)} skipped (budget), {n_timeouts} timeout(s), "
                f"{cursor_summary}, {elapsed:.0f}s elapsed")
    return len(processed)


# A rejected buy is retried at this share of its size, up to this many times
_ALLOCATION_BUY_SHRINK = 0.97
_ALLOCATION_BUY_MAX_SHRINKS = 3


def _is_broker_rejection(error: Exception) -> bool:
    """True when T212 refused the order outright (HTTP 400), so it was not placed and a retry cannot double it.

    Timeouts and network errors are not rejections: the order may have been placed.
    """
    from ..broker.types import InsufficientFundsError
    return isinstance(error, InsufficientFundsError) or " failed: 400 " in str(error)


def _seed_tier_price(ticker: str, broker, portfolio, config: dict, market_name: str, logger: logging.Logger) -> float | None:
    """Break the cold-start chicken-and-egg: T212 only prices a held position, so a fresh
    account with zero tier holdings can never price an enabled tier asset, which blocks
    rebalance() forever (see error raised by t212_adapter.get_last_price). Place one minimal
    buy to obtain a holding — and therefore a price — then let the normal rebalance resize it.
    """
    from dataclasses import replace
    from ..allocation.allocation_manager import AllocationOrder, MIN_TRADE_UNITS
    from ..broker.symbols import normalize_fill_price

    order_market_name = _exchange_market_name_for_ticker(ticker)
    order_market_cfg = config.get("markets", {}).get(order_market_name)
    if order_market_cfg and not is_trading_hours(order_market_cfg, logger, market_name=order_market_name, quiet=True):
        logger.info(f"[{market_name}] {ticker}'s exchange ({order_market_name}) closed — deferring seed buy to next open")
        return None

    logger.warning(f"[{market_name}] {ticker} unheld and unpriceable (T212 cold start) — placing minimal seed buy")
    seed_order = AllocationOrder(
        ticker=ticker, action="BUY", quantity=MIN_TRADE_UNITS,
        reason="seed price: T212 has no quote endpoint, only priced positions",
    )
    fill = _place_allocation_order(broker, seed_order, logger, market_name)
    if fill is None:
        logger.error(f"[{market_name}] Seed buy for {ticker} failed — still unpriceable this cycle")
        return None

    price = normalize_fill_price(ticker, fill.fill_price, 0.0)
    fill = replace(fill, fill_price=price)
    portfolio.record_tier_fill(ticker, fill, "BUY", market_name, "GBP")
    portfolio.save()
    logger.info(f"[{market_name}] Seed buy filled: {ticker} qty={fill.quantity} at {price} — priced going forward")
    return price


_SEED_BUY_RETRY_COOLDOWN_SECONDS = 300


def retry_cold_start_seed_buys(
    allocation_mgr, broker, portfolio, config: dict, daemon_state: dict, logger: logging.Logger,
) -> None:
    """Retry an unheld enabled tier asset's seed buy every few minutes instead of waiting for
    the next hourly market cycle — the hourly gate exists for the VIX/VXN signal cadence, not
    for "do we have a price yet", so a cold-start account would otherwise sit unpriced for up
    to an hour after a failed seed buy (e.g. a T212 429 during the first cycle's API burst).

    Bootstrap-only: checks held positions once, seed-buys whichever enabled assets are still
    missing, then marks itself resolved and stops entirely once none are — adds no ongoing API
    load in steady state. Deliberately lighter than a full cycle (no VIX/VXN fetch, no price
    check for already-held tickers, no rebalance()) so retrying doesn't repeat the same burst
    of calls that caused the rate limit in the first place.
    """
    if allocation_mgr is None or daemon_state.get("cold_start_seed_buys_resolved"):
        return
    if daemon_state.get("halt_new_entries") or daemon_state.get("paused_by_user"):
        return

    now = datetime.now(timezone.utc)
    next_retry = daemon_state.get("next_seed_buy_retry_at")
    if next_retry and now < datetime.fromisoformat(next_retry):
        return

    enabled = set(allocation_mgr.enabled_assets())
    if not enabled:
        return
    try:
        held = broker.get_open_positions()
    except Exception as e:
        logger.error(f"Cold-start seed-buy retry: could not read positions: {e}")
        return

    missing = [t for t in enabled if not held.get(t)]
    if not missing:
        daemon_state["cold_start_seed_buys_resolved"] = True
        daemon_state.pop("next_seed_buy_retry_at", None)
        save_daemon_state(daemon_state)
        return

    for ticker in missing:
        _seed_tier_price(ticker, broker, portfolio, config, "cold-start", logger)

    daemon_state["next_seed_buy_retry_at"] = (
        now + timedelta(seconds=_SEED_BUY_RETRY_COOLDOWN_SECONDS)
    ).isoformat()
    save_daemon_state(daemon_state)


def _execute_allocation_orders(
    orders: list, allocation_mgr, broker, portfolio, config: dict, daemon_state: dict,
    current_prices: dict, market_name: str, logger: logging.Logger, before_order: Callable[[], None],
) -> list:
    """Send one rebalance's orders in chunks, record every fill, and alert if any stopped short."""
    from dataclasses import replace
    from ..allocation.order_execution import execute_orders
    from ..broker.symbols import normalize_fill_price

    def can_trade(order) -> bool:
        before_order()
        # Halt still allows exiting a tier position (frees capital, reduces exposure) — only new
        # BUYs are blocked, same as the per-ticker round-robin path's allow_new_entries gate.
        # Read per order, so a pause sent part way through a switch stops the remaining buys.
        if order.action == "BUY" and (daemon_state.get("halt_new_entries") or daemon_state.get("paused_by_user")):
            logger.warning(f"[{market_name}] Allocation: new entries halted — skipping "
                           f"BUY {order.quantity} {order.ticker}")
            return False
        # Gate on the order's OWN exchange hours, not whichever market's cycle happens to be
        # running — an LSE ticker (ISF.L/CSH2.L/EQGB.L) targeted from the sp500 cycle (open
        # 14:30-21:00 London) must still wait for LSE hours (08:00-16:30 London), or the market
        # order rests unrouted and gets self-cancelled by the broker's fill timeout.
        order_market_name = _exchange_market_name_for_ticker(order.ticker)
        order_market_cfg = config.get("markets", {}).get(order_market_name)
        if order_market_cfg and not is_trading_hours(
            order_market_cfg, logger, market_name=order_market_name, quiet=True
        ):
            logger.info(f"[{market_name}] Allocation: {order.ticker}'s exchange ({order_market_name}) closed — "
                        f"deferring {order.action} {order.quantity} {order.ticker} to next open")
            return False
        return True

    def place(order):
        fill = _place_allocation_order(broker, order, logger, market_name)
        if fill is None:
            logger.warning(f"[{market_name}] Allocation order not filled: "
                           f"{order.action} {order.quantity} {order.ticker}")
            return None
        quote_pence = (current_prices.get(order.ticker) or 0.0) * 100
        price = normalize_fill_price(order.ticker, fill.fill_price, quote_pence)
        if price <= 0:  # filled, but T212 returned no price: value it at the quote, not at nothing
            price = current_prices[order.ticker]
        fill = replace(fill, fill_price=price)
        allocation_mgr.note_fill(order.action, fill.fill_price * fill.quantity)
        portfolio.record_tier_fill(order.ticker, fill, order.action, market_name, "GBP")
        portfolio.save()
        return fill

    progress = execute_orders(
        orders, current_prices, allocation_mgr.allocatable_cash, allocation_mgr.max_order_gbp,
        allocation_mgr.commission_pct, place, can_trade, logger,
    )

    short = [(p.order.action, p.order.ticker, p.order.quantity * p.price, p.filled * p.price)
             for p in progress if p.shortfall]
    if short:
        target = allocation_mgr.current_asset
        logger.error(f"[{market_name}] Allocation incomplete (target {target}), retrying next cycle: "
                     + "; ".join(f"{a} {t} £{done:,.0f} of £{planned:,.0f}" for a, t, planned, done in short))
        alert_key = f"{datetime.now(timezone.utc).date().isoformat()}:{target}"
        if daemon_state.get("last_incomplete_switch_alert") != alert_key:
            try:
                from ..output.emailer import send_incomplete_switch_alert
                send_incomplete_switch_alert(target, short)
                daemon_state["last_incomplete_switch_alert"] = alert_key
                save_daemon_state(daemon_state)
            except Exception as e:
                logger.error(f"Incomplete-switch alert send failed: {e}")
    return progress


def _place_allocation_order(broker, order, logger, market_name):
    """Place one tier-allocation order and return its fill, or None.

    A buy rejected for free cash, or a sell rejected outright, is retried smaller. A market buy can fill
    above the quote, so its size can exceed the cash held. A sell retreats as far as it can, since a part-sold
    position still reduces exposure. Anything else skips this order only, so one tier's error cannot stop
    the others.
    """
    from dataclasses import replace
    from ..allocation.allocation_manager import MIN_TRADE_UNITS
    from ..broker.types import InsufficientFundsError

    quantity = order.quantity
    for attempt in range(_ALLOCATION_BUY_MAX_SHRINKS + 1):
        try:
            return broker.place_order(replace(order, quantity=quantity))
        except Exception as e:
            retryable = (
                (order.action == "BUY" and isinstance(e, InsufficientFundsError))
                or (order.action == "SELL" and _is_broker_rejection(e))
            )
            if not retryable or attempt == _ALLOCATION_BUY_MAX_SHRINKS:
                logger.error(f"[{market_name}] Allocation {order.action} {order.ticker} {quantity} failed: {e}")
                return None
            quantity = math.floor(quantity * _ALLOCATION_BUY_SHRINK * 100) / 100
            if quantity < MIN_TRADE_UNITS:
                logger.error(f"[{market_name}] Allocation {order.action} {order.ticker} rejected, too small to retry")
                return None
            logger.warning(f"[{market_name}] Allocation {order.action} {order.ticker} rejected ({e}) — retrying {quantity}")
    return None


def check_overnight_screening(
    config: dict,
    daemon_state: dict,
    logger: logging.Logger,
    tier_mode: bool = False,
) -> None:
    """Check if overnight screening should run, and run if needed.

    Skipped when tier_mode=True (tier allocation only, no candidate discovery).
    """
    if tier_mode:
        return

    tz = ZoneInfo(config.get("overnight_timezone", "Europe/London"))
    now = datetime.now(tz)
    run_time_str = config.get("overnight_run_time", "02:00")
    run_hour, run_minute = map(int, run_time_str.split(":"))

    today = now.date().isoformat()
    last_date = daemon_state.get("last_overnight_date")

    if last_date == today:
        return

    if now.hour == run_hour and now.minute >= run_minute:
        logger.info("Running overnight scope screening...")
        t0 = time.time()
        try:
            from .overnight_scope import main as run_overnight_scope
            run_overnight_scope()
            daemon_state["last_overnight_date"] = today
            save_daemon_state(daemon_state)
            elapsed = time.time() - t0
            logger.info(f"Overnight scope screening complete ({elapsed:.0f}s)")
            for mkt in config.get("markets", {}):
                scope_path = STATE_DIR / f"in_scope_{mkt}.json"
                if not scope_path.exists():
                    continue
                try:
                    scope = json.loads(scope_path.read_text(encoding="utf-8"))
                    kept = scope.get("kept", [])
                    excluded = scope.get("excluded", [])
                    logger.info(f"  [{mkt}] in scope ({len(kept)}): {', '.join(kept)}")
                    by_reason: dict[str, list[str]] = {}
                    for e in excluded:
                        by_reason.setdefault(e["reason"], []).append(e["ticker"])
                    for reason, tickers in sorted(by_reason.items()):
                        logger.info(f"  [{mkt}] excluded by {reason} ({len(tickers)}): {', '.join(tickers)}")
                except Exception as exc:
                    logger.warning(f"  Could not read scope summary for {mkt}: {exc}")
        except Exception as e:
            logger.error(f"Error in overnight screening: {e}")
        _check_top_k_screen_health(daemon_state, config, logger)
        _check_orphaned_positions(config, logger)


def _run_ibkr_data_reconcile_subprocess(config: dict, cfg: dict) -> None:
    """Invoke ibkr_reconcile.py in a standalone subprocess (mirrors
    compute_global_top_k's rank_universe_cli pattern) so its own IBKR
    connection (client_id=4 by default) never touches this process's ib_async
    event loop or execution connection (client_id=1)."""
    import socket
    import subprocess

    broker_cfg = config.get("broker", {})
    host = broker_cfg.get("host", "127.0.0.1")
    port = int(broker_cfg.get("port", 4002))

    # Pre-ping: fail fast with a clean message rather than spawning a subprocess
    # that exits immediately with ConnectionRefusedError and a noisy stack trace.
    try:
        with socket.create_connection((host, port), timeout=5):
            pass
    except OSError as exc:
        raise RuntimeError(f"TWS/Gateway not reachable at {host}:{port} — {exc}") from exc

    cmd = [
        sys.executable, "-m", "Strategy_Auto_Trader.markov_cli.ibkr_reconcile",
        "--lookback-days", str(cfg.get("lookback_days", 14)),
        "--host", host,
        "--port", str(port),
        "--client-id", str(cfg.get("client_id", 4)),
    ]
    timeout_seconds = cfg.get("timeout_seconds", 3600)
    result = subprocess.run(cmd, cwd=ROOT, timeout=timeout_seconds,
                             capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"ibkr_reconcile exited {result.returncode}: {result.stderr[-500:]}")


def check_ibkr_data_reconciliation(
    config: dict,
    daemon_state: dict,
    logger: logging.Logger,
    *,
    run_reconcile: Callable | None = None,
    save_state: Callable | None = None,
) -> None:
    """Run IBKR trade-correction reconciliation once per day at the
    configured time — see markov_cli/ibkr_reconcile.py's module docstring
    for why this exists (fetch_hourly()'s append-only cache never re-checks
    an already-cached bar, so a post-hoc IBKR trade correction would
    otherwise be silently missed forever).

    Scheduled before overnight_scope's default 02:00 run (default 01:00) so
    any corrected bars feed that night's vol/top-K screening and HMM refits,
    not next night's."""
    if run_reconcile is None:
        run_reconcile = _run_ibkr_data_reconcile_subprocess
    if save_state is None:
        save_state = save_daemon_state

    cfg = config.get("ibkr_data_reconcile", {})
    if not cfg.get("enabled", True):
        return

    last_fail = daemon_state.get("last_ibkr_reconcile_fail_ts", 0)
    if time.time() - last_fail < _RECONCILE_RETRY_INTERVAL_SECS:
        return

    tz = ZoneInfo(config.get("overnight_timezone", "Europe/London"))
    now = datetime.now(tz)
    run_time_str = cfg.get("run_time", "04:00")
    run_hour, run_minute = map(int, run_time_str.split(":"))

    today = now.date().isoformat()
    if daemon_state.get("last_ibkr_data_reconcile_date") == today:
        return

    fail_date = daemon_state.get("ibkr_reconcile_fail_date")
    fail_count = daemon_state.get("ibkr_reconcile_fail_count", 0) if fail_date == today else 0
    if fail_count >= 3:
        return

    # Open from run_time to end of day: a gateway that returns late still gets
    # a run. The per-day fail count and the 3-attempt cap bound the retries.
    if (now.hour, now.minute) >= (run_hour, run_minute):
        logger.info(
            "Running IBKR data reconciliation (attempt %d/3, last_success=%s)...",
            fail_count + 1,
            daemon_state.get("last_ibkr_data_reconcile_date", "never"),
        )
        t0 = time.time()
        try:
            run_reconcile(config, cfg)
            daemon_state["last_ibkr_data_reconcile_date"] = today
            daemon_state.pop("ibkr_reconcile_first_fail_ts", None)
            save_state(daemon_state)
            logger.info(f"IBKR data reconciliation complete ({time.time() - t0:.0f}s)")
        except Exception as e:
            now_ts = time.time()
            first_fail_ts = (
                daemon_state.get("ibkr_reconcile_first_fail_ts", now_ts)
                if fail_date == today else now_ts
            )
            outage_min = int((now_ts - first_fail_ts) / 60)
            first_fail_at = datetime.fromtimestamp(first_fail_ts, tz).strftime("%H:%M")
            new_fail_count = fail_count + 1
            # WARNING while retries remain, ERROR once the day's budget is spent.
            log_error = logger.error if new_fail_count >= 3 else logger.warning
            log_error(
                f"Error in IBKR data reconciliation (first failure today at {first_fail_at}, "
                f"~{outage_min}m ago): {e}"
                + (" — giving up for today" if new_fail_count >= 3 else "")
            )
            daemon_state["last_ibkr_reconcile_fail_ts"] = now_ts
            daemon_state["ibkr_reconcile_first_fail_ts"] = first_fail_ts
            daemon_state["ibkr_reconcile_fail_date"] = today
            daemon_state["ibkr_reconcile_fail_count"] = new_fail_count
            save_state(daemon_state)


def _check_orphaned_positions(config: dict, logger: logging.Logger) -> None:
    """After overnight_scope runs, check each market's in_scope_<market>.json
    for orphaned_positions (open positions whose ticker fell out of the
    watchlist file — see screen_market()'s docstring) and alert if any are
    present. Non-halting: the position is already force-kept in scope by
    screen_market(), this is visibility only."""
    for market_name in config.get("markets", {}):
        scope_path = STATE_DIR / f"in_scope_{market_name}.json"
        if not scope_path.exists():
            continue
        try:
            with open(scope_path, encoding="utf-8") as f:
                scope = json.load(f)
        except Exception as e:
            logger.warning(f"  Could not read in_scope_{market_name}.json: {e}")
            continue

        orphaned = scope.get("orphaned_positions", [])
        if orphaned:
            logger.warning(f"  {market_name}: {len(orphaned)} open position(s) "
                           f"missing from watchlist: {', '.join(orphaned)}")
            try:
                from ..output.emailer import send_orphaned_position_alert
                send_orphaned_position_alert(market_name, orphaned)
            except Exception as e:
                logger.error(f"  orphaned-position alert email failed: {e}")


def _check_top_k_screen_health(
    daemon_state: dict,
    config: dict,
    logger: logging.Logger,
) -> None:
    """After overnight_scope runs, check state/top_k_universe.json's status.

    Sets daemon_state["halt_top_k_stale"] = True when the ranking is missing,
    stale (>1 day old), or failed — using a separate key from halt_new_entries
    so reconciliation-halt and top-K-halt are independent conditions that can
    clear independently. Clears the flag when a fresh "ok" ranking is found.
    Only halts if top_k_screen is enabled in config; ignores missing files when
    it is disabled (no ranking is expected in that case).
    """
    top_k_enabled = config.get("top_k_screen", {}).get("enabled", False)
    state_path = STATE_DIR / "top_k_universe.json"

    if not state_path.exists():
        if top_k_enabled:
            logger.warning("  top_k_universe.json missing — halting new entries until ranking recovers")
            daemon_state["halt_top_k_stale"] = True
            try:
                from ..output.emailer import send_top_k_screen_alert
                send_top_k_screen_alert("missing", None)
            except Exception as e:
                logger.error(f"  top_k_screen alert email failed: {e}")
        return

    try:
        with open(state_path, encoding="utf-8") as f:
            state = json.load(f)
    except Exception as e:
        logger.warning(f"  Could not read top_k_universe.json: {e}")
        if top_k_enabled:
            daemon_state["halt_top_k_stale"] = True
        return

    status = state.get("status")
    state_date = state.get("date")
    is_stale = False
    if state_date:
        try:
            age_days = (datetime.now(timezone.utc).date() - datetime.fromisoformat(state_date).date()).days
            is_stale = age_days > 1
        except Exception as e:
            logger.warning(f"  Could not parse top_k_universe.json date {state_date!r}: {e}")

    if status != "ok" or is_stale:
        effective_status = "stale" if is_stale else (status or "unknown")
        logger.warning(f"  top_k_screen status={effective_status} (state date {state_date}) — halting new entries")
        daemon_state["halt_top_k_stale"] = True
        try:
            from ..output.emailer import send_top_k_screen_alert
            send_top_k_screen_alert(effective_status, state_date)
        except Exception as e:
            logger.error(f"  top_k_screen alert email failed: {e}")
    else:
        if daemon_state.get("halt_top_k_stale"):
            logger.info("  top_k_screen healthy — clearing halt_top_k_stale")
        daemon_state["halt_top_k_stale"] = False


def resolve_protective_stops(
    protective_stops: bool, tier_mode: bool, logger: logging.Logger
) -> bool:
    """Whether backstop stop orders should run, given the daemon's mode.

    Tier assets are rebalanced by the allocator, never exited on a stop, so a
    backstop stop under one would fire against the allocator's own intent.
    Resolved once at startup rather than at each call site so no stop path
    stays reachable in tier_mode.
    """
    if tier_mode and protective_stops:
        logger.warning("--protective-stops ignored in --tier-mode "
                       "(tier assets are allocator-managed, not stop-managed)")
        return False
    return protective_stops


def check_protective_stops(
    portfolio: object,
    broker: object,
    logger: logging.Logger,
    stop_buffer_pct: float = 1.5,
) -> None:
    """Invariant check: every open position has a live protective stop.

    Re-places missing stops, journals vanished-stop-with-fill as stop_loss,
    and cancels orphan stops with no matching position.
    """
    if not broker.is_connected():
        global _last_reconnect_failure
        now_ts = time.time()
        if now_ts - _last_reconnect_failure < 600:
            return  # suppress reconnect spam; TWS likely down/weekend
        try:
            broker.connect()
            time.sleep(5)  # settle: TWS session may not be ready to accept orders immediately post-reconnect
        except Exception as e:
            _last_reconnect_failure = now_ts
            logger.warning(f"check_protective_stops: broker reconnect failed: {e}")
            return

    try:
        open_stops = broker.get_open_stop_orders()
    except Exception as e:
        logger.warning(f"check_protective_stops: could not fetch open stops: {e}")
        return

    for ticker, pos in list(portfolio.positions.items()):
        if not pos.get("stop_managed", True):
            continue

        perm_id = pos.get("stop_perm_id")
        if perm_id and perm_id in open_stops:
            continue

        if perm_id:
            try:
                fill = broker.get_stop_fill(perm_id)
                if fill is not None:
                    logger.warning(f"{ticker}: protective stop FILLED @ {fill.fill_price}")
                    portfolio.record_exit(ticker, fill, exit_type="stop_loss")
                    portfolio.clear_stop_order(ticker)
                    portfolio.save()
                    continue
            except Exception as e:
                logger.warning(f"{ticker}: error checking stop fill: {e}")

            logger.warning(f"{ticker}: stop {perm_id} vanished without execution — re-placing")

        if _stop_retry_after.get(ticker, 0.0) > time.time():
            logger.debug(f"{ticker}: stop re-place suppressed (backoff active)")
            continue

        from ..broker.types import StopOrderRequest
        try:
            buffered_stop = pos.get("stop_level", 0) * (1 - stop_buffer_pct / 100)
            if not buffered_stop or buffered_stop <= 0:
                buffered_stop = pos.get("stop_price")
            if not buffered_stop or buffered_stop <= 0:
                logger.warning(f"{ticker}: cannot determine stop price, skipping re-place")
                continue

            req = StopOrderRequest(ticker, pos["quantity"], buffered_stop)
            result = broker.place_stop_order(req)
            if result:
                portfolio.set_stop_order(ticker, result.perm_id, result.stop_price)
                portfolio.save()
                _stop_failures.pop(ticker, None)
                _stop_retry_after.pop(ticker, None)
            else:
                n = _stop_failures.get(ticker, 0) + 1
                _stop_failures[ticker] = n
                portfolio.clear_stop_order(ticker)
                portfolio.save()
                if n >= 2:
                    _stop_retry_after[ticker] = time.time() + 180
                    logger.warning(
                        f"{ticker}: stop re-place rejected ({n} consecutive) — suppressed 3 min"
                    )
                    try:
                        from ..output.emailer import send_stop_failure_alert
                        send_stop_failure_alert(ticker, n)
                    except Exception as _e:
                        logger.error(f"Stop failure alert send failed: {_e}")
                else:
                    logger.warning(f"{ticker}: stop re-place rejected ({n} consecutive)")
        except Exception as e:
            logger.warning(f"{ticker}: error re-placing stop: {e}")

    for perm_id, info in open_stops.items():
        if info.ticker not in portfolio.positions:
            logger.warning(f"Orphan stop {perm_id} on {info.ticker} — cancelling")
            try:
                broker.cancel_stop_order(perm_id)
            except Exception as e:
                logger.warning(f"Error cancelling orphan stop {perm_id}: {e}")


def check_pending_order_cancels(
    portfolio: object,
    daemon_state: dict,
    broker: object,
    logger: logging.Logger,
    *,
    config: dict | None = None,
    run_recon: Callable | None = None,
    save_state: Callable | None = None,
) -> None:
    """Resolve entry orders whose cancel request wasn't confirmed in-call.

    Account TIF preset is GTC, so an order the daemon couldn't confirm as
    cancelled won't auto-expire — it can still fill unattended. Runs once per
    cycle (non-blocking) rather than the adapter blocking the trading loop
    waiting for IBKR to confirm. A late fill is a real, previously-untracked
    position, so it triggers an immediate reconciliation pass (same halt +
    alert path as any other broker/portfolio mismatch) instead of waiting
    for the next nightly reconciliation to notice.
    """
    check_fn = getattr(broker, "check_pending_cancels", None)
    if check_fn is None:
        return
    try:
        events = check_fn()
    except Exception as e:
        logger.warning(f"check_pending_order_cancels: error: {e}")
        return

    for event in events:
        if event.outcome == "cancelled":
            logger.info(f"{event.ticker}: pending cancel confirmed — order no longer working")
        elif event.outcome == "filled":
            logger.warning(
                f"{event.ticker}: order filled AFTER cancel was requested "
                f"({event.quantity}x @ {event.fill.fill_price if event.fill else '?'}) "
                f"— running immediate reconciliation"
            )
            (run_recon or run_reconciliation)(
                portfolio, broker, daemon_state, logger, config=config, save_state=save_state,
            )
        elif event.outcome == "unknown":
            logger.warning(
                f"{event.ticker}: pending order vanished from T212 (404) with no confirmed "
                f"fill or cancel status — could be either; running immediate reconciliation "
                f"to check for an untracked fill rather than assuming it's safely gone"
            )
            (run_recon or run_reconciliation)(
                portfolio, broker, daemon_state, logger, config=config, save_state=save_state,
            )
        elif event.outcome == "timeout_alert":
            logger.warning(
                f"{event.ticker}: cancel still unconfirmed after "
                f"{event.elapsed_minutes:.0f} min — order may still be working at IBKR"
            )
            try:
                from ..output.emailer import send_pending_cancel_timeout_alert
                send_pending_cancel_timeout_alert(
                    event.ticker, event.action, event.quantity, event.elapsed_minutes,
                )
            except Exception as e:
                logger.error(f"check_pending_order_cancels: alert email failed: {e}")


DEFAULT_RECONCILIATION_MATERIALITY_THRESHOLD_GBP = 20.0


def run_reconciliation(
    portfolio: object,
    broker: object,
    daemon_state: dict,
    logger: logging.Logger,
    *,
    config: dict | None = None,
    save_state: Callable | None = None,
    send_alert: Callable | None = None,
) -> bool:
    """Compare broker account positions against internal execution state.

    On mismatch: log, email an alert, and set halt_new_entries so no new
    positions are opened until a clean pass. Never auto-corrects either side.

    Discrepancies under config['reconciliation']['materiality_threshold_gbp']
    (default £20) are logged but do not halt — a position missing entirely at
    the broker is never filtered this way regardless of value (see
    discrepancy_values_gbp). Only material discrepancies drive the halt/alert
    and land in daemon_state['reconciliation_discrepancies'].

    Returns "clean", "mismatch", "auth_error" (bad/revoked credential — won't
    self-heal on retry), or "error" (broker positions unavailable, transient).
    """
    from ..broker.reconcile import discrepancy_values_gbp, reconcile_positions
    from ..broker.t212_adapter import T212AuthenticationError
    if save_state is None:
        save_state = save_daemon_state

    if not broker.is_connected():
        logger.info("Reconciliation: broker not connected — connecting...")
        try:
            broker.connect()
        except T212AuthenticationError as e:
            logger.error(f"Reconciliation: broker connect failed (authentication): {e}")
            return "auth_error"
        except Exception as e:
            logger.warning(f"Reconciliation: broker connect failed: {e}")
            return "error"

    logger.debug("Reconciliation: fetching broker positions...")
    try:
        broker_positions = broker.get_open_positions()
    except T212AuthenticationError as e:
        logger.error(f"Reconciliation: could not fetch broker positions (authentication): {e}")
        return "auth_error"
    except Exception as e:
        logger.error(f"Reconciliation: could not fetch broker positions: {e}")
        return "error"

    logger.info(f"Reconciliation: comparing {len(portfolio.positions)} internal position(s) against broker...")
    from ..broker.reconcile import check_stop_fills_for_missing_positions
    resolved_stops = check_stop_fills_for_missing_positions(
        portfolio.positions, broker_positions, broker, portfolio
    )
    if resolved_stops:
        portfolio.save()
        for resolution in resolved_stops:
            logger.info(f"  {resolution}")

    # Log unmanaged broker positions (will be ignored by reconcile_positions)
    internal_tickers = set(portfolio.positions.keys())
    unmanaged = {t: qty for t, qty in broker_positions.items() if t not in internal_tickers}
    if unmanaged:
        logger.info(f"Reconciliation: found {len(unmanaged)} unmanaged broker position(s) (ignored):")
        for ticker, qty in sorted(unmanaged.items()):
            logger.info(f"  {ticker}: {qty} shares")

    discrepancies = reconcile_positions(portfolio.positions, broker_positions)

    if discrepancies:
        threshold = (config or {}).get("reconciliation", {}).get(
            "materiality_threshold_gbp", DEFAULT_RECONCILIATION_MATERIALITY_THRESHOLD_GBP
        )
        values = discrepancy_values_gbp(portfolio.positions, broker_positions, broker, logger)
        immaterial = [d for d in discrepancies if values.get(d.split(":", 1)[0], math.inf) < threshold]
        if immaterial:
            for d in immaterial:
                logger.warning(f"Reconciliation: immaterial mismatch (< £{threshold:g}), not halting — {d}")
            discrepancies = [d for d in discrepancies if d not in immaterial]

    if discrepancies:
        logger.error(f"RECONCILIATION MISMATCH ({len(discrepancies)} discrepancies) "
                     f"— halting new entries:")
        for d in discrepancies:
            logger.error(f"  {d}")
        last_discrepancies = daemon_state.get("reconciliation_discrepancies", [])
        already_alerted = daemon_state.get("reconciliation_mismatch_alerted", False)

        daemon_state["halt_new_entries"] = True
        daemon_state["reconciliation_discrepancies"] = discrepancies

        if discrepancies == last_discrepancies and already_alerted:
            logger.info("Mismatch unchanged since last alert — halt stays set, email suppressed")
        else:
            logger.warning(f"About to send reconciliation mismatch alert ({len(discrepancies)} discrepancies)...")
            try:
                if send_alert is None:
                    from ..output.emailer import send_reconciliation_alert
                    send_alert = send_reconciliation_alert
                send_alert(discrepancies)
            except Exception as e:
                logger.error(f"Reconciliation: alert email failed: {e}")
            daemon_state["reconciliation_mismatch_alerted"] = True

        save_state(daemon_state)
        return "mismatch"

    if daemon_state.get("halt_new_entries"):
        logger.info("Reconciliation clean — re-enabling new entries")
    else:
        logger.info(f"Reconciliation clean: {len(portfolio.positions)} internal "
                    f"positions match broker")
    daemon_state["halt_new_entries"] = False
    daemon_state["reconciliation_discrepancies"] = []
    daemon_state["reconciliation_mismatch_alerted"] = False
    save_state(daemon_state)
    return "clean"


def run_startup_reconciliation(
    daemon_state: dict,
    portfolio: object,
    broker: object,
    logger: logging.Logger,
    *,
    config: dict | None = None,
    run_recon: Callable | None = None,
    save_state: Callable | None = None,
    send_interrupt_alert: Callable | None = None,
    marker_path: Path | None = None,
) -> bool:
    """Reconciliation pass on daemon startup.

    Forces halt_new_entries = True immediately (fail-safe), reads in-flight
    marker if any, delegates to run_reconciliation for the actual comparison,
    and escalates to immediate alert if broker unreachable with marker present.
    Returns True only when reconciliation completes (clean or mismatch), False
    if broker unreachable (caller retries).
    """
    from ..broker.in_flight_marker import read_marker

    if run_recon is None:
        run_recon = run_reconciliation
    if save_state is None:
        save_state = save_daemon_state
    if marker_path is None:
        marker_path = STATE_DIR / "order_in_flight.json"

    daemon_state["halt_new_entries"] = True

    marker = read_marker(marker_path)
    logger.info(f"About to run startup reconciliation (in-flight marker present: {marker is not None})...")

    outcome = run_recon(portfolio, broker, daemon_state, logger,
                        config=config, save_state=save_state)

    if outcome == "error":
        logger.warning("Startup reconciliation could not reach broker — will retry next poll")
        if marker is not None:
            logger.critical("About to send startup in-flight alert (broker unreachable, marker present)...")
            try:
                if send_interrupt_alert is None:
                    from ..output.emailer import send_execution_interrupted_alert
                    send_interrupt_alert = send_execution_interrupted_alert
                send_interrupt_alert(
                    "startup", RuntimeError("broker unreachable at startup with an in-flight order marker present"),
                    [], [], [marker["ticker"]]
                )
            except Exception as e:
                logger.error(f"Startup reconciliation: in-flight alert email failed: {e}")
        return False

    logger.info(f"Startup reconciliation resolved: {outcome} — halt {'cleared' if outcome == 'clean' else 'remains set'}")

    if marker is not None:
        # A market order can be accepted by IBKR moments before the client's
        # socket drops — the fill confirmation never arrives, but the order
        # itself is still live server-side and can complete any time after
        # this reconciliation pass. Position comparison alone can't catch
        # that (it hasn't filled yet), so check the broker's still-working
        # orders for this exact ticker before trusting the marker away.
        stale_order = None
        try:
            for order in broker.get_open_orders():
                if order["ticker"] == marker["ticker"]:
                    stale_order = order
                    break
        except Exception as e:
            logger.error(f"Startup reconciliation: could not check open orders for in-flight marker: {e}")
            daemon_state["halt_new_entries"] = True
            return True

        if stale_order is not None:
            logger.critical(
                f"In-flight marker for {marker['ticker']} still has a live order at the "
                f"broker (status={stale_order['status']}) — halt stays set, marker kept "
                f"for manual resolution."
            )
            daemon_state["halt_new_entries"] = True
            try:
                if send_interrupt_alert is None:
                    from ..output.emailer import send_execution_interrupted_alert
                    send_interrupt_alert = send_execution_interrupted_alert
                send_interrupt_alert(
                    "startup",
                    RuntimeError(
                        f"in-flight order for {marker['ticker']} is still live at the broker "
                        f"(status={stale_order['status']}) after a client disconnect"
                    ),
                    [], [], [marker["ticker"]]
                )
            except Exception as e:
                logger.error(f"Startup reconciliation: stale-order alert email failed: {e}")
            return True

        logger.info("In-flight marker cleared after reconciliation completed")
        marker_path.unlink(missing_ok=True)

    return True


def _load_today_trade_events() -> dict[str, str]:
    """Return {ticker: last_action} for trades executed today from execution_state.json.

    Last action wins so buy+sell same day shows the final state (SELL).
    """
    today = datetime.now().date().isoformat()
    state_path = STATE_DIR / "execution_state.json"
    if not state_path.exists():
        return {}
    try:
        with open(state_path, encoding="utf-8") as f:
            exec_state = json.load(f)
        events: dict[str, str] = {}
        for entry in exec_state.get("trade_log", []):
            if entry.get("date") == today and entry.get("action") in ("BUY", "SELL"):
                events[entry["ticker"]] = entry["action"]
        return events
    except Exception:
        return {}


def _send_nightly_roundup(config: dict, logger: logging.Logger) -> None:
    """Collect day's ticker results and send daily roundup email."""
    from .batch import _collect_results
    from ..output.emailer import send_daily_roundup

    today_events = _load_today_trade_events()

    results = []
    failed = []

    # Iterate through all configured markets and their tickers
    for market_name, market_cfg in config.get("markets", {}).items():
        in_scope = load_in_scope_tickers(market_name, logger)
        if not in_scope:
            continue

        for ticker in in_scope:
            try:
                result = _collect_results(ticker)
                if result:
                    # If the latest backtest re-ran after a trade (showing HOLD),
                    # restore the actual trade event from execution_state.json.
                    if not result.get("trade_event") and ticker in today_events:
                        result["trade_event"] = today_events[ticker]
                    results.append(result)
                else:
                    failed.append({"ticker": ticker, "error": "No result data"})
            except Exception as e:
                logger.warning(f"Failed to collect results for {ticker}: {e}")
                failed.append({"ticker": ticker, "error": str(e)})

    if results or failed:
        logger.info(f"Sending nightly roundup: {len(results)} tickers, {len(failed)} failed")
        send_daily_roundup(results, failed)
    else:
        logger.debug("No ticker results to send in nightly roundup")


def _last_close_from_cache(ticker: str, logger: logging.Logger) -> float:
    """Return last cached close price (pot-currency units) for ticker, or 0.0."""
    try:
        from ..quant_hmm.quant_engine import fetch_hourly
        from ..broker.symbols import sizing_price
        df = fetch_hourly(ticker, historical_only=True)
        if df is not None and not df.empty and "Close" in df.columns:
            raw = float(df["Close"].iloc[-1])
            if raw > 0:
                return sizing_price(ticker, raw)
    except Exception as e:
        logger.warning(f"Nightly P&L: cache close fallback failed for {ticker}: {e}")
    return 0.0


def _build_nightly_pnl_positions(portfolio: object, broker: object, logger: logging.Logger) -> list[dict]:
    """Snapshot each open position with a fresh broker quote for the nightly P&L email.

    Falls back to the last cached close when the live quote is unavailable
    (e.g. market closed at nightly reconciliation time). A per-ticker failure
    on both paths is skipped, not fatal.
    """
    from ..broker.symbols import sizing_price

    rows: list[dict] = []
    for ticker, pos in portfolio.positions.items():
        price_source = "live"
        try:
            raw_price = broker.get_last_price(ticker)
            current_price = sizing_price(ticker, raw_price)
        except Exception as e:
            logger.warning(f"Nightly P&L: quote failed for {ticker}: {e}")
            current_price = 0.0
        if not (current_price > 0):
            current_price = _last_close_from_cache(ticker, logger)
            price_source = "last_close"
        if not (current_price > 0):
            logger.warning(f"Nightly P&L: no usable price for {ticker}, skipping")
            continue

        entry_price = pos["fill_price"]
        quantity = pos["quantity"]
        amount = pos.get("cost_value", entry_price * quantity)
        current_value = current_price * quantity
        rows.append({
            "ticker": ticker,
            "entry_date": pos.get("entry_date", "?"),
            "quantity": quantity,
            "entry_price": entry_price,
            "amount": amount,
            "current_price": current_price,
            "current_value": current_value,
            "currency": pos.get("currency", ""),
            "pl_pct": (current_price - entry_price) / entry_price * 100 if entry_price else 0.0,
            "pl_abs": current_value - amount,
            "price_source": price_source,
        })
    return rows


def check_nightly_reconciliation(
    config: dict,
    daemon_state: dict,
    portfolio: object,
    broker: object,
    logger: logging.Logger,
    protective_stops: bool = False,
    stop_buffer_pct: float = 1.5,
    *,
    run_recon: Callable | None = None,
    save_state: Callable | None = None,
    send_alert: Callable | None = None,
) -> None:
    """Run reconciliation once per day at the configured time (after close)."""
    if run_recon is None:
        run_recon = run_reconciliation
    if save_state is None:
        save_state = save_daemon_state
    tz = ZoneInfo(config.get("overnight_timezone", "Europe/London"))
    now = datetime.now(tz)
    run_time_str = config.get("reconciliation_run_time", "21:30")
    run_hour, run_minute = map(int, run_time_str.split(":"))

    today = now.date().isoformat()
    if daemon_state.get("last_reconcile_date") == today:
        return

    if now.hour == run_hour and now.minute >= run_minute:
        logger.info("Running nightly position reconciliation...")
        outcome = run_recon(portfolio, broker, daemon_state, logger, config=config)
        if protective_stops:
            check_protective_stops(portfolio, broker, logger, stop_buffer_pct)
        # A broker fetch error is not a daily result — leave the date unset so
        # it retries on the next poll within the run window.
        if outcome in ("clean", "mismatch"):
            portfolio.save()
            daemon_state["last_reconcile_date"] = today
            daemon_state["reconciliation_consecutive_error_days"] = 0
            daemon_state["reconciliation_alert_sent"] = False
            daemon_state["reconciliation_auth_alert_sent"] = False
            save_state(daemon_state)

            # Send nightly roundup email
            try:
                _send_nightly_roundup(config, logger)
            except Exception as e:
                logger.error(f"Nightly roundup email failed: {e}", exc_info=True)

            # Send nightly open-position P&L email (qty, amount, current value, P&L)
            if daemon_state.get("last_pnl_email_date") != today:
                try:
                    from ..output.emailer import send_nightly_position_pnl
                    pnl_positions = _build_nightly_pnl_positions(portfolio, broker, logger)
                    send_nightly_position_pnl(pnl_positions)
                    daemon_state["last_pnl_email_date"] = today
                    save_state(daemon_state)
                except Exception as e:
                    logger.error(f"Nightly position P&L email failed: {e}", exc_info=True)
            else:
                logger.debug(f"Nightly position P&L email already sent today ({today}), skipping")
        elif outcome == "auth_error":
            # Dead/revoked credential won't self-heal on retry — alert on first
            # occurrence rather than waiting for the 2-day connectivity grace
            # period below, which assumes the opposite (transient) failure mode.
            if not daemon_state.get("reconciliation_auth_alert_sent"):
                logger.critical(
                    "Reconciliation failed authentication against the broker — "
                    "API key may be expired, revoked, or mismatched for this environment."
                )
                try:
                    if send_alert is None:
                        from ..output.emailer import send_reconciliation_alert
                        send_alert = send_reconciliation_alert
                    send_alert(
                        ["Reconciliation failed authentication against the broker "
                         "(401/403) — check API key validity and environment (demo vs live)."]
                    )
                except Exception as e:
                    logger.error(f"Reconciliation: escalation alert email failed: {e}")
                daemon_state["reconciliation_auth_alert_sent"] = True
                save_state(daemon_state)
        elif outcome == "error":
            # Count at most one error per calendar day — the run window can
            # retry every ~60s for 30+ minutes, and that retry storm must not
            # itself look like an escalating multi-day outage.
            if daemon_state.get("reconciliation_error_date") != today:
                daemon_state["reconciliation_error_date"] = today
                daemon_state["reconciliation_consecutive_error_days"] = (
                    daemon_state.get("reconciliation_consecutive_error_days", 0) + 1
                )
                save_state(daemon_state)
            if (daemon_state.get("reconciliation_consecutive_error_days", 0) >= 2
                    and not daemon_state.get("reconciliation_alert_sent")):
                logger.critical(
                    "Reconciliation has failed to run for "
                    f"{daemon_state['reconciliation_consecutive_error_days']} consecutive days "
                    "— broker connection may be unreachable at the scheduled run time."
                )
                try:
                    if send_alert is None:
                        from ..output.emailer import send_reconciliation_alert
                        send_alert = send_reconciliation_alert
                    send_alert(
                        [f"Reconciliation has not completed successfully for "
                         f"{daemon_state['reconciliation_consecutive_error_days']} consecutive days "
                         "(broker unreachable at run time)"]
                    )
                except Exception as e:
                    logger.error(f"Reconciliation: escalation alert email failed: {e}")
                daemon_state["reconciliation_alert_sent"] = True
                save_state(daemon_state)


VVIX_RETRY_SECONDS = 900  # spacing between daily-close fetches while waiting for a new settled session


def _latest_settled_session(now_utc: datetime) -> date:
    """Newest weekday whose daily index close should be settled by `now_utc` (US/Eastern).
    Shared implementation in cboe_intraday (also used by crash_recovery_override)."""
    from ..allocation.cboe_intraday import latest_settled_session
    return latest_settled_session(now_utc)


def _vvix_last_session(daemon_state: dict) -> date | None:
    """Session date of the last counted VVIX close. State written before session dating stored only
    the calendar day the close was fetched (pre-open, so the previous weekday's close)."""
    if daemon_state.get("vvix_session_date"):
        return date.fromisoformat(daemon_state["vvix_session_date"])
    legacy = daemon_state.get("vvix_last_date")
    if not legacy:
        return None
    day = date.fromisoformat(legacy) - timedelta(days=1)
    while day.weekday() >= 5:
        day -= timedelta(days=1)
    return day


def update_vvix_band(
    daemon_state: dict,
    edge_low: float,
    edge_high: float,
    n_confirm: int,
    logger: logging.Logger,
    *,
    fetch_vvix: Callable | None = None,
    save_state: Callable | None = None,
    now: datetime | None = None,
) -> str:
    """Current confirmed VVIX band ("calm" | "base" | "stressed") for the tier allocator.

    Counts each SETTLED US session's VVIX close exactly once, keyed by that session's date, so
    Friday's close is counted on Friday evening (as soon as CBOE publishes it) and not again on
    Monday. Called from the main loop every poll (outside trading hours too) and from the decision
    cycle; it only fetches when a newer session should have settled than the one last counted,
    and retries at most every `VVIX_RETRY_SECONDS` while waiting for it. Persists two counters in
    `daemon_state` (`vvix_calm_streak_days`, `vvix_stressed_streak_days`) plus the
    `vvix_session_date` cursor (`vvix_last_date` mirrors it for the dashboard).

    Streak rule, matching the research this was validated against (BACKTEST_LOG.md 2026-09-30
    19:05), whose daily closes are stamped after the US session and held until the next: a
    session with VVIX < edge_low extends the calm streak and resets the stressed one; a session
    with VVIX >= edge_high does the reverse; a session in between resets BOTH streaks. A MISSING
    session (fetch failed / daemon was down) does neither — per owner's explicit decision, a gap
    must not silently reset a streak that's still probably valid. A gap over ~4 calendar days
    between counted sessions logs a warning.

    Returns "base" (no VVIX effect — reproduces the pre-VVIX rule) whenever neither streak has
    reached `n_confirm`, including on every call before the first successful fetch.
    """
    if fetch_vvix is None:
        from ..quant_hmm.sentiment import fetch_vvix_daily
        fetch_vvix = fetch_vvix_daily
    if save_state is None:
        save_state = save_daemon_state
    if now is None:
        now = datetime.now(timezone.utc)

    last_session = _vvix_last_session(daemon_state)
    last_attempt = daemon_state.get("vvix_last_attempt_at")
    due = last_session is None or last_session < _latest_settled_session(now)
    if due and last_attempt is not None and (now - datetime.fromisoformat(last_attempt)).total_seconds() < VVIX_RETRY_SECONDS:
        due = False

    if due:
        daemon_state["vvix_last_attempt_at"] = now.isoformat()
        df = fetch_vvix()
        if df is None or df.empty:
            # One missing session is the normal wait for today's settlement; TWO OR MORE means
            # the feed has failed across at least a whole prior session — warn, so a prolonged
            # CBOE outage isn't silent while the confirmed band quietly goes stale.
            from ..allocation.cboe_intraday import previous_settled_session
            if last_session is not None and last_session < previous_settled_session(_latest_settled_session(now)):
                logger.warning(
                    f"VVIX: no settled close counted since {last_session} and the feed is still "
                    "returning nothing — VVIX feed may be down; confirmed band is going stale."
                )
            else:
                logger.debug("VVIX: no new settled close yet — streaks unchanged (gap, not a reset)")
        else:
            import pandas as pd
            session = pd.Timestamp(df.index[-1]).date()
            value = float(df["Close"].iloc[-1])
            if last_session is not None and session <= last_session:
                logger.debug(f"VVIX: close for {session} already counted — waiting for a newer session")
            else:
                calm = daemon_state.get("vvix_calm_streak_days", 0)
                stressed = daemon_state.get("vvix_stressed_streak_days", 0)
                if value < edge_low:
                    calm, stressed = calm + 1, 0
                elif value >= edge_high:
                    calm, stressed = 0, stressed + 1
                else:
                    calm, stressed = 0, 0
                daemon_state["vvix_calm_streak_days"] = calm
                daemon_state["vvix_stressed_streak_days"] = stressed
                daemon_state["vvix_session_date"] = session.isoformat()
                daemon_state["vvix_last_date"] = session.isoformat()
                daemon_state["vvix_last_value"] = value
                if last_session is not None:
                    gap_days = (session - last_session).days
                    if gap_days > 4:
                        logger.warning(
                            f"VVIX: {gap_days} calendar days since the last counted close ({last_session} -> "
                            f"{session}) — confirmed band may be stale relative to what VVIX did in between."
                        )
                logger.info(f"VVIX: {session} close {value:.2f} (calm_streak={calm}, stressed_streak={stressed}, "
                            f"edges={edge_low:g}/{edge_high:g})")
                save_state(daemon_state)

    from ..allocation.allocation_manager import confirmed_vvix_band
    return confirmed_vvix_band(
        daemon_state.get("vvix_calm_streak_days", 0),
        daemon_state.get("vvix_stressed_streak_days", 0),
        n_confirm,
    )


_VVIX_DISPLAY_FEED = None


def read_latest_ivi(csv_path: str | None, logger: logging.Logger) -> float | None:
    """Latest FTSE IVI reading from the user's own live replica (`Build_IVI_VFTSE_Replica/history.csv`,
    a separate checkout — a daily scheduled task appends one row/day, no IBKR call involved here).

    Display/gate input only, read fresh each call (the file is tiny — one row/day). Returns None
    (logging a warning) if `csv_path` is unset, the file is missing, or the last usable row can't
    be parsed — None is a safe no-op everywhere this feeds into (dashboard shows "-", the gate
    itself defaults off and treats a missing reading as "don't enter").
    """
    if not csv_path:
        return None
    import csv
    try:
        with open(csv_path, newline="") as f:
            rows = list(csv.DictReader(f))
    except OSError as e:
        logger.warning(f"IVI replica: could not read {csv_path}: {e}")
        return None
    for row in reversed(rows):
        if row.get("error"):
            continue
        raw = row.get("vftse")
        if not raw:
            continue
        try:
            return float(raw)
        except ValueError:
            continue
    logger.warning(f"IVI replica: no usable row found in {csv_path}")
    return None


_IVI_LIVE_FETCH_TIMEOUT_SECONDS = 240


def _append_ivi_live_history(value: float, logger: logging.Logger) -> None:
    """Append one successful live IVI reading to STATE_DIR/ivi_live_history.csv.

    Same append-only, no-header-dance format as Build_IVI_VFTSE_Replica/history.csv.
    A separate file, not a merge into that one or into daemon_state.json: the daemon's
    own state is profile-scoped and overwritten hourly (get_current_ivi's cache), so
    without this there was no durable record of what the live fetch saw on a given day
    (see the 2026-12-15 Gateway-down gap this was added to let future gaps backfill from).
    """
    import csv
    path = STATE_DIR / "ivi_live_history.csv"
    is_new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(path, "a", newline="") as f:
            writer = csv.writer(f)
            if is_new:
                writer.writerow(["timestamp", "vftse"])
            writer.writerow([datetime.now(timezone.utc).isoformat(timespec="seconds"), value])
    except OSError as e:
        logger.warning(f"IVI live history: could not append to {path}: {e}")


_IVI_LIVE_FETCH_RETRY_BACKOFF_SECONDS = (10, 30)  # one retry after each; last entry is final attempt's wait


def _fetch_live_ivi_once(config: dict) -> tuple[float | None, str | None]:
    """Single attempt at a live FTSE IVI reading. Returns (value, failure_reason) --
    exactly one of the two is None. Never logs; the retry wrapper logs on final failure.
    """
    import socket

    broker_cfg = config.get("broker", {})
    host = broker_cfg.get("host", "127.0.0.1")
    port = int(broker_cfg.get("port", 4002))
    try:
        with socket.create_connection((host, port), timeout=5):
            pass
    except OSError as exc:
        return None, f"TWS/Gateway not reachable at {host}:{port} — {exc}"

    cmd = [sys.executable, "-m", "Strategy_Auto_Trader.markov_cli.ivi_fetch"]
    try:
        result = subprocess.run(
            cmd, cwd=ROOT, timeout=_IVI_LIVE_FETCH_TIMEOUT_SECONDS,
            capture_output=True, text=True,
        )
    except subprocess.TimeoutExpired:
        return None, "timed out"
    if result.returncode != 0:
        # ivi_fetch.py now logs fetch_chain's qualified-contract/received-row
        # counts per expiry to stderr (see ivi_fetch.py) -- keep enough of the
        # tail that those lines survive alongside the traceback, not just the
        # traceback itself.
        return None, f"exited {result.returncode}: {result.stderr[-4000:]}"
    try:
        return float(json.loads(result.stdout)["vftse"]), None
    except (ValueError, KeyError, json.JSONDecodeError) as exc:
        return None, f"could not parse output ({exc}): {result.stdout[-500:]}"


def _fetch_live_ivi_subprocess(config: dict, logger: logging.Logger) -> float | None:
    """One live FTSE IVI reading via the vendored replica (Strategy_Auto_Trader/ivi/),
    run in its own subprocess -- mirrors _run_ibkr_data_reconcile_subprocess's isolation:
    keeps this ib_async connection off the daemon process's own event loop/connection,
    and off the main loop's thread for the minutes a full option-chain fetch can take.

    Retries with a short standoff (_IVI_LIVE_FETCH_RETRY_BACKOFF_SECONDS) before giving up --
    this only runs once per hour (see get_current_ivi), so a couple of short waits don't
    turn into every-poll hammering. Logs a warning only once, on final failure, naming the
    last attempt's reason -- intermediate attempt failures are debug-only, since a transient
    blip that a retry clears isn't worth a daemon-log warning.
    """
    reason = None
    attempts = len(_IVI_LIVE_FETCH_RETRY_BACKOFF_SECONDS) + 1
    for attempt in range(1, attempts + 1):
        value, reason = _fetch_live_ivi_once(config)
        if value is not None:
            if attempt > 1:
                logger.info(f"IVI live fetch: succeeded on attempt {attempt}/{attempts}")
            return value
        logger.debug(f"IVI live fetch: attempt {attempt}/{attempts} failed: {reason}")
        if attempt <= len(_IVI_LIVE_FETCH_RETRY_BACKOFF_SECONDS):
            time.sleep(_IVI_LIVE_FETCH_RETRY_BACKOFF_SECONDS[attempt - 1])

    logger.warning(f"IVI live fetch: failed after {attempts} attempts: {reason}")
    return None


def get_current_ivi(config: dict, daemon_state: dict, logger: logging.Logger) -> float | None:
    """FTSE IVI reading for both the dashboard display and the tier-3 gate.

    When ftse_ivi_gate_enabled is True, pulls a live reading via the vendored
    replica (_fetch_live_ivi_subprocess) throttled to once per hour -- the
    full option-chain fetch is far too heavy to run on every 60s poll, so
    daemon_state["ivi_live_last_fetch_hour"]/["ivi_live_value"] cache it
    across polls within the same hour. The fetch-hour marker is set on attempt,
    not just on success, so a failed live fetch (e.g. IB Gateway connect timeout)
    does not retry every 60s poll -- it falls back to history.csv for the rest
    of that hour and tries again next hour.

    Falls back to the daily history.csv reading (read_latest_ivi) whenever
    the gate is off, or the live fetch fails/hasn't succeeded this hour.

    `ftse_ivi_gate_enabled` lives under config["tier_allocation"], same place
    `MultiTierAllocationManager.from_config` reads it from -- not top-level.

    Live fetch is only attempted during FTSE trading hours (per config["markets"]["ftse"],
    via is_trading_hours) -- outside that window Gateway refuses the connection or the chain
    has no live bids, so every poll would log a warning for nothing.
    """
    if not config.get("tier_allocation", {}).get("ftse_ivi_gate_enabled"):
        return read_latest_ivi(config.get("ivi_replica_csv_path"), logger)

    ftse_market_cfg = config.get("markets", {}).get("ftse")
    if ftse_market_cfg is not None:
        if not is_trading_hours(ftse_market_cfg, logger, market_name="ftse", quiet=True):
            return read_latest_ivi(config.get("ivi_replica_csv_path"), logger)
    elif datetime.now(timezone.utc).weekday() >= 5:  # Sat=5, Sun=6: FTSE 100 doesn't trade
        return read_latest_ivi(config.get("ivi_replica_csv_path"), logger)

    hour_key = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H")
    if daemon_state.get("ivi_live_last_fetch_hour") == hour_key:
        cached = daemon_state.get("ivi_live_value")
        if cached is not None:
            return cached
        return read_latest_ivi(config.get("ivi_replica_csv_path"), logger)

    live = _fetch_live_ivi_subprocess(config, logger)
    daemon_state["ivi_live_last_fetch_hour"] = hour_key
    if live is not None:
        logger.info(f"IVI live fetch: {live}")
        daemon_state["ivi_live_value"] = live
        save_daemon_state(daemon_state)
        _append_ivi_live_history(live, logger)
        return live

    daemon_state["ivi_live_value"] = None
    save_daemon_state(daemon_state)
    return read_latest_ivi(config.get("ivi_replica_csv_path"), logger)


def refresh_indicators(allocation_mgr, daemon_state: dict, logger: logging.Logger, config: dict | None = None) -> None:
    """Keep the dashboard's VIX / VXN / VVIX / IVI current, independent of the decision cycle.

    Runs every main-loop poll at any hour, including after the London close, through the US session
    and its settlement, so the readings follow every completed US hourly bar and end the day on the
    official closes. Reads only: no signal evaluation, no orders. VIX/VXN go through the allocator's
    own IndexFeeds (TTL-cached, so this just keeps them warm for the next decision). VVIX's hourly
    reading is display only; its band still comes from settled daily closes via `update_vvix_band`.
    IVI comes from `get_current_ivi` — a live, hourly-throttled option-chain reading when
    `ftse_ivi_gate_enabled` is True (see that function), else the daily history.csv reading.
    None (and the dashboard shows "-") whenever neither source has a value.
    """
    global _VVIX_DISPLAY_FEED
    from ..allocation.index_feed import IndexFeed
    from ..quant_hmm.sentiment import fetch_vix_hourly_raw, fetch_vvix_hourly_raw, fetch_vxn_hourly_raw
    if _VVIX_DISPLAY_FEED is None:
        _VVIX_DISPLAY_FEED = IndexFeed("VVIX")
    vix = allocation_mgr._get_vix_current(fetch_vix_hourly_raw)
    vxn = allocation_mgr._get_vxn_current(fetch_vxn_hourly_raw)
    vvix = _VVIX_DISPLAY_FEED.current(fetch_vvix_hourly_raw)
    ivi = get_current_ivi(config or {}, daemon_state, logger)
    update_vvix_band(
        daemon_state, allocation_mgr.vvix_edge_low, allocation_mgr.vvix_edge_high,
        n_confirm=allocation_mgr.vvix_confirm_days, logger=logger,
    )
    allocation_mgr.set_indicator_readings(vix=vix, vxn=vxn, vvix=vvix, ivi=ivi)


def process_manual_commands_wrapper(config: dict, portfolio: object, broker: object, logger: logging.Logger, daemon_state: dict) -> None:
    """Wrapper for manual command processing (catch exceptions so daemon survives)."""
    from .manual_commands import process_manual_commands
    try:
        process_manual_commands(config, portfolio, broker, logger, daemon_state=daemon_state)
    except Exception as e:
        logger.error(f"Error processing manual commands: {e}", exc_info=True)


def _startup_tier_state(allocation_mgr, broker, logger: logging.Logger, currency: str, *, release: bool) -> None:
    """Once per daemon start, after the broker is connected: adopt the held tier, then release cash.

    Tier holdings live only at the broker, so the broker is the source of truth for both steps.
    A failure in either step is logged and the daemon keeps going.
    """
    from ..broker.cash_pickup import release_uninvested_cash
    from ..broker.symbols import sizing_price

    prices = {}
    for ticker in allocation_mgr.enabled_assets():
        try:
            prices[ticker] = sizing_price(ticker, broker.get_last_price(ticker))
        except Exception as e:
            logger.error(f"Startup tier state: no price for {ticker}: {e}")
    try:
        allocation_mgr.adopt_held_tier(broker.get_open_positions(), prices, logger)
    except Exception as e:
        logger.error(f"Startup tier state: could not read held tier from broker: {e}")

    if release:
        try:
            release_uninvested_cash(allocation_mgr, broker, logger, currency)
        except Exception as e:
            logger.error(f"Uninvested cash release failed (restart to retry): {e}")


def main(argv: list[str] | None = None) -> int:
    """Main daemon loop."""
    import argparse
    parser = argparse.ArgumentParser(description="Live trading daemon")
    parser.add_argument(
        "--takeover", action="store_true",
        help="Kill any running daemon instance and take over the lock "
             "(used by the Task Scheduler start command)")
    parser.add_argument(
        "--protective-stops", action="store_true", default=False,
        help="Enable protective stop orders (default: off)")
    parser.add_argument(
        "--stop-buffer-pct", type=float, default=1.5,
        help="Stop buffer percentage above strategy stop (default: 1.5)")
    parser.add_argument(
        "--workers", type=int, default=None,
        help="Parallel worker threads for round-robin Stage 2 (default: daytime.workers config or 1)")
    parser.add_argument(
        "--tier-mode", action="store_true", default=False,
        help="Run in tier-rebalance-only mode (skip candidate scanning)")
    parser.add_argument(
        "--send-nightly-roundup", action="store_true",
        help="Send nightly roundup email with today's results and exit")
    parser.add_argument(
        "--profile", default=None,
        help="Assert this daemon is running under the named profile. The "
             "profile is selected by $SAT_PROFILE before import (paths are "
             "fixed at that point), so this flag only confirms intent and "
             "fails loudly on a mismatch.")
    args = parser.parse_args(argv)

    if args.profile and active_profile_name(args.profile) != PROFILE.name:
        print(f"--profile {args.profile!r} does not match the active profile "
              f"{PROFILE.name!r}. Paths are fixed at import, so set the "
              f"environment variable instead: SAT_PROFILE={args.profile}",
              file=sys.stderr)
        return 2

    logger = setup_logging()
    logger.info("="*64)
    logger.info("Live daemon starting")
    logger.info("="*64)

    args.protective_stops = resolve_protective_stops(
        args.protective_stops, args.tier_mode, logger)

    logger.info(f"Startup config: {vars(args)}")

    # Handle --send-nightly-roundup flag (send email and exit)
    if args.send_nightly_roundup:
        logger.info("Sending nightly roundup email...")
        config = load_config()
        try:
            _send_nightly_roundup(config, logger)
            logger.info("Nightly roundup email sent successfully")
        except Exception as e:
            logger.error(f"Failed to send nightly roundup email: {e}", exc_info=True)
            return 1
        return 0

    # Validate startup environment (fail-fast on configuration issues)
    if not validate_startup_environment(logger):
        return 1

    # Prevent multiple daemon instances (held OS file lock)
    # Exit 0 when yielding to a live instance: a single daemon is the desired
    # state, and a nonzero exit would make Task Scheduler restart-loop us.
    if not acquire_process_lock(logger, takeover=args.takeover):
        return 0

    # Lock held — we are the authority; remove any orphan instances that
    # survived a partial kill (e.g. Task Scheduler "End" only kills cmd.exe)
    kill_stray_daemons(logger)

    config = load_config()
    daemon_state = load_daemon_state()
    exec_cfg = config.get("execution", {})
    if args.workers is None:
        args.workers = int(config.get("daytime", {}).get("workers", 1))

    # A cycle_in_progress marker still set at startup means the previous
    # process was killed mid-cycle (e.g. a manual --takeover restart) rather
    # than exiting cleanly — that cycle's round-robin progress for whichever
    # market it names was discarded (advance_round_robin_cursor never ran).
    stale_cycle = daemon_state.get("cycle_in_progress")
    if stale_cycle:
        logger.warning(
            f"Previous process was killed mid-cycle: market={stale_cycle.get('market')} "
            f"started_at={stale_cycle.get('started_at')} — that cycle's round-robin "
            f"progress was lost, cursor unchanged"
        )
        daemon_state["cycle_in_progress"] = None

    # Clean up incomplete runs from prior crashes
    cleanup_incomplete_runs(Path(__file__).resolve().parent.parent.parent / "data", logger)
    dry_run = exec_cfg.get("dry_run", True)

    # Startup self-checks — a half-broken environment (e.g. hmmlearn that
    # imports but cannot fit) must abort here, not trade without signals.
    # Skip broker connectivity check (TWS can reconnect dynamically; don't block startup)
    from ..core.self_check import SelfCheckError, run_startup_checks
    try:
        run_startup_checks(require_broker=False, logger=logger)
    except SelfCheckError as e:
        logger.critical(str(e))
        release_process_lock(logger)
        return 1

    # Set up broker
    if dry_run:
        from ..broker.null_adapter import NullBroker
        logger.info("Using NullBroker (dry run mode)")
        broker = NullBroker(prices={})
    else:
        broker_cfg = config.get("broker", {})
        real_money = bool(exec_cfg.get("real_money", False))
        if real_money and not real_money_marker_present(CONFIG_DIR):
            marker = CONFIG_DIR / "REAL_MONEY_CONFIRMED"
            logger.critical(
                f"execution.real_money is true but no marker file at {marker} — refusing "
                "to start. This checkout's config/overnight_strategy.json is tracked by "
                "git and shared across checkouts; a real-money config meant for one "
                "checkout (e.g. a prod deploy) must not silently go live in another "
                "(e.g. dev) just because it pulled the same commit. If this checkout is "
                "genuinely meant to trade real money, create that file (contents don't "
                "matter, it's never committed) and restart."
            )
            release_process_lock(logger)
            return 1
        provider = broker_cfg.get("provider", "ibkr")

        if provider == "t212":
            from ..broker.t212_adapter import T212Adapter, T212AccountMismatchError
            t212_cfg = broker_cfg.get("t212", {})
            api_key = os.environ.get("T212_API_KEY")
            api_secret = os.environ.get("T212_API_SECRET")
            if not api_key or not api_secret:
                logger.critical(
                    "broker.provider is 't212' but T212_API_KEY/T212_API_SECRET "
                    "are not set in the environment — refusing to place orders")
                release_process_lock(logger)
                return 1
            try:
                broker = T212Adapter(
                    api_key=api_key,
                    api_secret=api_secret,
                    environment=t212_cfg.get("environment", "demo"),
                    allow_live_account=real_money,
                )
            except T212AccountMismatchError as e:
                logger.critical(str(e))
                release_process_lock(logger)
                return 1
            mode = "REAL MONEY" if real_money else "demo"
            logger.warning(f"Using T212Adapter ({mode}) env={broker._environment} "
                           f"— UNVERIFIED against a live T212 account, see t212_adapter.py banner")
        else:
            from ..broker.ibkr_adapter import IBKRAdapter
            expected_account = broker_cfg.get("expected_account")
            if expected_account is None:
                logger.critical(
                    "broker.expected_account is not set and dry_run is false — "
                    "refusing to place orders against an unverified account")
                release_process_lock(logger)
                return 1
            broker_client_id = int(broker_cfg.get("client_id", 1))
            if check_profile_collisions(broker_client_id, expected_account, logger):
                release_process_lock(logger)
                return 1
            record_daemon_identity(broker_client_id, expected_account, logger)
            broker = IBKRAdapter(
                host=broker_cfg.get("host", "127.0.0.1"),
                port=broker_cfg.get("port", 7497),
                client_id=broker_client_id,
                expected_account=expected_account,
                allow_live_account=real_money,
            )
            mode = "REAL MONEY" if real_money else "paper"
            logger.warning(f"Using IBKRAdapter ({mode}) at "
                           f"{broker._host}:{broker._port} account={expected_account}")

    # Set up portfolio
    from ..broker.portfolio import PortfolioManager
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    state_path = STATE_DIR / "execution_state.json"
    capital_pot = float(exec_cfg.get("capital_pot", 20000))
    # Determine primary market currency (from first market in config)
    primary_market = next(iter(config.get("markets", {}).keys()), "ftse")
    currency = get_market_currency(primary_market, config)
    portfolio = PortfolioManager(capital_pot, state_path, currency=currency)

    from ..allocation.allocation_manager import MultiTierAllocationManager
    allocation_mgr = MultiTierAllocationManager.from_config(config.get("tier_allocation"))
    logger.info(f"Allocation manager initialized: tier_mode={args.tier_mode}, current_asset={allocation_mgr.current_asset}, "
                f"thresholds: {allocation_mgr.thresholds_summary()}")

    # Restore last signal (e.g. Friday close) so app_status.json shows something
    # before this session's first successful rebalance — e.g. over a weekend, when
    # the broker refuses connection and no fresh signal can run. Marked "stale" in
    # app_status_dict() once the signal's date isn't today.
    _persisted_tier_signal = daemon_state.get("tier_allocation_last")
    if _persisted_tier_signal:
        allocation_mgr.restore_last_signal(_persisted_tier_signal)
        logger.info(f"Allocation: restored last tier signal from {_persisted_tier_signal.get('signal_date')} "
                    f"(tier {_persisted_tier_signal.get('tier_num')}, asset {_persisted_tier_signal.get('target_asset')})")

    # Broker connection is async and can hang; skip it here and let it fail gracefully
    # when trades are attempted. Daemon can still process tickers and generate signals.
    try:
        if dry_run:
            broker.connect()
            logger.info("Broker connected (dry run)")
        else:
            logger.info("Broker connection deferred (will connect on first trade)")
    except Exception as e:
        logger.error(f"Error connecting to broker: {e}")
        if not dry_run:
            logger.warning("Continuing anyway; will retry on first trade attempt")

    startup_reconciliation_done = False
    startup_tier_state_done = False
    _recon_fail_count = 0
    _recon_first_fail_at = None
    _recon_unreachable_alerted = False
    _recon_alert_attempts = 0
    _recon_bounced = False
    if not dry_run:
        logger.warning("New entries halted pending startup reconciliation")

    # Backoff steps (seconds) applied to startup-reconciliation retries once
    # ALL markets are closed — avoids hammering TWS every poll_interval
    # overnight when it's down (was 60s flat, ~1400 retries/day).
    _RECON_BACKOFF_OFF_HOURS = [60, 120, 300]

    try:
        poll_interval = config.get("daytime", {}).get("poll_interval_seconds", 60)
        last_cycle_hour = {}

        logger.info("Entering main loop")
        shutting_down = False
        while True:
            had_error = False
            _any_market_open = True  # safe default if an exception hits before it's computed below
            try:
                # Check IBKR data reconciliation (before overnight screening, so any
                # corrected bars feed tonight's vol/top-K screening) — but not before
                # startup reconciliation has confirmed live positions against the
                # broker. On a cold start (e.g. after an extended outage), this
                # universe-wide bar fetch can run long; position safety comes first.
                if dry_run or startup_reconciliation_done:
                    check_ibkr_data_reconciliation(config, daemon_state, logger)

                # Check overnight screening
                check_overnight_screening(config, daemon_state, logger, tier_mode=args.tier_mode)

                # Market-open check, used both to gate protective-stop checks below
                # and to decide whether startup-reconciliation retries need to back off.
                _any_market_open = any(
                    is_trading_hours(mcfg, logger, market_name=mname)
                    for mname, mcfg in config.get("markets", {}).items()
                )

                # Startup reconciliation — run on every poll until resolved (live mode
                # only). Also re-entered whenever a mid-run execution interrupt sets
                # needs_reconciliation, so a dropped socket self-heals within one poll
                # interval instead of requiring a daemon restart.
                if not dry_run and (not startup_reconciliation_done or daemon_state.get("needs_reconciliation")):
                    if run_startup_reconciliation(daemon_state, portfolio, broker, logger, config=config):
                        startup_reconciliation_done = True
                        if not startup_tier_state_done:
                            startup_tier_state_done = True
                            _startup_tier_state(
                                allocation_mgr, broker, logger, currency,
                                release=exec_cfg.get("pick_up_uninvested_cash", True),
                            )
                        if _recon_fail_count > 0 and _recon_first_fail_at is not None:
                            elapsed = (datetime.now(timezone.utc) - _recon_first_fail_at).total_seconds()
                            logger.info(f"Broker reconnected after {elapsed:.0f}s ({_recon_fail_count} failed attempts)")
                        _recon_fail_count = 0
                        _recon_first_fail_at = None
                        _recon_unreachable_alerted = False
                        _recon_alert_attempts = 0
                        _recon_bounced = False
                        daemon_state["needs_reconciliation"] = False
                        save_daemon_state(daemon_state)
                        logger.info("Startup reconciliation complete — resuming normal entry evaluation")
                        if args.protective_stops:
                            check_protective_stops(portfolio, broker, logger, args.stop_buffer_pct)
                        retry_pending_tickers(
                            config, daemon_state, portfolio, broker, logger,
                            protective_stops=args.protective_stops,
                            stop_buffer_pct=args.stop_buffer_pct,
                        )
                    else:
                        _recon_fail_count += 1
                        if _recon_first_fail_at is None:
                            _recon_first_fail_at = datetime.now(timezone.utc)
                        _ALERT_AFTER_FAILURES = 5
                        _RECON_ALERT_MAX_ATTEMPTS = 3
                        if _recon_fail_count >= _ALERT_AFTER_FAILURES and not _recon_unreachable_alerted:
                            elapsed_min = int((datetime.now(timezone.utc) - _recon_first_fail_at).total_seconds() // 60)
                            try:
                                from ..output.emailer import send_tws_unreachable_alert
                                send_tws_unreachable_alert(
                                    broker._host, broker._port, elapsed_min
                                )
                                _recon_unreachable_alerted = True
                            except Exception as _e:
                                _recon_alert_attempts += 1
                                logger.error(
                                    f"TWS-unreachable alert email failed "
                                    f"(attempt {_recon_alert_attempts}/{_RECON_ALERT_MAX_ATTEMPTS}): {_e}"
                                )
                                if _recon_alert_attempts >= _RECON_ALERT_MAX_ATTEMPTS:
                                    logger.error(
                                        "TWS-unreachable alert: giving up after "
                                        f"{_recon_alert_attempts} failed send attempts"
                                    )
                                    _recon_unreachable_alerted = True

                        # Auto-bounce: after 10+ consecutive off-hours failures (50 min),
                        # trigger bounce_ibc.ps1 once so the daemon self-heals without
                        # manual intervention. Only fires when all markets are closed —
                        # avoids bouncing TWS while trades could be in flight.
                        _AUTO_BOUNCE_AFTER_FAILURES = 10
                        if (
                            _recon_fail_count >= _AUTO_BOUNCE_AFTER_FAILURES
                            and not _recon_bounced
                            and not _any_market_open
                        ):
                            bounce_script = ROOT / "scripts" / "bounce_ibc.ps1"
                            logger.warning(
                                "Auto-bouncing IBC after %d consecutive failures — running %s",
                                _recon_fail_count, bounce_script,
                            )
                            try:
                                subprocess.Popen(
                                    ["powershell", "-NonInteractive", "-File", str(bounce_script)],
                                    stdout=subprocess.DEVNULL,
                                    stderr=subprocess.DEVNULL,
                                )
                                _recon_bounced = True
                            except Exception as _be:
                                logger.error("Auto-bounce failed to launch: %s", _be)

                # Nightly broker/state reconciliation (real broker only)
                if not dry_run:
                    check_nightly_reconciliation(
                        config, daemon_state, portfolio, broker, logger,
                        protective_stops=args.protective_stops,
                        stop_buffer_pct=args.stop_buffer_pct,
                    )

                # Check protective stops (before ticker processing) — only when at
                # least one market is open; TWS refuses connections on weekends/off-hours.
                if args.protective_stops and not dry_run and startup_reconciliation_done and _any_market_open:
                    check_protective_stops(portfolio, broker, logger, args.stop_buffer_pct)

                # Resolve any entry-order cancels IBKR hasn't confirmed yet
                if not dry_run and startup_reconciliation_done:
                    check_pending_order_cancels(portfolio, daemon_state, broker, logger, config=config)

                # Process manual sell commands from mobile app
                process_manual_commands_wrapper(config, portfolio, broker, logger, daemon_state)

                # Cold-start bootstrap: retry an unheld tier asset's seed buy every few
                # minutes rather than waiting for the next hourly market cycle (see
                # retry_cold_start_seed_buys docstring). No-ops once resolved.
                if args.tier_mode and not dry_run and startup_reconciliation_done:
                    retry_cold_start_seed_buys(
                        allocation_mgr, broker, portfolio, config, daemon_state, logger,
                    )

                # Dashboard indicators (VIX/VXN/VVIX) follow every completed US hourly bar and the
                # settled closes, at any hour — separate from the decision cycle below, which only
                # runs in market hours. Read-only: no signals, no orders.
                if allocation_mgr is not None:
                    try:
                        refresh_indicators(allocation_mgr, daemon_state, logger, config)
                    except Exception as e:
                        logger.error(f"Indicator refresh failed: {e}", exc_info=True)

                # Check each market
                now = datetime.now(timezone.utc)
                for market_name, market_cfg in config.get("markets", {}).items():
                    if not is_trading_hours(market_cfg, logger, market_name=market_name, quiet=True):
                        continue

                    current_hour = now.hour
                    last_hour = last_cycle_hour.get(market_name, -1)

                    if current_hour != last_hour:
                        logger.info(f"\n{'='*64}")
                        logger.info(f"[{market_name}] Starting cycle")
                        logger.info(f"{'='*64}")

                        # Persisted immediately (not just held in memory) so a
                        # mid-cycle kill leaves a marker the next startup can
                        # see — see the stale_cycle check above.
                        daemon_state["cycle_in_progress"] = {
                            "market": market_name,
                            "started_at": datetime.now(timezone.utc).isoformat(),
                        }
                        save_daemon_state(daemon_state)

                        process_cycle(
                            market_name, market_cfg, config,
                            daemon_state, portfolio, broker, logger,
                            last_cycle_hour=last_cycle_hour,
                            protective_stops=args.protective_stops,
                            stop_buffer_pct=args.stop_buffer_pct,
                            workers=args.workers,
                            allocation_mgr=allocation_mgr,
                            tier_mode=args.tier_mode,
                        )

                        daemon_state["cycle_in_progress"] = None
                        last_cycle_hour[market_name] = current_hour
                        save_daemon_state(daemon_state)

            except KeyboardInterrupt:
                logger.info("Keyboard interrupt, shutting down")
                shutting_down = True
                break
            except Exception as e:
                logger.error(f"Unexpected error in main loop: {e}", exc_info=True)
                had_error = True
            finally:
                # Write app_status.json snapshot ALWAYS, even on error — app needs fresh heartbeat
                _write_app_status_snapshot_safe(
                    portfolio, daemon_state, config, last_cycle_hour, logger,
                    allocation_mgr=allocation_mgr, tier_mode=args.tier_mode,
                )

                # Sleep before next iteration (5s on error, normal interval on
                # success); skip entirely on shutdown so Ctrl+C exits promptly.
                # While startup reconciliation is unresolved and all markets are
                # closed, back off past poll_interval — no market is admitting
                # trades anyway, so hammering TWS every poll_interval is wasted.
                if not shutting_down:
                    if had_error:
                        sleep_duration = 5
                    elif not startup_reconciliation_done and _recon_fail_count > 0 and not _any_market_open:
                        step = min(_recon_fail_count - 1, len(_RECON_BACKOFF_OFF_HOURS) - 1)
                        sleep_duration = _RECON_BACKOFF_OFF_HOURS[step]
                    else:
                        sleep_duration = poll_interval
                    logger.debug(f"Sleeping {sleep_duration}s...")
                    time.sleep(sleep_duration)

    finally:
        try:
            broker.disconnect()
            logger.info("Broker disconnected")
        except Exception as e:
            logger.error(f"Error disconnecting broker: {e}")

        release_process_lock(logger)

        logger.info("="*64)
        logger.info("Live daemon stopped")
        logger.info("="*64)

    return 0


if __name__ == "__main__":
    sys.exit(main())
