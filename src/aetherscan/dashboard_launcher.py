"""
Auto-launch the live monitoring dashboard (aetherscan/dashboard.py) alongside a train/inference run.

main.py calls launch_dashboard() once at startup (after the DB is initialized). It spawns a
headless Streamlit server as a detached subprocess pointed at this run's DB + tag, logs the
SSH-forward instructions, and registers the detached group with the pipeline's ResourceManager
for normal and forced teardown. Standalone callers use atexit and signal forwarding.
Fully guarded: a missing streamlit, a
missing dashboard.py, a port already in use, or any spawn failure degrades to a warning — the
dashboard is optional observability and must never fail the pipeline. Opt out with --no-dashboard
(config.monitor.dashboard_enabled = False).
"""

from __future__ import annotations

import atexit
import contextlib
import errno
import importlib.util
import logging
import os
import signal
import socket
import subprocess
import sys
from functools import partial
from ipaddress import ip_address
from pathlib import Path

from aetherscan.config import MonitorConfig, get_config
from aetherscan.db import get_db
from aetherscan.manager.manager import ResourceManager, block_shutdown_retry_for_children

logger = logging.getLogger(__name__)

# dashboard.py ships alongside this module inside the package, so it resolves identically for a
# source checkout, the container, and a pip install (streamlit runs it by file path).
_DASHBOARD_SCRIPT = Path(__file__).resolve().parent / "dashboard.py"


def build_dashboard_command(
    python_exe: str,
    dashboard_script: str,
    db_path: str,
    tag: str,
    plots_dir: str,
    port: int,
    address: str = MonitorConfig.dashboard_address,
) -> list[str]:
    """Construct the `python -m streamlit run ...` argv. Streamlit's own flags precede `--`;
    everything after `--` is forwarded to dashboard.py's argparse. Pure/testable."""
    return [
        python_exe,
        "-m",
        "streamlit",
        "run",
        dashboard_script,
        "--server.port",
        str(port),
        "--server.address",
        address,
        "--server.headless",
        "true",
        "--browser.gatherUsageStats",
        "false",
        "--",
        "--db-path",
        db_path,
        "--tag",
        tag,
        "--plots-dir",
        plots_dir,
    ]


def _port_in_use(port: int, address: str) -> bool:
    """Report a busy port or the absence of any successful bind probe.

    Best effort: another process can take the port between this probe and Streamlit's own
    bind, so a False result is not a guarantee, and the caller only ever skips the launch
    with a warning. The probe sets the socket options Streamlit's binder sets
    (SO_REUSEADDR on, IPV6_V6ONLY off) so both see the same conflicts.
    """
    try:
        entries = socket.getaddrinfo(
            address, port, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE
        )
    except OSError:
        return True

    probed = False
    for family, kind, proto, _, sockaddr in entries:
        try:
            with socket.socket(family, kind, proto) as sock:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                if family == socket.AF_INET6:
                    # Streamlit (1.59, the pinned release) binds one socket itself and turns
                    # IPV6_V6ONLY off, so "::" also claims the IPv4 port and fails when an
                    # IPv4 listener (another run's default dashboard) holds it. Probe the
                    # same way, or that conflict would go unseen (#465 review).
                    sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
                sock.bind(sockaddr)
        except OSError as exc:
            if exc.errno == errno.EADDRINUSE:
                return True
        else:
            probed = True
    return not probed


def _terminate(proc: subprocess.Popen, *, pgid: int | None = None) -> None:
    """Stop Streamlit and its group, including managed group members left by an exited leader."""
    if pgid is None and proc.poll() is not None:
        return

    def _signal_group(sig: int) -> None:
        try:
            os.killpg(pgid if pgid is not None else os.getpgid(proc.pid), sig)
        except (ProcessLookupError, PermissionError, OSError):
            # group already gone, or getpgid raced the exit — fall back to the direct child
            with contextlib.suppress(Exception):
                proc.send_signal(sig)

    try:
        _signal_group(signal.SIGTERM)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            _signal_group(signal.SIGKILL)
        else:
            if pgid is not None:
                # A member that ignored TERM can outlive the group leader.
                with contextlib.suppress(OSError):
                    os.killpg(pgid, signal.SIGKILL)
    except Exception:
        pass


def _install_signal_teardown(proc: subprocess.Popen) -> None:
    """Reap the standalone dashboard on SIGTERM/SIGINT — atexit hooks do not run on signal exit, and
    the new-session detachment means a process-group signal to the pipeline never reaches the
    dashboard. Each handler tears down the dashboard, restores the previous disposition, and
    re-raises the signal so the pipeline's own shutdown proceeds exactly as before (no logging in
    the handler — that can deadlock). Signal handlers can only be installed from the main thread."""
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            prev = signal.getsignal(sig)
        except (ValueError, OSError):
            continue  # not the main thread / unsupported — atexit still covers graceful exits

        def _handler(signum, frame, _prev=prev):
            _terminate(proc)
            # Restore callables AND SIG_IGN as-is (collapsing SIG_IGN to SIG_DFL would let the
            # re-delivery below kill a process that was ignoring the signal); anything else
            # (SIG_DFL, None from a non-Python handler) falls back to SIG_DFL.
            restore = _prev if callable(_prev) or _prev == signal.SIG_IGN else signal.SIG_DFL
            signal.signal(signum, restore)
            os.kill(os.getpid(), signum)  # re-deliver so the pipeline shuts down as it would have

        with contextlib.suppress(ValueError, OSError):
            signal.signal(sig, _handler)


def launch_dashboard(manager: ResourceManager | None = None) -> subprocess.Popen | None:
    """Spawn Streamlit and register its group with the manager when supplied."""
    config = get_config()
    if config is None or not config.monitor.dashboard_enabled:
        return None

    if not _DASHBOARD_SCRIPT.is_file():
        logger.warning(f"Dashboard not launched: {_DASHBOARD_SCRIPT} not found")
        return None

    if importlib.util.find_spec("streamlit") is None:
        logger.warning(
            "Dashboard skipped: streamlit not installed. Install the extra "
            "(pip install 'aetherscan[dashboard]'), rebuild the NGC container (.sif) / conda env "
            "after the streamlit/plotly deps landed, or run with --no-dashboard."
        )
        return None

    db = get_db()
    db_path = (
        db.db_path if db is not None else os.path.join(config.output_path, "db", "aetherscan.db")
    )
    tag = config.checkpoint.save_tag
    plots_dir = os.path.join(config.output_path, "plots")
    port = config.monitor.dashboard_port
    address = config.monitor.dashboard_address

    if _port_in_use(port, address):
        # Address resolution failed, the port is in use, or none of the resolved addresses
        # could be bound. Skip Streamlit and the SSH-forward instructions, since a tunnel
        # could reach a different run's dashboard when the port is already in use.
        logger.warning(
            f"Dashboard skipped: could not bind port {port} on {address}. "
            "Free the port, choose another with --dashboard-port, or change the bind address "
            "with --dashboard-address."
        )
        return None

    cmd = build_dashboard_command(
        sys.executable, str(_DASHBOARD_SCRIPT), db_path, tag, plots_dir, port, address
    )

    try:
        # A separate process group lets teardown target the whole dashboard without
        # signaling the pipeline's own foreground group.
        with block_shutdown_retry_for_children():
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
    except (OSError, ValueError) as e:
        logger.warning(f"Dashboard failed to launch (is streamlit installed?): {e}")
        return None

    if manager is None:
        atexit.register(_terminate, proc)
        _install_signal_teardown(proc)
    else:
        manager.set_dashboard_cleanup(partial(_terminate, proc, pgid=proc.pid), pgid=proc.pid)
    bind_host = f"[{address}]" if ":" in address else address
    logger.info(f"Live dashboard for '{tag}' listening on {bind_host}:{port}")
    if address == "localhost" or ip_address(address).is_loopback:
        target = "localhost" if address == "127.0.0.1" else bind_host
        host = socket.gethostname()
        logger.info(
            f"Reach the dashboard with ssh -L {port}:{target}:{port} {host} "
            f"then open http://localhost:{port}"
        )
    else:
        logger.warning(
            f"Dashboard on {bind_host}:{port} is unauthenticated and reachable from other hosts."
        )
    return proc
