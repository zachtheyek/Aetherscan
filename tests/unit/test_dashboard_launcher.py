"""Unit tests for aetherscan.dashboard_launcher: the pure argv builder plus the safety-critical
guard paths of launch_dashboard (the dashboard is optional observability and must never fail or
hang the pipeline). The actual Streamlit spawn is I/O and stays untested; every guard around it is
mocked here."""

from __future__ import annotations

import errno
import os
import signal
import socket
import subprocess
import sys
from unittest import mock

import pytest

from aetherscan.dashboard_launcher import (
    _install_signal_teardown,
    _port_in_use,
    _terminate,
    build_dashboard_command,
    launch_dashboard,
)


def _fake_config(enabled=True, port=8501, output_path="/out", save_tag="t1", address="127.0.0.1"):
    cfg = mock.MagicMock()
    cfg.monitor.dashboard_enabled = enabled
    cfg.monitor.dashboard_port = port
    cfg.monitor.dashboard_address = address
    cfg.output_path = output_path
    cfg.checkpoint.save_tag = save_tag
    return cfg


def test_build_dashboard_command_structure():
    cmd = build_dashboard_command(
        "/usr/bin/python",
        "/pkg/aetherscan/dashboard.py",
        "/out/db/aetherscan.db",
        "final_v1",
        "/out/plots",
        8501,
    )
    # `python -m streamlit run <script>` up front
    assert cmd[:5] == ["/usr/bin/python", "-m", "streamlit", "run", "/pkg/aetherscan/dashboard.py"]

    # streamlit's own flags precede `--`; dashboard.py's argparse args follow it
    sep = cmd.index("--")
    streamlit_flags = cmd[5:sep]
    script_args = cmd[sep + 1 :]

    assert "--server.headless" in streamlit_flags
    assert streamlit_flags[streamlit_flags.index("--server.port") + 1] == "8501"
    assert streamlit_flags[streamlit_flags.index("--server.address") + 1] == "127.0.0.1"
    assert script_args == [
        "--db-path",
        "/out/db/aetherscan.db",
        "--tag",
        "final_v1",
        "--plots-dir",
        "/out/plots",
    ]


def test_port_is_stringified():
    cmd = build_dashboard_command("py", "d.py", "db", "t", "p", 9000)
    assert "9000" in cmd and 9000 not in cmd  # streamlit needs a string port


def test_build_dashboard_command_explicit_address():
    cmd = build_dashboard_command("py", "d.py", "db", "t", "p", 9000, "::")
    assert cmd[cmd.index("--server.address") + 1] == "::"
    assert cmd.index("--server.address") < cmd.index("--")


_MOD = "aetherscan.dashboard_launcher"


@pytest.mark.parametrize(
    ("address", "family", "sockaddr"),
    [
        ("127.0.0.1", socket.AF_INET, ("127.0.0.1", 8501)),
        ("0.0.0.0", socket.AF_INET, ("0.0.0.0", 8501)),
        ("::1", socket.AF_INET6, ("::1", 8501, 0, 0)),
    ],
)
def test_port_probe_binds_configured_address(address, family, sockaddr):
    # The resolver is mocked so the test does not depend on the host having that family.
    entries = [(family, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", sockaddr)]
    with (
        mock.patch(f"{_MOD}.socket.getaddrinfo", return_value=entries),
        mock.patch(f"{_MOD}.socket.socket") as make_socket,
    ):
        assert _port_in_use(8501, address) is False
        assert make_socket.call_args.args[0] == family
        make_socket.return_value.__enter__.return_value.bind.assert_called_once_with(sockaddr)


def test_port_probe_reports_busy_ipv4_loopback():
    with mock.patch(f"{_MOD}.socket.socket") as make_socket:
        make_socket.return_value.__enter__.return_value.bind.side_effect = OSError(
            errno.EADDRINUSE, "address in use"
        )
        assert _port_in_use(8501, "127.0.0.1") is True


def test_port_probe_ipv6_socket_is_dual_stack_like_streamlit():
    """Streamlit's own binder turns IPV6_V6ONLY off; the probe must do the same."""
    entries = [(socket.AF_INET6, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("::", 8501, 0, 0))]
    with (
        mock.patch(f"{_MOD}.socket.getaddrinfo", return_value=entries),
        mock.patch(f"{_MOD}.socket.socket") as make_socket,
    ):
        assert _port_in_use(8501, "::") is False
        make_socket.return_value.__enter__.return_value.setsockopt.assert_any_call(
            socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0
        )


def test_port_probe_wildcard_ipv6_agrees_with_a_streamlit_style_bind():
    """Real sockets: with an IPv4 listener on the port, the probe for "::" must give the
    answer a dual-stack bind (what Streamlit does) gets on this host. On Linux that bind
    fails, so the probe must report the port busy."""

    def dual_stack_bind_fails(port: int) -> bool:
        # Creating the socket and setting the option are inside the try as well: a host
        # without IPv6, or one that rejects the option, skips instead of erroring.
        try:
            with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as sock:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
                sock.bind(("::", port))
        except OSError as exc:
            if exc.errno == errno.EADDRINUSE:
                return True
            pytest.skip(f"this host cannot bind the IPv6 wildcard address ({exc})")
        return False

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as held:
        held.bind(("127.0.0.1", 0))
        held.listen(1)
        port = held.getsockname()[1]
        expected = dual_stack_bind_fails(port)
        if sys.platform.startswith("linux"):
            assert expected is True
        assert _port_in_use(port, "::") is expected
        assert _port_in_use(port, "127.0.0.1") is True


def test_port_probe_reports_busy_when_getaddrinfo_fails():
    with (
        mock.patch(
            f"{_MOD}.socket.getaddrinfo",
            side_effect=socket.gaierror(socket.EAI_NONAME, "address could not be resolved"),
        ),
        mock.patch(f"{_MOD}.socket.socket") as make_socket,
    ):
        assert _port_in_use(8501, "localhost") is True
        make_socket.assert_not_called()


@pytest.mark.parametrize(
    ("ipv6_create_error", "ipv6_bind_error", "ipv4_bind_error", "busy"),
    [
        pytest.param(None, None, None, False, id="both-free"),
        pytest.param(None, None, errno.EADDRINUSE, True, id="one-busy"),
        pytest.param(errno.EAFNOSUPPORT, None, None, False, id="ipv6-socket-unsupported"),
        pytest.param(None, errno.EADDRNOTAVAIL, None, False, id="ipv6-bind-unavailable"),
        pytest.param(
            errno.EAFNOSUPPORT, None, errno.EADDRNOTAVAIL, True, id="neither-address-probed"
        ),
    ],
)
def test_port_probe_checks_localhost_entries(
    ipv6_create_error, ipv6_bind_error, ipv4_bind_error, busy
):
    ipv6_address = ("::1", 8501, 0, 0)
    ipv4_address = ("127.0.0.1", 8501)
    entries = [
        (socket.AF_INET6, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ipv6_address),
        (socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ipv4_address),
    ]
    ipv6, ipv4 = mock.MagicMock(), mock.MagicMock()
    for sock, error in ((ipv6, ipv6_bind_error), (ipv4, ipv4_bind_error)):
        if error is not None:
            sock.__enter__.return_value.bind.side_effect = OSError(error, "bind failed")
    first_socket = (
        ipv6 if ipv6_create_error is None else OSError(ipv6_create_error, "socket failed")
    )
    with (
        mock.patch(f"{_MOD}.socket.getaddrinfo", return_value=entries),
        mock.patch(f"{_MOD}.socket.socket", side_effect=[first_socket, ipv4]),
    ):
        assert _port_in_use(8501, "localhost") is busy
    if ipv6_create_error is None:
        ipv6.__enter__.return_value.bind.assert_called_once_with(ipv6_address)
    ipv4.__enter__.return_value.bind.assert_called_once_with(ipv4_address)


def test_launch_returns_none_when_config_missing():
    with mock.patch(f"{_MOD}.get_config", return_value=None):
        assert launch_dashboard() is None


def test_launch_returns_none_when_disabled():
    with mock.patch(f"{_MOD}.get_config", return_value=_fake_config(enabled=False)):
        assert launch_dashboard() is None


def test_launch_returns_none_when_script_missing():
    with (
        mock.patch(f"{_MOD}.get_config", return_value=_fake_config()),
        mock.patch(f"{_MOD}._DASHBOARD_SCRIPT") as script,
        # Truthy spec: in a streamlit-absent env the later find_spec guard also returns None,
        # which would mask a deleted is_file guard — pin the None to the guard under test.
        mock.patch(f"{_MOD}.importlib.util.find_spec", return_value=object()),
    ):
        script.is_file.return_value = False
        assert launch_dashboard() is None


def test_launch_returns_none_when_streamlit_absent():
    with (
        mock.patch(f"{_MOD}.get_config", return_value=_fake_config()),
        mock.patch(f"{_MOD}._DASHBOARD_SCRIPT") as script,
        mock.patch(f"{_MOD}.importlib.util.find_spec", return_value=None),
    ):
        script.is_file.return_value = True
        assert launch_dashboard() is None


def test_launch_returns_none_when_port_in_use(caplog):
    with (
        mock.patch(f"{_MOD}.get_config", return_value=_fake_config()),
        mock.patch(f"{_MOD}._DASHBOARD_SCRIPT") as script,
        mock.patch(f"{_MOD}.importlib.util.find_spec", return_value=object()),
        mock.patch(f"{_MOD}.get_db", return_value=None),
        mock.patch(f"{_MOD}._port_in_use", return_value=True),
        mock.patch(f"{_MOD}.subprocess.Popen") as popen,
    ):
        script.is_file.return_value = True
        assert launch_dashboard() is None
        popen.assert_not_called()  # never spawn a doomed Streamlit on a taken port
    assert len(caplog.records) == 1
    message = caplog.records[0].message
    assert "Dashboard skipped: could not bind port 8501 on 127.0.0.1." in message
    assert "--dashboard-port" in message
    assert "--dashboard-address" in message


def test_launch_returns_none_when_spawn_raises():
    # A Popen failure (OSError/ValueError) must degrade to None, never propagate to the pipeline.
    with (
        mock.patch(f"{_MOD}.get_config", return_value=_fake_config()),
        mock.patch(f"{_MOD}._DASHBOARD_SCRIPT") as script,
        mock.patch(f"{_MOD}.importlib.util.find_spec", return_value=object()),
        mock.patch(f"{_MOD}.get_db", return_value=None),
        mock.patch(f"{_MOD}._port_in_use", return_value=False),
        mock.patch(f"{_MOD}.subprocess.Popen", side_effect=OSError("boom")),
    ):
        script.is_file.return_value = True
        assert launch_dashboard() is None


@pytest.mark.parametrize(
    ("address", "warns"),
    [("localhost", False), ("127.0.0.2", False), ("::1", False), ("0.0.0.0", True), ("::", True)],
)
def test_launch_spawns_and_registers_teardown(address, warns, caplog):
    proc = mock.MagicMock()
    with (
        mock.patch(f"{_MOD}.get_config", return_value=_fake_config(port=8600, address=address)),
        mock.patch(f"{_MOD}._DASHBOARD_SCRIPT") as script,
        mock.patch(f"{_MOD}.importlib.util.find_spec", return_value=object()),
        mock.patch(f"{_MOD}.get_db", return_value=None),
        mock.patch(f"{_MOD}._port_in_use", return_value=False) as port_in_use,
        mock.patch(f"{_MOD}.subprocess.Popen", return_value=proc) as popen,
        mock.patch(f"{_MOD}.atexit.register") as atexit_reg,
        mock.patch(f"{_MOD}._install_signal_teardown") as sig_teardown,
        caplog.at_level("INFO", logger=_MOD),
    ):
        script.is_file.return_value = True
        script.__str__ = lambda self: "/pkg/aetherscan/dashboard.py"
        result = launch_dashboard()
        assert result is proc
        # detached so a filling pipe / group signal can't hang or kill the pipeline
        kwargs = popen.call_args.kwargs
        assert kwargs["stdout"] == subprocess.DEVNULL
        assert kwargs["stderr"] == subprocess.DEVNULL
        assert kwargs["stdin"] == subprocess.DEVNULL
        assert kwargs["start_new_session"] is True
        atexit_reg.assert_called_once_with(_terminate, proc)
        sig_teardown.assert_called_once_with(proc)
        port_in_use.assert_called_once_with(8600, address)
        cmd = popen.call_args.args[0]
        assert cmd[cmd.index("--server.address") + 1] == address
    assert any(address in r.message and "8600" in r.message for r in caplog.records)
    warnings = [r.message for r in caplog.records if r.levelname == "WARNING"]
    if warns:
        assert len(warnings) == 1
        assert "unauthenticated" in warnings[0]
        assert "reachable from other hosts" in warnings[0]
    else:
        assert not warnings


def test_signal_teardown_restores_sig_ign_disposition():
    # A prior SIG_IGN disposition must be restored as SIG_IGN, not collapsed to SIG_DFL —
    # the handler's re-delivery would otherwise terminate a process that was ignoring the
    # signal (latent: the real pipeline always installs a callable handler first).
    proc = mock.MagicMock()
    proc.poll.return_value = 0  # already exited -> _terminate is a no-op
    originals = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        _install_signal_teardown(proc)
        handler = signal.getsignal(signal.SIGTERM)
        assert callable(handler)
        with mock.patch(f"{_MOD}.os.kill") as kill:
            handler(signal.SIGTERM, None)
            kill.assert_called_once_with(os.getpid(), signal.SIGTERM)
        assert signal.getsignal(signal.SIGTERM) == signal.SIG_IGN
    finally:
        for sig, prev in originals.items():
            signal.signal(sig, prev)


def test_terminate_noop_when_already_dead():
    proc = mock.MagicMock()
    proc.poll.return_value = 0  # already exited
    with mock.patch(f"{_MOD}.os.killpg") as killpg:
        _terminate(proc)
        killpg.assert_not_called()


def test_terminate_escalates_to_sigkill_on_timeout():
    proc = mock.MagicMock()
    proc.poll.return_value = None  # still running
    proc.wait.side_effect = subprocess.TimeoutExpired(cmd="x", timeout=5)
    with (
        mock.patch(f"{_MOD}.os.getpgid", return_value=4321),
        mock.patch(f"{_MOD}.os.killpg") as killpg,
    ):
        _terminate(proc)
        sigs = [c.args[1] for c in killpg.call_args_list]
        assert sigs == [signal.SIGTERM, signal.SIGKILL]  # graceful then forced, whole group
