"""Unit tests for the manual dashboard entry point's argv, warnings, and startup guards.

The Streamlit exec is mocked.
"""

from __future__ import annotations

import sys
from unittest import mock

import pytest

from aetherscan.dashboard_cli import _DASHBOARD_SCRIPT, build_exec_argv, main

_MOD = "aetherscan.dashboard_cli"


def test_build_exec_argv_shape():
    argv = build_exec_argv(["--db-path", "/out/db/aetherscan.db", "--tag", "final_v1"])
    # `python -m streamlit run <packaged dashboard.py>` up front — streamlit must own the process
    assert argv[:4] == [sys.executable, "-m", "streamlit", "run"]
    assert argv[4] == str(_DASHBOARD_SCRIPT)
    assert argv[4].endswith("dashboard.py")
    # everything after `--` is the caller's args, forwarded verbatim to dashboard.py's argparse
    assert argv[5:] == [
        "--server.address",
        "127.0.0.1",
        "--",
        "--db-path",
        "/out/db/aetherscan.db",
        "--tag",
        "final_v1",
    ]


@pytest.mark.parametrize("option", [["--server.address", "::1"], ["--server.address=::1"]])
def test_build_exec_argv_respects_address_before_separator(option):
    argv = build_exec_argv(["--tag", "t1", *option, "--", "--db-path", "/x/aetherscan.db"])
    assert argv[5:] == [
        "--server.address",
        "::1",
        "--",
        "--tag",
        "t1",
        "--db-path",
        "/x/aetherscan.db",
    ]


def test_build_exec_argv_forwards_address_after_separator():
    argv = build_exec_argv(["--", "--server.address=0.0.0.0"])
    assert argv[5:] == ["--server.address", "127.0.0.1", "--", "--server.address=0.0.0.0"]


@pytest.mark.parametrize(
    "option", [["--server.address"], ["--server.address="], ["--server.address", "example.org"]]
)
def test_build_exec_argv_rejects_invalid_address(option):
    with pytest.raises(SystemExit) as exc:
        build_exec_argv(option)
    assert exc.value.code == 2


def test_build_exec_argv_no_args():
    # bare `aetherscan-dashboard` — trailing `--` with nothing after it is valid for streamlit
    assert build_exec_argv([])[-1] == "--"


def test_main_execs_streamlit():
    with (
        mock.patch(f"{_MOD}.importlib.util.find_spec", return_value=object()),
        mock.patch(f"{_MOD}.os.execv") as execv,
    ):
        main(["--db-path", "/x/aetherscan.db"])
        execv.assert_called_once_with(
            sys.executable, build_exec_argv(["--db-path", "/x/aetherscan.db"])
        )


@pytest.mark.parametrize(
    ("option", "warns"),
    [
        ([], False),
        (["--server.address", "localhost"], False),
        (["--server.address=127.0.0.2"], False),
        (["--server.address", "::1"], False),
        (["--server.address=0.0.0.0"], True),
        (["--server.address", "::"], True),
    ],
)
def test_main_warns_before_exec_for_non_loopback_options(option, warns, capsys):
    def check_stderr(_executable, command):
        address = command[command.index("--server.address") + 1]
        expected = (
            f"Dashboard on {address} is unauthenticated and reachable from other hosts.\n"
            if warns
            else ""
        )
        assert capsys.readouterr().err == expected

    with (
        mock.patch(f"{_MOD}.importlib.util.find_spec", return_value=object()),
        mock.patch(f"{_MOD}.os.execv", side_effect=check_stderr) as execv,
    ):
        main(option)
        execv.assert_called_once()
    assert capsys.readouterr().err == ""


def test_main_defaults_to_sys_argv():
    with (
        mock.patch(f"{_MOD}.importlib.util.find_spec", return_value=object()),
        mock.patch(f"{_MOD}.os.execv") as execv,
        mock.patch.object(sys, "argv", ["aetherscan-dashboard", "--tag", "t1"]),
    ):
        main()
        assert execv.call_args.args[1][-2:] == ["--tag", "t1"]  # argv[0] not forwarded


def test_main_exits_when_streamlit_absent():
    # A bare install still gets the console script; it must fail fast with a hint, never exec
    with (
        mock.patch(f"{_MOD}.importlib.util.find_spec", return_value=None),
        mock.patch(f"{_MOD}.os.execv") as execv,
    ):
        with pytest.raises(SystemExit, match="streamlit is not installed"):
            main([])
        execv.assert_not_called()


def test_main_exits_when_script_missing():
    # streamlit present but the packaged dashboard.py absent → clear error, never exec
    fake_script = mock.Mock()
    fake_script.is_file.return_value = False
    with (
        mock.patch(f"{_MOD}.importlib.util.find_spec", return_value=object()),
        mock.patch(f"{_MOD}._DASHBOARD_SCRIPT", fake_script),
        mock.patch(f"{_MOD}.os.execv") as execv,
    ):
        with pytest.raises(SystemExit, match="dashboard script not found"):
            main([])
        execv.assert_not_called()
