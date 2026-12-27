"""Declared dependency ranges must cover the environment the suite is running in (#483).

The release container (NGC base), the conda environment and CI each install the packages the
NGC base provides from a different place. pyproject.toml's ranges are the contract that covers
all three, so this file checks the running environment against them, checks that CI installs
inside them, and reads a Bitshuffle-compressed dataset with the installed h5py and hdf5plugin.
"""

from __future__ import annotations

import ast
import shlex
from contextlib import suppress
from importlib import metadata
from pathlib import Path

import numpy as np
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CI_PACKAGES = ("h5py", "hdf5plugin", "pandas", "psutil", "pytest")


def _line_parse_requirements(text: str) -> list[str]:
    groups = (
        ("[project]", "dependencies"),
        ("[project.optional-dependencies]", "dashboard"),
        ("[project.optional-dependencies]", "dev"),
    )
    parsed = {}
    section = ""
    lines = iter(text.splitlines())
    for raw_line in lines:
        line = raw_line.strip()
        if line.startswith("["):
            section = line
        key, _, value = line.partition("=")
        group = (section, key.strip())
        if group in groups:
            array = [value.strip()]
            while not array[-1].partition("#")[0].rstrip().endswith("]"):
                array.append(next(lines))
            parsed[group] = ast.literal_eval("\n".join(array))
    return [requirement for group in groups for requirement in parsed[group]]


def _declared_requirements() -> list[str]:
    path = _REPO_ROOT / "pyproject.toml"
    try:
        import tomllib  # noqa: PLC0415 — stdlib on 3.11+
    except ModuleNotFoundError:
        return _line_parse_requirements(path.read_text(encoding="utf-8"))

    with path.open("rb") as f:
        project = tomllib.load(f)["project"]
    extras = project["optional-dependencies"]
    return [*project["dependencies"], *extras["dashboard"], *extras["dev"]]


def _out_of_range(requirements: list[Requirement], installed: dict[str, str]) -> list[str]:
    offenders = []
    for requirement in requirements:
        name = canonicalize_name(requirement.name)
        if name == "tensorflow" and name not in installed:
            name = "tensorflow-cpu"
        version = installed.get(name)
        if version is not None and not requirement.specifier.contains(version):
            offenders.append(f"{requirement} (installed {name}=={version})")
    return offenders


def test_installed_versions_satisfy_declared_ranges():
    requirements = [Requirement(raw) for raw in _declared_requirements()]
    installed = {}
    for name in {"tensorflow-cpu", *(canonicalize_name(req.name) for req in requirements)}:
        with suppress(metadata.PackageNotFoundError):
            installed[name] = metadata.version(name)

    offenders = _out_of_range(requirements, installed)
    assert not offenders, "Installed distributions outside pyproject.toml ranges:\n" + "\n".join(
        offenders
    )


def test_range_checker_with_synthetic_versions():
    requirements = [
        Requirement(raw)
        for raw in (
            "h5py>=3.10,<3.12",
            "psutil>=6.0,<6.2",
            "pandas>=2.2,<2.4",
            "pytest>=9.0.3,<9.2",
            "tensorflow[and-cuda]==2.17.*",
        )
    ]
    installed = {
        "h5py": "3.10.0",
        "psutil": "6.2.0",
        "pandas": "2.1.4",
        "tensorflow-cpu": "2.17.1",
    }
    expected = [
        "psutil<6.2,>=6.0 (installed psutil==6.2.0)",
        "pandas<2.4,>=2.2 (installed pandas==2.1.4)",
    ]
    assert _out_of_range(requirements, installed) == expected
    installed["tensorflow-cpu"] = "2.18.0"
    assert _out_of_range(requirements, installed) == [
        *expected,
        "tensorflow[and-cuda]==2.17.* (installed tensorflow-cpu==2.18.0)",
    ]
    installed["tensorflow"] = "2.17.0+nv25.2"
    assert _out_of_range(requirements, installed) == expected


def test_ci_install_ranges_match_pyproject():
    workflow = (_REPO_ROOT / ".github/workflows/tests.yml").read_text(encoding="utf-8")
    install_lines = [
        line.strip()
        for line in workflow.splitlines()
        if line.lstrip().startswith("pip install ") and "-r requirements-container.txt" in line
    ]
    assert len(install_lines) == 1, f"Expected one CI dependency install line, got {install_lines}"
    arguments = shlex.split(install_lines[0])[2:]
    requirements_file = arguments.index("-r")
    del arguments[requirements_file : requirements_file + 2]
    ci = {Requirement(raw).name: raw for raw in arguments}
    declared = {Requirement(raw).name: raw for raw in _declared_requirements()}

    differences = [
        f"{name}: CI {ci.get(name, '<missing>')!r}, pyproject.toml {declared.get(name, '<missing>')!r}"
        for name in _CI_PACKAGES
        if name not in declared or ci.get(name) != declared[name]
    ]
    assert not differences, "CI dependency ranges differ from pyproject.toml:\n" + "\n".join(
        differences
    )


def test_bitshuffle_observation_round_trip(make_h5_observation):
    import h5py  # noqa: PLC0415
    import hdf5plugin  # noqa: PLC0415

    shape = {"n_chans": 256, "time_bins": 1}
    codec = hdf5plugin.Bitshuffle()
    plain = make_h5_observation("plain.h5", **shape)
    compressed = make_h5_observation(
        "bitshuffle.h5", **shape, chunks=(1, 1, 256), compression=codec
    )

    with h5py.File(plain, "r") as source, h5py.File(compressed, "r") as encoded:
        dataset = encoded["data"]
        assert dataset.id.get_create_plist().get_filter(0)[0] == codec.filter_id
        filter_mask, _ = dataset.id.read_direct_chunk((0, 0, 0))
        assert filter_mask == 0, "HDF5 skipped the Bitshuffle filter"
        np.testing.assert_array_equal(dataset[:], source["data"][:])
