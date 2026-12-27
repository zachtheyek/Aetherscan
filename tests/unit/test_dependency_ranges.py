"""Declared dependency ranges must cover the environment the suite is running in (#483).

Check the build and conda pins, the CI runtime matrix, and the versions installed where the
suite runs. Exercise the installed HDF5 stack with a Bitshuffle round trip. Hold the lint
tooling's two coupled ruff pins together (#516).
"""

from __future__ import annotations

import ast
import os
import re
import shlex
from collections.abc import Iterable
from contextlib import suppress
from importlib import metadata
from pathlib import Path

import numpy as np
import pytest
import yaml
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion, Version

_REPO_ROOT = Path(__file__).resolve().parents[2]
_GROUPS = ("dependencies", "dashboard", "dev")
# What the pinned NGC base supplies, so requirements-container.txt needn't pin it. The CI
# 3.12 job stands in for the three the suite actually checks versions of; TensorFlow and
# tf_keras come from the base too but CI substitutes tensorflow-cpu (see tests.yml).
# Nothing in the repository records the base image's manifest, so this list is the record:
# check it against the image when the base digest changes.
_CI_BASE_PACKAGES = {"h5py", "pandas", "psutil"}
_IMAGE_BASE_PROVIDED = _CI_BASE_PACKAGES | {"tensorflow", "tf-keras"}


def _line_parse_requirements(text: str) -> dict[str, list[str]]:
    sections = {
        "[project]": ("dependencies",),
        "[project.optional-dependencies]": ("dashboard", "dev"),
    }
    parsed = {}
    section = ""
    lines = iter(text.splitlines())
    for raw_line in lines:
        line = raw_line.strip()
        if line.startswith("["):
            section = line
        key, _, value = line.partition("=")
        group = key.strip()
        if group in sections.get(section, ()):
            array = [value.strip()]
            while not array[-1].partition("#")[0].rstrip().endswith("]"):
                array.append(next(lines))
            parsed[group] = ast.literal_eval("\n".join(array))
    return parsed


def _dependency_groups() -> dict[str, list[str]]:
    path = _REPO_ROOT / "pyproject.toml"
    try:
        import tomllib  # noqa: PLC0415 — stdlib on 3.11+
    except ModuleNotFoundError:
        groups = _line_parse_requirements(path.read_text(encoding="utf-8"))
    else:
        with path.open("rb") as f:
            project = tomllib.load(f).get("project", {})
        groups = dict(project.get("optional-dependencies", {}))
        if "dependencies" in project:
            groups["dependencies"] = project["dependencies"]

    missing = set(_GROUPS) - groups.keys()
    assert not missing, f"Missing dependency groups in pyproject.toml: {', '.join(sorted(missing))}"
    return groups


def _declared_requirements() -> list[str]:
    groups = _dependency_groups()
    return [requirement for group in _GROUPS for requirement in groups[group]]


def _runtime_requirements() -> list[str]:
    """What the pipeline imports and what runs this suite: core, dashboard, and pytest.

    The rest of the dev extra (ruff, pre-commit) is tooling the pipeline never imports. Its
    versions are tied to the pre-commit configuration, not to a runtime, and a contributor's
    environment may carry others without anything here being wrong.
    """
    groups = _dependency_groups()
    pytest_pins = [
        raw for raw in groups["dev"] if canonicalize_name(Requirement(raw).name) == "pytest"
    ]
    assert len(pytest_pins) == 1, f"Expected one pytest requirement in the dev extra: {pytest_pins}"
    return [*groups["dependencies"], *groups["dashboard"], *pytest_pins]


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
    requirements = [Requirement(raw) for raw in _runtime_requirements()]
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


def _specs(requirements: Iterable[Requirement]) -> dict[str, SpecifierSet]:
    return {canonicalize_name(req.name): req.specifier for req in requirements}


def _bounds(specifiers: SpecifierSet) -> tuple[Version | None, Version | None]:
    lower = []
    upper = []
    for spec in specifiers:
        if spec.operator == ">=":
            lower.append(Version(spec.version))
        elif spec.operator == "<":
            upper.append(Version(spec.version))
        elif spec.operator == "==" and re.fullmatch(r"\d+\.\d+\.\*", spec.version):
            major, minor, _ = spec.version.split(".")
            lower.append(Version(f"{major}.{minor}"))
            upper.append(Version(f"{major}.{int(minor) + 1}"))
        else:
            raise AssertionError(f"Unsupported dependency specifier {spec!s} in {specifiers!s}")
    return max(lower, default=None), min(upper, default=None)


def _is_contained(pin: SpecifierSet, declared: SpecifierSet) -> bool:
    lower, upper = _bounds(pin)
    declared_lower, declared_upper = _bounds(declared)
    return (declared_lower is None or (lower is not None and lower >= declared_lower)) and (
        declared_upper is None or (upper is not None and upper <= declared_upper)
    )


@pytest.mark.parametrize(
    ("pin", "declared", "expected"),
    [
        (">=3.11,<3.12", ">=3.10,<3.13", True),
        (">=3.9,<3.12", ">=3.10,<3.13", False),
        (">=3.11,<3.14", ">=3.10,<3.13", False),
        (">=3.11", ">=3.10,<3.13", False),
        ("<3.12", ">=3.10,<3.13", False),
        ("==3.11.*", ">=3.10,<3.12", True),
        ("==3.12.*", ">=3.10,<3.12", False),
    ],
)
def test_specifier_containment(pin, declared, expected):
    assert _is_contained(SpecifierSet(pin), SpecifierSet(declared)) is expected


def test_specifier_bounds_reject_unsupported_operator():
    with pytest.raises(AssertionError, match="Unsupported dependency specifier ~=3.11"):
        _bounds(SpecifierSet("~=3.11"))


def _ci_job() -> dict:
    workflow = yaml.safe_load(
        (_REPO_ROOT / ".github/workflows/tests.yml").read_text(encoding="utf-8")
    )
    return workflow["jobs"]["tests"]


def _ci_matrix() -> dict[str, list[Requirement]]:
    entries = _ci_job()["strategy"]["matrix"]["include"]
    versions = [row["python-version"] for row in entries]
    assert sorted(versions) == ["3.10", "3.11", "3.12"], (
        f"Unexpected CI matrix versions: {versions}"
    )
    return {
        row["python-version"]: list(map(Requirement, shlex.split(row["runtime-pins"])))
        for row in entries
    }


def _conda_requirements() -> list[Requirement]:
    environment = yaml.safe_load((_REPO_ROOT / "environment.yml").read_text(encoding="utf-8"))
    requirements = []
    for entry in environment["dependencies"]:
        if isinstance(entry, str):
            requirements.append(Requirement(re.sub(r"^([\w.-]+)=(?!=)", r"\1==", entry)))
        else:
            requirements.extend(map(Requirement, entry["pip"]))
    return requirements


def _container_requirements() -> list[Requirement]:
    text = (_REPO_ROOT / "requirements-container.txt").read_text(encoding="utf-8")
    lines = [line.partition("#")[0].strip() for line in text.splitlines()]
    return [Requirement(line) for line in lines if line]


def test_ci_installs_inside_declared_ranges():
    install = next(
        step["run"] for step in _ci_job()["steps"] if step.get("name") == "Install dependencies"
    )
    install_lines = [
        line for line in install.splitlines() if "-r requirements-container.txt" in line
    ]
    assert len(install_lines) == 1, f"Expected one CI dependency install line, got {install_lines}"
    matrix_ref = "${{ matrix.runtime-pins }}"
    assert matrix_ref in install_lines[0], "CI dependency install must use matrix.runtime-pins"
    arguments = shlex.split(install_lines[0].replace(matrix_ref, ""))[2:]
    requirements_file = arguments.index("-r")
    del arguments[requirements_file : requirements_file + 2]
    matrix = _ci_matrix()
    install_requirements = {"CI install line": list(map(Requirement, arguments)), **matrix}
    unversioned = [
        f"{location}: {req.name}"
        for location, requirements in install_requirements.items()
        for req in requirements
        if not req.specifier
    ]
    assert not unversioned, "CI installs requirements without a version specifier:\n" + "\n".join(
        unversioned
    )

    # Containment is checked for the matrix only. The two requirements of the install line
    # itself are covered on every job by test_installed_versions_satisfy_declared_ranges:
    # tensorflow-cpu through that test's alias for the declared TensorFlow range (pyproject.toml
    # does not declare it under that name), tf_keras directly (it is a declared dependency).
    declared = _specs(map(Requirement, _declared_requirements()))
    offenders = []
    for version, requirements in matrix.items():
        for req in requirements:
            expected = declared.get(canonicalize_name(req.name))
            if expected is None or not _is_contained(req.specifier, expected):
                offenders.append(f"Python {version}: {req} vs pyproject.toml {expected}")
    assert not offenders, "CI matrix requirements outside declared ranges:\n" + "\n".join(offenders)


def _assert_ci_specs_match(version: str, expected: dict[str, SpecifierSet], source: str):
    actual = _specs(_ci_matrix()[version])
    required = _CI_BASE_PACKAGES | ({"pytest"} if version == "3.10" else set())
    differences = [
        f"{name}: CI {actual.get(name)} vs {source} {expected.get(name)}"
        for name in sorted(actual.keys() | required)
        if name not in actual or actual[name] != expected.get(name)
    ]
    assert not differences, f"Python {version} install ranges differ:\n" + "\n".join(differences)


def test_ci_conda_job_matches_environment_yml():
    _assert_ci_specs_match("3.10", _specs(_conda_requirements()), "environment.yml")


def test_ci_range_job_matches_declared_ranges():
    _assert_ci_specs_match(
        "3.11", _specs(map(Requirement, _declared_requirements())), "pyproject.toml"
    )


def test_ci_container_job_matches_the_container():
    try:
        label = Version(metadata.version("tensorflow")).local or ""
    except (metadata.PackageNotFoundError, InvalidVersion):
        label = ""
    if "nv" not in label:
        # On a CI runner or a laptop this check has nothing to compare with. Inside a
        # container it must not go quiet: a new base image that this test cannot recognise
        # would leave the 3.12 job's pins tied to nothing.
        container = os.environ.get("APPTAINER_CONTAINER") or os.environ.get("SINGULARITY_CONTAINER")
        assert not container, (
            f"Running inside the container {container}, but its TensorFlow ({label or 'none'}) "
            "is not recognisable as the NGC build. Teach this test to recognise the new base "
            "image and bring the 3.12 CI job's pins in line with it."
        )
        pytest.skip("Not the NGC release container (no 'nv' TensorFlow version label)")

    specs = _specs(_ci_matrix()["3.12"])
    missing = _CI_BASE_PACKAGES - specs.keys()
    assert not missing, f"Python 3.12 entry is missing packages: {', '.join(sorted(missing))}"
    offenders = []
    for name in sorted(_CI_BASE_PACKAGES):
        try:
            version = metadata.version(name)
        except metadata.PackageNotFoundError:
            offenders.append(f"{name}: CI {specs[name]} vs NGC distribution missing")
        else:
            if not specs[name].contains(version):
                offenders.append(f"{name}: CI {specs[name]} vs NGC installed {version}")
    assert not offenders, "Python 3.12 install ranges differ from NGC:\n" + "\n".join(offenders)


def test_manifest_pins_are_inside_declared_ranges():
    declared = _specs(map(Requirement, _declared_requirements()))
    offenders = []
    for filename, requirements in (
        ("environment.yml", _conda_requirements()),
        ("requirements-container.txt", _container_requirements()),
    ):
        for req in requirements:
            name = canonicalize_name(req.name)
            if name in declared and not _is_contained(req.specifier, declared[name]):
                offenders.append(
                    f"{filename}: {name} {req.specifier or '<unversioned>'} vs pyproject.toml {declared[name]}"
                )
    assert not offenders, "Manifest pins outside declared ranges:\n" + "\n".join(offenders)


def test_image_build_pins_everything_it_installs():
    groups = _dependency_groups()
    image_requirements = [*groups["dependencies"], *groups["dashboard"]]
    expected = _specs(map(Requirement, image_requirements)).keys() | {"pytest"}
    pinned = {name for name, spec in _specs(_container_requirements()).items() if spec}
    missing = expected - pinned - _IMAGE_BASE_PROVIDED
    assert not missing, (
        f"Image build is missing requirements-container.txt pins: {', '.join(sorted(missing))}"
    )


def test_ruff_hook_and_dev_extra_pin_the_same_version():
    # The lint gate (the pre-commit hook) and a contributor's own ruff (the dev extra) are held
    # together by convention; bumping one alone makes them disagree about what passes (#516).
    # The extra declares a range (`>=floor,<ceiling`), which is the form _bounds reads.
    config = yaml.safe_load((_REPO_ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8"))
    revs = [
        repo["rev"]
        for repo in config["repos"]
        if repo["repo"].endswith("/astral-sh/ruff-pre-commit")
    ]
    assert len(revs) == 1, f"Expected one ruff-pre-commit entry: {revs}"
    hook = Version(revs[0].removeprefix("v"))

    pins = [
        Requirement(raw)
        for raw in _dependency_groups()["dev"]
        if canonicalize_name(Requirement(raw).name) == "ruff"
    ]
    assert len(pins) == 1, f"Expected one ruff requirement in the dev extra: {pins}"
    declared = pins[0].specifier
    floor, _ = _bounds(declared)

    assert declared.contains(hook) and floor == hook, (
        f".pre-commit-config.yaml pins ruff {hook} and pyproject.toml's dev extra declares "
        f"ruff{declared}: the hook's version must be the extra's lower bound"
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
