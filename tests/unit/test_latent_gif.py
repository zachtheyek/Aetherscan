"""Unit tests for aetherscan.latent_gif (#278): the process-parallel GIF frame renderer must
be byte-identical across worker counts, and the batched-transform helper must preserve
per-snapshot splits. TF-free by design — the module mirrors shap_parallel's isolation."""

from __future__ import annotations

import ast
import logging
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import joblib
import numpy as np
import pytest

from aetherscan import latent_gif
from aetherscan.latent_gif import (
    UMAP_MIN_FIT_POOL,
    FrameCategory,
    batched_umap_transform,
    categories_for_mode,
    render_latent_gif_frames,
    run_umap_gif_sweep,
    stratified_fit_indices,
    umap_fit_pool_skip_message,
)
from aetherscan.seeding import STREAM_UMAP


@pytest.fixture(scope="module")
def plot_latent_space_gif_node():
    path = Path(__file__).resolve().parents[2] / "src/aetherscan/train.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found = next(
        (
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "plot_latent_space_gif"
        ),
        None,
    )
    assert found is not None, "train.py no longer defines plot_latent_space_gif"
    return found


@pytest.fixture(scope="module")
def build_stratified_fit_pool_node(plot_latent_space_gif_node):
    found = next(
        (
            node
            for node in plot_latent_space_gif_node.body
            if isinstance(node, ast.FunctionDef) and node.name == "_build_stratified_fit_pool"
        ),
        None,
    )
    assert found is not None, "plot_latent_space_gif no longer nests _build_stratified_fit_pool"
    return found


def test_stratified_fit_indices_match_previous_sampler():
    strata = np.array(list("cbcacbcbccbb"))
    cap = 9
    reference_rng = np.random.default_rng(17)
    unique_classes = np.unique(strata)
    per_class = cap // len(unique_classes)
    expected = []
    for cls in unique_classes:
        cls_idx = np.nonzero(strata == cls)[0]
        n_take = min(per_class, len(cls_idx))
        expected.append(reference_rng.choice(cls_idx, size=n_take, replace=False))
    rng = np.random.default_rng(17)

    np.testing.assert_array_equal(
        stratified_fit_indices(strata, cap, rng), np.concatenate(expected)
    )
    assert rng.bit_generator.state == reference_rng.bit_generator.state


def _run_fit_pool_sampler(node, strata, cap, level, rows=None):
    # Execute the production sampler in isolation without importing train.
    derive_rng = Mock(side_effect=lambda seed, *_: np.random.default_rng(seed))
    namespace = {
        "np": np,
        "stratified_fit_indices": stratified_fit_indices,
        "logger": logging.getLogger(__name__),
        "umap_fit_max": cap,
        "derive_rng": derive_rng,
        "STREAM_UMAP": STREAM_UMAP,
        "self": SimpleNamespace(config=SimpleNamespace(reproducibility=SimpleNamespace(seed=17))),
    }
    sampler = ast.Module(body=[node], type_ignores=[])
    exec(compile(sampler, "train.py", "exec"), namespace)
    coords = np.arange(len(strata) if rows is None else rows).reshape(-1, 1)
    return namespace[node.name]([coords], [strata], level), derive_rng


def test_fit_pool_sampler_with_no_strata_returns_an_empty_pool(build_stratified_fit_pool_node):
    # Labels that do not match the pooled latents: five rows, no label. The sampler must hand
    # back an empty pool for the size check to skip, not raise on an empty count.
    fit_pool, _ = _run_fit_pool_sampler(
        build_stratified_fit_pool_node, np.array([], dtype="U"), 2, "obs-level", rows=5
    )
    assert fit_pool.shape == (0, 1)
    message = umap_fit_pool_skip_message(len(fit_pool), "obs-level", available=5)
    assert message is not None and "has 0 latents" in message


@pytest.mark.parametrize(("level", "subkey"), [("obs-level", 10), ("cadence-level", 11)])
def test_fit_pool_sampler_preserves_ordinary_logs_and_subkeys(
    level, subkey, caplog, build_stratified_fit_pool_node
):
    strata = np.array(list("cbcacbcbccbb"))
    with caplog.at_level(logging.INFO, logger=__name__):
        _, derive_rng = _run_fit_pool_sampler(build_stratified_fit_pool_node, strata, 9, level)

    derive_rng.assert_called_once_with(17, STREAM_UMAP, subkey)
    assert [(record.levelname, record.getMessage()) for record in caplog.records] == [
        ("INFO", f"Pooled 12 {level} latent vectors from 1 snapshots for UMAP fitting"),
        ("WARNING", f"Only 1 {level} latents for a (requested 3), using all available"),
        (
            "INFO",
            f"Stratified subsampled 7 / 12 {level} latent vectors for UMAP fit "
            "(3 classes, ~3 per class)",
        ),
    ]


@pytest.mark.parametrize("cap", range(1, 9))
def test_stratified_fit_indices_take_one_per_stratum_when_cap_is_too_low(
    cap, caplog, build_stratified_fit_pool_node
):
    classes = np.array(list("abcdefgh"))
    strata = np.tile(classes, 3)
    indices = stratified_fit_indices(strata, cap, np.random.default_rng(17))
    np.testing.assert_array_equal(strata[indices], classes)

    fit_pool, derive_rng = _run_fit_pool_sampler(
        build_stratified_fit_pool_node, strata, cap, "obs-level"
    )
    derive_rng.assert_called_once_with(17, STREAM_UMAP, 10)
    np.testing.assert_array_equal(fit_pool[:, 0], indices)
    warnings = [
        record.getMessage() for record in caplog.records if record.levelno == logging.WARNING
    ]
    # A cap equal to the number of strata is not below it: one each, and no warning.
    assert warnings == [
        f"--latent-viz-umap-fit-max-samples={cap} is below the "
        "8 obs-level strata present. Taking one latent per stratum."
    ] * (cap < 8)


@pytest.mark.parametrize("size", range(6))
def test_umap_fit_pool_skip_message(size):
    message = umap_fit_pool_skip_message(size, "cadence-level", available=size)
    if size >= UMAP_MIN_FIT_POOL:
        assert message is None
        return
    assert message is not None
    noun = "latent" if size == 1 else "latents"
    assert f"cadence-level UMAP fit pool has {size} {noun} and needs" in message
    assert f"at least {UMAP_MIN_FIT_POOL}" in message
    assert "--latent-viz-umap-fit-max-samples" not in message
    assert "more latent snapshots" in message
    assert "more epochs or a smaller --latent-viz-step-interval" in message
    assert "--latent-viz-num-cadences-per-type" in message


def test_umap_minimum_fit_pool_is_four():
    # The measured floor (see the constant's comment); the documents say four as well.
    assert UMAP_MIN_FIT_POOL == 4


def test_umap_fit_pool_skip_message_suggests_cap_when_enough_latents_are_available():
    message = umap_fit_pool_skip_message(3, "obs-level", available=4)
    assert message is not None
    assert (
        "Raise --latent-viz-umap-fit-max-samples (4 latents were available before sampling)."
        in message
    )
    # Three strata and a cap of 4 or 5 still give one latent each, a pool of three.
    assert message.endswith(
        "The sampler divides the cap across the strata, so a small raise may not be enough."
    )
    assert "snapshots" not in message and "cadences-per-type" not in message


def test_train_calls_fit_pool_helpers(plot_latent_space_gif_node, build_stratified_fit_pool_node):
    assert any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "stratified_fit_indices"
        for node in ast.walk(build_stratified_fit_pool_node)
    )
    assert any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "umap_fit_pool_skip_message"
        for node in ast.walk(plot_latent_space_gif_node)
    )


_CATEGORIES = [
    FrameCategory("false_no_signal", "ON", "#1565C0", "^", "No Signal (ON)"),
    FrameCategory("false_no_signal", "OFF", "#64B5F6", "x", "No Signal (OFF)"),
    FrameCategory("true_only_eti", "ON", "#2E7D32", "^", "ETI Only (ON)"),
    FrameCategory("true_only_eti", "OFF", "#81C784", "x", "ETI Only (OFF)"),
]
_LEGEND = {"loc": "upper right", "fontsize": 8, "markerscale": 2, "framealpha": 0.8}


def _make_frames(n_frames: int, n_points: int = 40) -> list[dict]:
    rng = np.random.default_rng(7)
    labels = np.array(["false_no_signal", "true_only_eti"] * (n_points // 2), dtype="U20")
    onoff = np.array(["ON", "OFF"] * (n_points // 2), dtype="U3")
    return [
        {
            "coords": rng.normal(size=(n_points, 2)).astype(np.float32) + i,
            "labels": labels,
            "onoff": onoff,
            "title": f"frame {i}",
        }
        for i in range(n_frames)
    ]


class TestRenderLatentGifFrames:
    def test_parallel_output_is_byte_identical_to_single_worker(self, tmp_path):
        frames = _make_frames(6)
        paths_1 = render_latent_gif_frames(
            frames,
            categories=_CATEGORIES,
            xlim=(-3, 9),
            ylim=(-3, 9),
            legend_kwargs=_LEGEND,
            out_dir=str(tmp_path / "one"),
            method_name="bench",
            n_workers=1,
        )
        with patch.object(
            latent_gif,
            "plot_worker_pool",
            wraps=latent_gif.plot_worker_pool,
        ) as worker_pool:
            paths_n = render_latent_gif_frames(
                frames,
                categories=_CATEGORIES,
                xlim=(-3, 9),
                ylim=(-3, 9),
                legend_kwargs=_LEGEND,
                out_dir=str(tmp_path / "many"),
                method_name="bench",
                n_workers=3,
            )
        worker_pool.assert_called_once()
        assert len(paths_1) == len(paths_n) == 6
        for path_1, path_n in zip(paths_1, paths_n, strict=True):
            with open(path_1, "rb") as f1, open(path_n, "rb") as f2:
                assert f1.read() == f2.read()

    def test_frame_paths_are_ordered_and_named_by_index(self, tmp_path):
        frames = _make_frames(4)
        paths = render_latent_gif_frames(
            frames,
            categories=_CATEGORIES,
            xlim=(-3, 6),
            ylim=(-3, 6),
            legend_kwargs=_LEGEND,
            out_dir=str(tmp_path),
            method_name="gifx",
            n_workers=2,
        )
        assert [p.rsplit("/", 1)[-1] for p in paths] == [
            f"gifx_frame_{i:05d}.png" for i in range(4)
        ]

    def test_worker_count_clamped_to_frames(self, tmp_path):
        frames = _make_frames(2)
        paths = render_latent_gif_frames(
            frames,
            categories=_CATEGORIES,
            xlim=(-3, 5),
            ylim=(-3, 5),
            legend_kwargs=_LEGEND,
            out_dir=str(tmp_path),
            method_name="clamp",
            n_workers=16,
        )
        assert len(paths) == 2

    def test_empty_frames_returns_empty(self, tmp_path):
        assert (
            render_latent_gif_frames(
                [],
                categories=_CATEGORIES,
                xlim=(0, 1),
                ylim=(0, 1),
                legend_kwargs=_LEGEND,
                out_dir=str(tmp_path),
                method_name="none",
                n_workers=4,
            )
            == []
        )

    def test_cadence_mode_without_onoff(self, tmp_path):
        # onoff=None (cadence-level): masking is by signal_type only, and categories with
        # no points in a frame simply render empty
        categories = [
            FrameCategory("false_no_signal", None, "tab:blue", "o", "No Signal"),
            FrameCategory("true_eti_rfi", None, "tab:orange", "o", "ETI+RFI"),
        ]
        frames = [
            {
                "coords": np.zeros((4, 2), dtype=np.float32),
                "labels": np.array(["false_no_signal"] * 4, dtype="U20"),
                "onoff": None,
                "title": "cadence frame",
            }
        ]
        paths = render_latent_gif_frames(
            frames,
            categories=categories,
            xlim=(-1, 1),
            ylim=(-1, 1),
            legend_kwargs=_LEGEND,
            out_dir=str(tmp_path),
            method_name="cad",
            n_workers=1,
        )
        assert len(paths) == 1


class TestBatchedUmapTransform:
    class _FakeModel:
        """Deterministic stand-in: transform = first two dims (order-preserving)."""

        def transform(self, coords):
            return np.asarray(coords)[:, :2] * 2.0

    def test_split_matches_serial_transforms(self):
        model = self._FakeModel()
        rng = np.random.default_rng(3)
        coords_list = [rng.normal(size=(n, 5)).astype(np.float32) for n in (4, 7, 1)]
        batched = batched_umap_transform(model, coords_list)
        serial = [model.transform(c) for c in coords_list]
        assert len(batched) == 3
        for got, expected in zip(batched, serial, strict=True):
            np.testing.assert_array_equal(got, expected)

    def test_empty_list(self):
        assert batched_umap_transform(self._FakeModel(), []) == []


@pytest.mark.slow
class TestRunUmapGifSweep:
    """The whole-combo sweep (fit + persist + transform + render + GIF) must be
    byte-identical between serial and pooled execution — the #278-follow-up contract that
    lets the multi-combo sweep parallelize without changing any output."""

    def _bundle(self, tmp_path):
        rng = np.random.default_rng(11)
        n_frames, n_obs, n_cad, d_obs, d_cad = 3, 48, 24, 4, 8
        labels_pool = ["false_no_signal", "false_with_rfi", "true_only_eti", "true_eti_rfi"]
        bundle = {
            "fit_pool_obs": rng.normal(size=(96, d_obs)).astype(np.float32),
            "fit_pool_cadence": rng.normal(size=(64, d_cad)).astype(np.float32),
            "coords_obs": [
                rng.normal(size=(n_obs, d_obs)).astype(np.float32) for _ in range(n_frames)
            ],
            "coords_cadence": [
                rng.normal(size=(n_cad, d_cad)).astype(np.float32) for _ in range(n_frames)
            ],
            "labels_obs": [
                np.array((labels_pool * (n_obs // 4))[:n_obs], dtype="U20") for _ in range(n_frames)
            ],
            "labels_cadence": [
                np.array((labels_pool * (n_cad // 4))[:n_cad], dtype="U20") for _ in range(n_frames)
            ],
            "onoff_obs": [
                np.array(["ON", "OFF"] * (n_obs // 2), dtype="U3") for _ in range(n_frames)
            ],
            "snapshot_metadata": [
                {
                    "round_number": 1,
                    "epoch_number": e,
                    "step_number": e * 10,
                    "snr_base": 10.0,
                    "snr_range": 40.0,
                }
                for e in range(1, n_frames + 1)
            ],
        }
        path = str(tmp_path / "bundle.joblib")
        joblib.dump(bundle, path)
        return path

    def _tasks(self, bundle_path, root_dir, leg):
        tasks = []
        for level_idx, mode in ((0, "obs"), (1, "cadence")):
            method_name = f"{mode}_umap_nn5_md0.1"
            out = os.path.join(root_dir, f"{mode}_{leg}")
            os.makedirs(out, exist_ok=True)
            tasks.append(
                {
                    "mode": mode,
                    "nn": 5,
                    "md": 0.1,
                    "seed": 11 + level_idx,
                    "method_name": method_name,
                    "display_method": f"{mode} UMAP (test)",
                    "bundle_path": bundle_path,
                    "frames_dir": out,
                    "gif_path": os.path.join(out, f"latent_space_{method_name}_t.gif"),
                    "umap_path": os.path.join(out, f"umap_{mode}_t.joblib"),
                    "duration_ms": 200,
                }
            )
        return tasks

    def test_pooled_sweep_byte_identical_to_serial(self, tmp_path):
        bundle_path = self._bundle(tmp_path)
        serial = run_umap_gif_sweep(self._tasks(bundle_path, str(tmp_path), "s"), n_workers=1)
        with patch.object(
            latent_gif,
            "plot_worker_pool",
            wraps=latent_gif.plot_worker_pool,
        ) as worker_pool:
            pooled = run_umap_gif_sweep(self._tasks(bundle_path, str(tmp_path), "p"), n_workers=2)
        worker_pool.assert_called_once()
        assert len(serial) == len(pooled) == 2
        for s, p in zip(serial, pooled, strict=True):
            assert s["method_name"] == p["method_name"]
            assert s["n_frames"] == p["n_frames"] == 3
            assert s["warnings"] == p["warnings"] == []
            assert os.path.exists(s["umap_path"]) and os.path.exists(p["umap_path"])
            with open(s["gif_path"], "rb") as f1, open(p["gif_path"], "rb") as f2:
                assert f1.read() == f2.read()

    def test_categories_for_mode(self):
        obs_categories, obs_legend = categories_for_mode("obs")
        assert len(obs_categories) == 8
        assert obs_legend["ncol"] == 2
        cad_categories, cad_legend = categories_for_mode("cadence")
        assert len(cad_categories) == 4
        assert all(c.onoff is None for c in cad_categories)
        with pytest.raises(ValueError):
            categories_for_mode("nope")
