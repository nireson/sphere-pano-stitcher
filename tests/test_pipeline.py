"""End to end: synthetic shoot on disk -> scan -> stitch -> files, accuracy and metadata."""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from spherepano import output, synthetic
from spherepano.cli import main
from spherepano.metadata import scan
from spherepano.pipeline import Options, stitch


@pytest.fixture(scope="module")
def result(shoot, tmp_path_factory: pytest.TempPathFactory):
    _, _, paths = shoot
    r = scan([str(Path(paths[0]).parent)])
    out = tmp_path_factory.mktemp("stitched")
    opt = Options(width=1024, seam_width=1024, center="north", name="test")
    return stitch(r.sets[0].photos, str(out), opt, log=lambda _m: None)


def test_alignment_recovers_the_true_orientations(shoot, result) -> None:
    _, shots, _ = shoot
    acc = synthetic.rotation_accuracy(result["model"].rotations, result["model"].level, shots)
    assert acc.prior_median_deg > 1.0  # the gimbal angles alone are degrees off ...
    assert acc.median_deg < 0.15  # ... the solved ones are within a fraction of a pixel
    assert acc.max_deg < 0.4
    assert result["alignment"]["median_px"] < 1.5
    assert result["parallax_model"] is False  # a pure-rotation scene doesn't need the drift model


def test_exposure_differences_are_recovered(shoot, result) -> None:
    _, shots, _ = shoot
    report = json.loads(Path(result["outputs"]["panorama"]).with_name("test_report.json").read_text())
    gains = np.array(report["photometric"]["log_gain"]).mean(1) / math.log(2)
    truth = np.array([s.exposure_stops for s in shots])
    err = (gains - gains.mean()) - (truth - truth.mean())
    assert np.abs(err).max() < 0.1  # stops


def test_outputs_are_written_and_tagged(result) -> None:
    outs = result["outputs"]
    assert set(outs) == {"panorama", "preview", "planet"}
    pano = cv2.imread(outs["panorama"])
    assert pano.shape == (512, 1024, 3)
    assert output.read_gpano(outs["panorama"])["ProjectionType"] == "equirectangular"
    planet = cv2.imread(outs["planet"])
    assert planet.shape[0] == planet.shape[1]
    # the sky fill leaves no black hole at the zenith
    assert pano[:10].mean() > 40


def test_cli_scan_and_stitch(shoot, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _, _, paths = shoot
    folder = str(Path(paths[0]).parent)
    assert main(["scan", folder]) == 0
    assert "[1]" in capsys.readouterr().out
    out = tmp_path / "out"
    rc = main(["stitch", folder, "-o", str(out), "--width", "512", "--seam-width", "512", "--no-planet"])
    assert rc == 0
    assert len(list(out.glob("*_360_512x256.jpg"))) == 1
    assert not list(out.glob("*_planet.jpg"))


def test_default_stitch_keeps_white_clouds_white(result) -> None:
    # auto exposure alone (mid-grey key) left a clear-sky scene dull: clouds at ~175 of 255
    pano = cv2.imread(result["outputs"]["panorama"])
    grey = cv2.cvtColor(pano, cv2.COLOR_BGR2GRAY)
    assert np.percentile(grey, 99.5) > 220
