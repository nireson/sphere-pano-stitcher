"""End to end with a drifting drone: the drift model is chosen, recovers the camera positions and
improves the ground over a rotation-only stitch of the same photos."""

from __future__ import annotations

import cv2
import pytest

from spherepano import evaluate, synthetic
from spherepano.metadata import scan
from spherepano.pipeline import Options, stitch


@pytest.fixture(scope="module")
def drift_shoot(tmp_path_factory: pytest.TempPathFactory):
    out = tmp_path_factory.mktemp("drift")
    scene, shots, _ = synthetic.write_shoot(str(out / "photos"), width=480, height=360, drift_m=0.5)
    return scene, shots, scan([str(out / "photos")]).sets[0].photos, out


def _run(drift_shoot, parallax: bool | str):
    scene, shots, photos, out = drift_shoot
    opt = Options(
        width=1024,
        seam_width=1024,
        center="north",
        tone_balance=0.0,
        auto_exposure=False,
        planet=False,
        parallax=parallax,
        name=f"p{parallax}",
    )
    res = stitch(photos, str(out / str(parallax)), opt, log=lambda _m: None)
    acc = synthetic.rotation_accuracy(res["model"].rotations, res["model"].level, shots)
    truth = evaluate.truth_u8(scene, res["width"], acc.frame, opt)
    return res, acc, evaluate.score(cv2.imread(res["outputs"]["panorama"]), truth, acc)


def test_drift_model_is_chosen_and_helps(drift_shoot) -> None:
    _, shots, _, _ = drift_shoot
    res, acc, full = _run(drift_shoot, "auto")
    assert res["parallax_model"] is True
    assert acc.median_deg < 0.1
    err, true_rms, n = evaluate.drift_error(res["model"], shots, synthetic.ALTITUDE_M, acc.frame)
    assert n == 15 and true_rms > 0.2
    assert err < 0.4 * true_rms  # positions recovered, not just absorbed into rotations

    _, acc_rot, rot = _run(drift_shoot, False)
    assert acc_rot.median_deg > acc.median_deg
    assert full.psnr_ground > rot.psnr_ground + 0.5
