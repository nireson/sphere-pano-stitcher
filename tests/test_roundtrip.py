"""Round trip: render views of a known scene, warp/seam/blend them with the true camera model, and
compare the panorama with the scene rendered directly into an equirect."""

from __future__ import annotations

import math

import numpy as np
import pytest

from spherepano.align import Alignment, load_image
from spherepano.blend import blend, choose_levels
from spherepano.photometric import Photometric, linear_to_srgb
from spherepano.projection import photo_boxes
from spherepano.seams import find_seams
from spherepano.warp import warp_photo

PHOTO_W, PHOTO_H, HFOV = 400, 300, 72.0


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    return 10 * math.log10(1.0 / float(np.mean((a - b) ** 2)))


@pytest.fixture(scope="module")
def truth_model(shoot):
    scene, shots, paths = shoot
    f = (PHOTO_W / 2) / math.tan(math.radians(HFOV) / 2)
    al = Alignment(
        [s.R_true for s in shots],
        np.zeros((len(shots), 3)),
        0.75,
        False,
        f,
        PHOTO_W / 2,
        PHOTO_H / 2,
        0.0,
        0.0,
        PHOTO_W,
        PHOTO_H,
    )
    # undo each frame's exposure exactly
    log_gain = np.repeat(np.array([s.exposure_stops * math.log(2) for s in shots])[:, None], 3, 1)
    ph = Photometric(log_gain, (0.0, 0.0), 0.0, math.hypot(PHOTO_W, PHOTO_H) / 2, PHOTO_W / 2, PHOTO_H / 2)
    return scene, al, ph, paths


def test_stitch_with_the_true_model_reproduces_the_scene(truth_model) -> None:
    scene, al, ph, paths = truth_model
    W, H = 1024, 512
    Ws, Hs = 512, 256
    boxes = photo_boxes(al, Ws, Hs, 0.0, margin=3)
    warps = [
        warp_photo(al, ph, k, load_image(p, PHOTO_W), Ws, Hs, 0.0, boxes[k], step=4, want_extras=True)
        for k, p in enumerate(paths)
    ]
    labels = find_seams(warps, Ws, Hs, log=lambda _m: None)
    assert set(np.unique(labels)) - {-1} == set(range(len(paths))), "every photo contributes"

    pano, cov = blend(
        al, ph, labels, W, H, 0.0, choose_levels(W), lambda k: load_image(paths[k], PHOTO_W), log=lambda _m: None
    )
    truth = scene.equirect(W)
    lat = 90 - (np.arange(H) + 0.5) / H * 180
    # ground region (below the horizon, never clipped in the source photos) is fully covered
    ground = (lat < -5)[:, None] & np.ones(W, bool)
    assert cov[ground].min() == 1.0
    p = psnr(linear_to_srgb(pano)[ground], linear_to_srgb(truth)[ground])
    assert p > 30.0, f"PSNR {p:.1f} dB"
    # nothing above the top row of photos: the zenith is left for the sky fill
    assert cov[:20].max() == 0.0


def test_wrap_around_seam_is_continuous(truth_model) -> None:
    """The +-180 degree edge of the equirect must join without a step."""
    _scene, al, ph, paths = truth_model
    W, H = 512, 256
    boxes = photo_boxes(al, W, H, 0.0, margin=3)
    warps = [
        warp_photo(al, ph, k, load_image(p, PHOTO_W), W, H, 0.0, boxes[k], step=4, want_extras=True)
        for k, p in enumerate(paths)
    ]
    labels = find_seams(warps, W, H, log=lambda _m: None)
    pano, cov = blend(
        al, ph, labels, W, H, 0.0, choose_levels(W), lambda k: load_image(paths[k], PHOTO_W), log=lambda _m: None
    )
    rows = cov[:, 0] * cov[:, -1] > 0
    edge_step = np.abs(pano[rows, 0] - pano[rows, -1]).mean()
    typical_step = np.abs(pano[rows, W // 2] - pano[rows, W // 2 - 1]).mean()
    assert edge_step < 2.5 * typical_step
