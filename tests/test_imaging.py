import numpy as np

from spherepano.blend import push_pull_fill, pyr_down, pyr_up
from spherepano.fill import fill_holes, harmonic_fill
from spherepano.photometric import linear_to_srgb, srgb_to_linear, to_u8, tone_map
from spherepano.warp import wrap_slices


def test_srgb_round_trip() -> None:
    x = np.linspace(0, 1, 1001, dtype=np.float32)
    assert np.allclose(linear_to_srgb(srgb_to_linear(x)), x, atol=1e-5)


def test_tone_map_is_monotonic_and_never_clips_hard() -> None:
    x = np.linspace(0, 4, 400, dtype=np.float32)
    y = tone_map(x)
    assert np.all(np.diff(y) >= 0)
    assert y.max() <= 1.0 and y[-1] > y[-50]  # still rising above white: a shoulder, not a clip
    assert np.allclose(y[x < 0.7], linear_to_srgb(x[x < 0.7]))  # untouched below the knee


def test_dithered_quantisation_is_unbiased() -> None:
    img = np.full((200, 200, 3), 100.4 / 255, np.float32)
    q = to_u8(img)
    assert abs(q.mean() - 100.4) < 0.05
    assert len(np.unique(q)) > 1


def test_periodic_pyramid_round_trip_wraps() -> None:
    rng = np.random.default_rng(0)
    img = rng.random((64, 128, 3)).astype(np.float32)
    down = pyr_down(img, periodic=True)
    assert down.shape == (32, 64, 3)
    up = pyr_up(down, (64, 128), periodic=True)
    # a periodic blur treats column 0 and column 127 as neighbours
    shifted = np.roll(img, 40, axis=1)
    up_shifted = pyr_up(pyr_down(shifted, True), (64, 128), True)
    assert np.allclose(np.roll(up, 40, axis=1), up_shifted, atol=1e-5)


def test_push_pull_fill_keeps_valid_pixels() -> None:
    img = np.zeros((32, 32, 3), np.float32)
    img[:, :16] = 0.5
    valid = np.zeros((32, 32), bool)
    valid[:, :16] = True
    out = push_pull_fill(img, valid)
    assert np.allclose(out[:, :16], 0.5)
    assert np.allclose(out[:, 16:], 0.5, atol=1e-3)


def test_harmonic_fill_reproduces_a_linear_ramp() -> None:
    ys, xs = np.mgrid[0:64, 0:64].astype(np.float32)
    ramp = np.stack([xs / 64, ys / 64, (xs + ys) / 128], -1)
    known = np.ones((64, 64), bool)
    known[20:44, 20:44] = False
    out = harmonic_fill(np.where(known[..., None], ramp, 0), known, iters_fine=400)
    assert np.abs(out - ramp).max() < 0.02


def test_zenith_hole_is_filled_smoothly() -> None:
    H, W = 128, 256
    lat = 90 - (np.arange(H) + 0.5) / H * 180
    sky = np.repeat((0.2 + 0.003 * (90 - lat))[:, None], W, 1)
    pano = np.repeat(sky[..., None], 3, 2).astype(np.float32)
    cov = (lat < 50)[:, None].repeat(W, 1).astype(np.float32)
    pano[cov < 0.5] = 0
    out, info = fill_holes(pano, cov, log=lambda _m: None)
    assert info["zenith_hole_deg"] > 30
    assert out[:10].min() > 0.15 and out[:10].max() < 0.35


def test_wrap_slices_cover_the_span() -> None:
    assert list(wrap_slices(-10, 30, 100)) == [(90, 100, 0, 10), (0, 20, 10, 30)]
    assert list(wrap_slices(5, 10, 100)) == [(5, 15, 0, 10)]


def _sky_with_clouds(H: int = 256, W: int = 512) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lat = 90 - (np.arange(H) + 0.5) / H * 180
    blue = np.array([0.6, 0.35, 0.15], np.float32)  # linear BGR
    pano = np.broadcast_to(blue, (H, W, 3)).copy()
    cov = (lat < 45)[:, None].repeat(W, 1).astype(np.float32)
    # bright clouds touching the coverage edge at a few azimuths
    for x0 in (40, 200, 380):
        pano[(lat > 30) & (lat < 45), x0 : x0 + 30] = 0.95
    pano[cov < 0.5] = 0
    return pano, cov, lat


def test_clouds_at_the_coverage_edge_do_not_bloom_into_the_dome() -> None:
    pano, cov, lat = _sky_with_clouds()
    out, _ = fill_holes(pano, cov, log=lambda _m: None)
    dome = out[lat > 55]
    # the dome continues the clear sky, not the clouds: no column is pulled towards white
    assert np.abs(dome - np.array([0.6, 0.35, 0.15])).max() < 0.12
    assert dome.mean(axis=(0, 2)).std() < 0.01  # and it is even all the way round


def test_partial_set_does_not_drag_black_into_the_sky() -> None:
    pano, cov, lat = _sky_with_clouds()
    # a whole horizon sector without photos (an interrupted shoot)
    cov[(lat < 45), 100:180] = 0
    pano[cov < 0.5] = 0
    out, info = fill_holes(pano, cov, log=lambda _m: None)
    covered_sky = pano[(cov > 0.5) & (lat[:, None] > 10)]
    filled_cap = out[lat > 50]
    assert filled_cap.mean(-1).min() >= covered_sky.mean(-1).min() - 0.02
    assert info.get("left_black_fraction", 0) > 0  # the gap itself is reported, not invented


def test_thin_gaps_are_filled_and_a_missing_sector_stays_black() -> None:
    """A sliver between photos is filled; a whole missing frame is left black, not smeared."""
    H, W = 256, 512
    pano = np.full((H, W, 3), 0.3, np.float32)
    cov = np.ones((H, W), np.float32)
    cov[100:160, 60:120] = 0  # a missing frame: ~42 deg wide, ~42 deg tall
    cov[100:160, 120:400] = 1
    cov[128:130, 120:400] = 0  # a 1.4 deg sliver touching it
    pano[cov < 0.5] = 0
    out, info = fill_holes(pano, cov, log=lambda _m: None)
    assert np.allclose(out[128:130, 150:390], 0.3, atol=0.02)  # sliver filled from its neighbours
    assert (out[105:155, 65:115] == 0).all()  # sector left black
    assert info["gaps_filled"] >= 1
    assert 0.02 < info["left_black_fraction"] < 0.04


def test_missing_upper_photos_fade_without_a_hard_edge() -> None:
    """Upper-row photos missing in some directions: the fill reaches down to the row below and
    fades into it, instead of cutting its clouds along the rim of the working cap."""
    H, W = 256, 512
    lat = 90 - (np.arange(H) + 0.5) / H * 180
    blue = np.array([0.6, 0.35, 0.15], np.float32)
    pano = np.broadcast_to(blue, (H, W, 3)).copy()
    cov = (lat < 45)[:, None].repeat(W, 1).astype(np.float32)
    cov[(lat >= 9) & (lat < 45), :260] = 0  # half the upper row missing: the hole reaches 9 deg
    for x0 in range(0, W, 40):  # clouds all along the row below, up to its top edge
        pano[(lat > 2) & (lat < 9), x0 : x0 + 20] = 0.95
    pano[cov < 0.5] = 0
    out, info = fill_holes(pano, cov, log=lambda _m: None)
    assert info["ragged_edge"]["azimuth_fraction"] > 0.4
    assert info["ragged_edge"]["lowest_deg"] < 12
    assert info["zenith_hole_deg"] > 78
    lum = out.mean(-1)
    # no hole is left in the sky and nothing is left black above the horizon
    assert lum[lat > 1].min() > 0.2
    # no hard horizontal edge anywhere in the missing sector: row-to-row steps stay small
    sector = lum[(lat > 3) & (lat < 60), 10:250]  # the clouds themselves end at 2 deg
    assert np.abs(np.diff(sector, axis=0)).max() < 0.25  # the cap rim used to cut the clouds: 0.43


def _overcast_with_glow(H: int = 256, W: int = 512) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """An even cloud deck that brightens steeply towards a low sun on one side (a broad glow,
    not a cloud wedge), photographed up to 74 deg of elevation."""
    lat = 90 - (np.arange(H) + 0.5) / H * 180
    lon = (np.arange(W) + 0.5) / W * 360
    glow = np.exp(-0.5 * ((lon - 300) / 40) ** 2)[None, :]  # ~95 deg wide, like the real set
    elev = np.clip((74 - lat) / 20, 0, 1)[:, None]  # brighter further below the coverage edge
    log_lum = np.log(0.25) + 0.9 * glow * elev
    pano = np.repeat(np.exp(log_lum)[..., None], 3, 2).astype(np.float32)
    cov = (lat < 74)[:, None].repeat(W, 1).astype(np.float32)
    pano[cov < 0.5] = 0
    return pano, cov, lat


def test_a_broad_glow_at_the_coverage_edge_fades_without_a_contour() -> None:
    """The real coastal set: the fill used to stay flat through the feather and release the deck's
    brightness gradient at its end, which drew a contour across the clouds near the sun."""
    pano, cov, lat = _overcast_with_glow()
    out, _ = fill_holes(pano, cov, log=lambda _m: None)
    lum = np.log(np.maximum(out.mean(-1), 1e-5))
    ref = np.log(np.maximum(pano.mean(-1), 1e-5))
    band = (lat < 72) & (lat > 54)  # the photos' outer 20 deg, where the feather runs
    steps = np.abs(np.diff(lum[band], axis=0)).max()
    natural = np.abs(np.diff(ref[band], axis=0)).max()
    assert steps < 1.6 * natural  # the old flat fill concentrated the gradient: 3.3x
    dome = out[lat > 80]
    assert dome.min() > 0.2  # and the dome is still sky, not black or blown out
    assert dome.max() < 0.5
