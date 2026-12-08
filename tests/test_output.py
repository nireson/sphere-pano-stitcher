from pathlib import Path

import numpy as np
from PIL import Image

from spherepano import output
from spherepano.metadata import Photo


def _photo() -> Photo:
    return Photo(
        path="x.jpg",
        name="x.jpg",
        width=10,
        height=10,
        yaw=0,
        pitch=0,
        roll=0,
        time_str="2026-01-01 12:00:00",
        lat=10.5,
        lon=-20.25,
        abs_alt=120.0,
        model="Cam",
    )


def test_equirect_jpeg_is_tagged_as_a_photo_sphere(tmp_path: Path) -> None:
    img = np.random.default_rng(0).integers(0, 255, (256, 512, 3), dtype=np.uint8)
    path = tmp_path / "pano.jpg"
    output.save_equirect(str(path), img, -30.0, [_photo()] * 5)
    tags = output.read_gpano(str(path))
    assert tags["ProjectionType"] == "equirectangular"
    assert tags["UsePanoramaViewer"] == "True"
    assert tags["FullPanoWidthPixels"] == "512" and tags["FullPanoHeightPixels"] == "256"
    assert tags["PoseHeadingDegrees"] == "330.0"
    assert tags["SourcePhotosCount"] == "5"
    with Image.open(path) as im:
        assert im.size == (512, 256)
        exif = im.getexif()
        assert exif[0x0132] == "2026:01:01 12:00:00"
        assert not exif.get_ifd(0x8825), "GPS must not be written unless asked for"


def test_gps_is_opt_in(tmp_path: Path) -> None:
    img = np.zeros((64, 128, 3), np.uint8)
    path = tmp_path / "pano.jpg"
    output.save_equirect(str(path), img, 0.0, [_photo()], include_gps=True)
    with Image.open(path) as im:
        gps = im.getexif().get_ifd(0x8825)
    assert gps[1] == "N" and gps[3] == "W"
    assert float(gps[2][0]) == 10 and float(gps[2][1]) == 30


def test_little_planet_puts_the_nadir_in_the_middle() -> None:
    H, W = 256, 512
    equi = np.zeros((H, W, 3), np.uint8)
    equi[H - 20 :] = (0, 0, 255)  # red ground near the nadir
    equi[: H // 3] = (255, 0, 0)  # blue sky above 30 degrees
    planet = output.little_planet(equi, size=300)
    assert planet.shape == (300, 300, 3)
    assert tuple(planet[150, 150]) == (0, 0, 255)
    assert planet[2, 2, 0] > 200  # the corners show the sky
