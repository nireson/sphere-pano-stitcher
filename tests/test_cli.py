"""Command-line argument checks and friendly failures."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from spherepano.cli import main
from spherepano.metadata import scan


@pytest.mark.parametrize(
    "args",
    [
        ["--width", "-10"],
        ["--width", "100"],
        ["--width", "100000"],  # a typo for 10000 would need hundreds of GB
        ["--balance", "5"],
        ["--quality", "500"],
        ["--ev", "abc"],
    ],
)
def test_bad_option_values_are_rejected(shoot, args: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    folder = str(Path(shoot[2][0]).parent)
    with pytest.raises(SystemExit) as e:
        main(["stitch", folder, *args])
    assert e.value.code == 2
    assert "error: argument" in capsys.readouterr().err


def test_missing_path_and_set_out_of_range(shoot, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["stitch", str(tmp_path / "nope")]) == 2
    assert "No such file or folder" in capsys.readouterr().err
    folder = str(Path(shoot[2][0]).parent)
    assert main(["stitch", folder, "--set", "5", "-o", str(tmp_path / "o")]) == 2
    assert "No set 5" in capsys.readouterr().err


def test_duplicates_and_non_jpegs_are_reported(shoot, tmp_path: Path) -> None:
    src = Path(shoot[2][0]).parent
    a, b = tmp_path / "a", tmp_path / "a" / "copy"
    shutil.copytree(src, a)
    shutil.copytree(src, b)
    (a / "notes.jpg").write_text("not an image")
    r = scan([str(a)])
    reasons = [x.reason for x in r.rejected]
    assert len(r.sets) == 1 and len(r.sets[0].photos) == len(shoot[1])
    assert reasons.count("duplicate of another photo") == len(shoot[1])
    assert "not a readable JPEG" in reasons


def test_view_rejects_a_file_that_is_not_a_jpeg(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bad = tmp_path / "a.jpg"
    bad.write_text("hi")
    assert main(["view", str(bad), "--no-browser"]) == 2
    assert "Not a readable JPEG" in capsys.readouterr().err


def test_too_few_photos_says_why(shoot, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    import shutil

    _, _, paths = shoot
    for p in paths[:2]:
        shutil.copy(p, tmp_path)
    assert main(["stitch", str(tmp_path)]) == 1
    assert "needs at least 6 photos" in capsys.readouterr().out


def test_unwritable_output_folder_is_a_clean_error(shoot, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    import os

    folder = str(Path(shoot[2][0]).parent)
    ro = tmp_path / "ro"
    ro.mkdir()
    ro.chmod(0o555)
    try:
        if os.access(ro, os.W_OK):  # running as root: permissions aren't enforced
            pytest.skip("permissions not enforced")
        assert main(["stitch", folder, "-o", str(ro / "x"), "--width", "512"]) == 2
        assert "Cannot write to" in capsys.readouterr().err
    finally:
        ro.chmod(0o755)


def test_repeated_small_group_warnings_are_collapsed(shoot, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from PIL import Image

    for i, p in enumerate(shoot[2][:3]):
        # three single photos hours apart: three one-photo groups with the same warning
        dst = tmp_path / f"single_{i}.jpg"
        shutil.copy(p, dst)
        with Image.open(dst) as im:
            exif = im.getexif()
            xmp = im.info.get("xmp")
        ifd = exif.get_ifd(0x8769)
        stamp = f"2026:01:0{i + 2} 12:00:00"
        ifd[0x9003] = stamp
        exif[0x0132] = stamp
        with Image.open(p) as im:
            im.save(dst, exif=exif.tobytes(), xmp=xmp)
    assert main(["scan", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "3 groups: Only 1 photo(s)" in out


def test_real_material_commands_fail_plainly(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["fetch", "--list"]) == 0
    assert "commons.wikimedia.org" in capsys.readouterr().out
    assert main(["derive", str(tmp_path / "nope.jpg"), str(tmp_path / "o")]) == 2
    assert "No such file" in capsys.readouterr().err
    not_pano = tmp_path / "square.jpg"
    import cv2
    import numpy as np

    cv2.imwrite(str(not_pano), np.zeros((64, 64, 3), np.uint8))
    assert main(["derive", str(not_pano), str(tmp_path / "o")]) == 2
    assert "not a 2:1" in capsys.readouterr().err
    assert main(["real", "--scene", "atlantis", "-o", str(tmp_path / "r")]) == 2
    assert "Unknown scene" in capsys.readouterr().err


def test_derive_command_cuts_a_scannable_set(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    fixture = Path(__file__).parent / "data" / "eyrieux_2048x1024.jpg"
    out = tmp_path / "set"
    assert main(["derive", str(fixture), str(out), "--photo-width", "200", "--drift", "0.3"]) == 0
    assert "not a raw drone capture" in capsys.readouterr().out
    r = scan([str(out)])
    assert len(r.sets) == 1 and len(r.sets[0].photos) == 25 and (out / "truth.json").exists()
