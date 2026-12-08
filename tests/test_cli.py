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
