"""The source-panorama manifest, the checked downloader, and SOURCES.md agreeing with both."""

from __future__ import annotations

import hashlib
import io
import urllib.error
from email.message import Message
from pathlib import Path

import pytest

from spherepano import materials
from spherepano.materials import MATERIALS, HashMismatchError, Material

ROOT = Path(__file__).parent.parent


def _material_for(data: bytes) -> Material:
    m = MATERIALS["eyrieux"]
    return Material(
        **{
            **m.__dict__,
            "filename": "x.jpg",
            "url": "https://example.invalid/x.jpg",
            "sha1": hashlib.sha1(data).hexdigest(),
            "sha256": hashlib.sha256(data).hexdigest(),
            "bytes": len(data),
        }
    )


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def test_sources_md_and_fetch_manifest_agree_file_for_file() -> None:
    text = (ROOT / "SOURCES.md").read_text()
    for m in MATERIALS.values():
        assert m.url in text, m.key
        assert m.page in text, m.key
        assert m.sha1 in text and m.sha256 in text, m.key
    fetch_script = (ROOT / "scripts" / "fetch_materials.py").read_text()
    assert "spherepano.materials" in fetch_script


def test_verify_rejects_a_changed_file(tmp_path: Path) -> None:
    p = tmp_path / "x.jpg"
    p.write_bytes(b"good bytes")
    m = _material_for(b"good bytes")
    materials.verify(str(p), m)
    p.write_bytes(b"bad bytes!")
    with pytest.raises(HashMismatchError, match="hash mismatch"):
        materials.verify(str(p), m)


def test_fetch_retries_after_429_and_checks_hashes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data = b"\xff\xd8\xff pretend jpeg"
    monkeypatch.setitem(MATERIALS, "fake", _material_for(data))
    calls = []
    sleeps: list[float] = []
    monkeypatch.setattr(materials.time, "sleep", sleeps.append)

    def opener(req, timeout):
        calls.append(req.get_header("User-agent"))
        if len(calls) == 1:
            hdrs = Message()
            hdrs["Retry-After"] = "7"
            raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", hdrs, None)
        return _Resp(data)

    paths = materials.fetch(["fake"], str(tmp_path), log=lambda _m: None, opener=opener)
    assert Path(paths[0]).read_bytes() == data
    assert sleeps == [7.0] and len(calls) == 2 and "sphere-pano" in calls[0]
    # a second run re-checks the file and does not download again
    materials.fetch(["fake"], str(tmp_path), log=lambda _m: None, opener=opener)
    assert len(calls) == 2


def test_fetch_fails_loudly_on_a_hash_mismatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(MATERIALS, "fake", _material_for(b"expected"))
    with pytest.raises(HashMismatchError):
        materials.fetch(["fake"], str(tmp_path), log=lambda _m: None, opener=lambda req, timeout: _Resp(b"tampered"))
    assert list(tmp_path.iterdir()) == []  # nothing half-written is left behind


def test_retry_after_forms() -> None:
    assert materials.retry_after_seconds("30", 5) == 30
    assert materials.retry_after_seconds(None, 5) == 5
    assert materials.retry_after_seconds("100000", 5) == materials.MAX_WAIT_S
    assert materials.retry_after_seconds("Wed, 21 Oct 2015 07:28:00 GMT", 5) == 0.0  # a date in the past
