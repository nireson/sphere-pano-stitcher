"""The real source panoramas: where they come from, their hashes, and a checked downloader.

Every item is a CC0 drone sphere from Wikimedia Commons, own work by Daanvr. The licence of each
was checked on its Commons file page. SOURCES.md lists the same files, URLs and hashes;
``tests/test_materials.py`` keeps the two in step.

The originals are 7.5-10 MB each and stay out of git. ``fetch`` downloads them one at a time from
the canonical ``upload.wikimedia.org`` URL, honours HTTP 429/503 ``Retry-After``, and checks
SHA-1 (what Commons publishes) and SHA-256 before a file is moved into place. A mismatch deletes
the download and raises :class:`HashMismatchError`; it is never silently accepted.

Standard library only, so ``python scripts/fetch_materials.py`` works without installing anything.
"""

from __future__ import annotations

import email.utils
import hashlib
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass

USER_AGENT = "sphere-pano-stitcher-fetch/0.2 (python-urllib; one file at a time)"
DEFAULT_DIR = "materials"
MAX_WAIT_S = 120.0


@dataclass(frozen=True)
class Material:
    key: str
    title: str
    filename: str  # local file name inside the materials folder
    url: str  # canonical upload.wikimedia.org original
    page: str  # Commons file page, where the licence was checked
    creator: str
    licence: str
    sha1: str
    sha256: str
    bytes: int
    size: tuple[int, int]
    captured: str
    altitude_m: float  # nominal height above the ground, used only for the flat-ground drift test
    use: str


MATERIALS: dict[str, Material] = {
    m.key: m
    for m in (
        Material(
            key="eyrieux",
            title="Drone sphere of Eyrieux 2023 - 1 of 3",
            filename="eyrieux.jpg",
            url="https://upload.wikimedia.org/wikipedia/commons/3/3d/Drone_sphere_of_Eyrieux_2023_-_1_of_3.jpg",
            page="https://commons.wikimedia.org/wiki/File:Drone_sphere_of_Eyrieux_2023_-_1_of_3.jpg",
            creator="Daanvr (own work)",
            licence="CC0 1.0",
            sha1="7736fe2946cf9e2b6feaf53814fa1cb0e00bc932",
            sha256="16d9f16213f38658a7af1f2012efd9055ad7fbbe0604667976e1cf7970456b3b",
            bytes=7502548,
            size=(8192, 4096),
            captured="2023-09-08, DJI FC3582 (Mini 3 Pro), stitched on the drone",
            altitude_m=100.0,
            use="Main scene: river valley, fields, village. Derived set, stitch, scores, ablations.",
        ),
        Material(
            key="crotte",
            title="Drone sphere Vallée de la Crotte 2023 - 6 of 7",
            filename="crotte.jpg",
            url="https://upload.wikimedia.org/wikipedia/commons/b/b4/Drone_sphere_Vall%C3%A9e_de_la_Crotte_2023_-_6_of_7.jpg",
            page="https://commons.wikimedia.org/wiki/File:Drone_sphere_Vall%C3%A9e_de_la_Crotte_2023_-_6_of_7.jpg",
            creator="Daanvr (own work)",
            licence="CC0 1.0",
            sha1="17abb59f1e1f5ecd6a7c65b69c52bfad83c0663d",
            sha256="be96a24d78313f09d906d9654f9ddd5294d741b93d7f8f5091bf71dfa1454609",
            bytes=9833374,
            size=(8192, 4096),
            captured="2023-08-28, DJI FC3582 (Mini 3 Pro), stitched on the drone",
            altitude_m=60.0,
            use="Second scene: forested gorge under cumulus cloud. Derived set, stitch, scores.",
        ),
        Material(
            key="lac-grand-desert",
            title="Drone sphere Lac Grand Desert 2023",
            filename="lac-grand-desert.jpg",
            url="https://upload.wikimedia.org/wikipedia/commons/0/0f/Drone_sphere_Lac_Grand_Desert_2023.jpg",
            page="https://commons.wikimedia.org/wiki/File:Drone_sphere_Lac_Grand_Desert_2023.jpg",
            creator="Daanvr (own work)",
            licence="CC0 1.0",
            sha1="d1c80aff31069d9e90f795b6d74443274ee87241",
            sha256="4db56b6ef871f6e0ab88b7c6ff05edac4e05e2a3d2088dd71524aeaf1badca34",
            bytes=9511936,
            size=(8192, 4096),
            captured="2023-09-06, DJI FC3582 (Mini 3 Pro), stitched on the drone",
            altitude_m=80.0,
            use="Limits scene: glacial lake, bare rock, snow and clear sky (low texture). Derived set, stitch, scores.",
        ),
    )
}


class HashMismatchError(RuntimeError):
    pass


def materials_dir(override: str | None = None) -> str:
    return override or os.environ.get("SPHERE_PANO_MATERIALS") or DEFAULT_DIR


def hashes(path: str) -> tuple[str, str]:
    """(SHA-1, SHA-256) of a file."""
    h1, h256 = hashlib.sha1(), hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h1.update(chunk)
            h256.update(chunk)
    return h1.hexdigest(), h256.hexdigest()


def verify(path: str, m: Material) -> None:
    """Raise :class:`HashMismatchError` unless ``path`` has both of the expected hashes."""
    s1, s256 = hashes(path)
    if s1 != m.sha1 or s256 != m.sha256:
        raise HashMismatchError(
            f"{m.filename}: hash mismatch\n"
            f"  expected sha1 {m.sha1}\n           sha256 {m.sha256}\n"
            f"  got      sha1 {s1}\n           sha256 {s256}\n"
            f"  The file at {m.url} is not the one this repo was built against. Check the Commons "
            f"page ({m.page}) for a newer revision before changing the manifest."
        )


def retry_after_seconds(value: str | None, default: float) -> float:
    """Seconds to wait from a ``Retry-After`` header (delta-seconds or an HTTP date), capped."""
    if not value:
        return min(default, MAX_WAIT_S)
    value = value.strip()
    if value.isdigit():
        return min(float(value), MAX_WAIT_S)
    try:
        when = email.utils.parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return min(default, MAX_WAIT_S)
    return min(max(0.0, when.timestamp() - time.time()), MAX_WAIT_S)


def _download(url: str, part: str, opener: Callable[..., object], attempts: int, log: Callable[[str], None]) -> None:
    delay = 5.0
    for attempt in range(1, attempts + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with opener(req, timeout=60) as resp, open(part, "wb") as out:  # type: ignore[attr-defined]
                while chunk := resp.read(1 << 20):
                    out.write(chunk)
            return
        except urllib.error.HTTPError as e:
            if e.code in (429, 503) and attempt < attempts:
                wait = retry_after_seconds(e.headers.get("Retry-After") if e.headers else None, delay)
                log(f"  HTTP {e.code}; waiting {wait:.0f} s as the server asks (attempt {attempt}/{attempts})")
                time.sleep(wait)
                delay *= 2
                continue
            raise
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if attempt < attempts:
                log(f"  {e}; retrying in {delay:.0f} s (attempt {attempt}/{attempts})")
                time.sleep(delay)
                delay *= 2
                continue
            raise


def fetch(
    keys: list[str] | None = None,
    dest: str | None = None,
    log: Callable[[str], None] = print,
    attempts: int = 5,
    opener: Callable[..., object] | None = None,
) -> list[str]:
    """Download (or re-check) the named materials into ``dest``. Returns their paths.

    A file already present is hashed and kept if it matches; otherwise it is downloaded again.
    """
    folder = materials_dir(dest)
    os.makedirs(folder, exist_ok=True)
    chosen = keys or list(MATERIALS)
    unknown = [k for k in chosen if k not in MATERIALS]
    if unknown:
        raise KeyError(f"unknown material(s) {', '.join(unknown)}; known: {', '.join(MATERIALS)}")
    open_url = opener or urllib.request.urlopen
    paths = []
    for k in chosen:
        m = MATERIALS[k]
        path = os.path.join(folder, m.filename)
        if os.path.exists(path):
            try:
                verify(path, m)
                log(f"{m.filename}: present, hashes match")
                paths.append(path)
                continue
            except HashMismatchError:
                log(f"{m.filename}: present but the hashes do not match; downloading it again")
        log(f"{m.filename}: downloading {m.bytes / 1e6:.1f} MB from {m.url}")
        part = path + ".part"
        try:
            _download(m.url, part, open_url, attempts, log)
            verify(part, m)
        except BaseException:
            if os.path.exists(part):
                os.remove(part)
            raise
        os.replace(part, path)
        log(f"{m.filename}: ok (sha256 {m.sha256[:16]}...)")
        paths.append(path)
    return paths


def path_for(key: str, dest: str | None = None) -> str:
    return os.path.join(materials_dir(dest), MATERIALS[key].filename)
