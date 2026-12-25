"""Streaming media fingerprints shared by durable analysis jobs."""

from hashlib import sha256
from pathlib import Path
from threading import Event

from core.file_stamp import media_stamp as media_stamp
from core.jobs.commits import StaleJobResult


class FingerprintCancelled(Exception):
    pass


class MediaFingerprints:
    def __init__(self, cancel: Event) -> None:
        self.cancel = cancel
        self._cache: dict[Path, tuple[tuple[int, ...], dict]] = {}

    def get(self, media: Path | None) -> dict | None:
        if media is None or (stamp := media_stamp(media)) is None:
            return None
        cached = self._cache.get(media)
        if cached is not None and cached[0] == stamp:
            return cached[1]
        digest = sha256()
        with media.open("rb") as stream:
            while block := stream.read(1024 * 1024):
                if self.cancel.is_set():
                    raise FingerprintCancelled()
                digest.update(block)
        if media_stamp(media) != stamp:
            raise StaleJobResult("Media changed during fingerprinting")
        value = {"stamp": list(stamp), "sha256": digest.hexdigest()}
        self._cache[media] = (stamp, value)
        return value
