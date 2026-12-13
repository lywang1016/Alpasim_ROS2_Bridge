# SPDX-License-Identifier: Apache-2.0
"""NuRec version lookup and bounded random reads. Use only in the simulation interpreter."""

import io
import os
import re
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path

MIB = 1024 * 1024


class AuditError(ValueError):
    """Diagnostics without request credentials."""


REPO = "nvidia/PhysicalAI-Autonomous-Vehicles-NuRec"
COMMITS = {
    "26.01": "ebbb8d5b433bcf072451a55e3d8b86c5ed7a9396",
    "26.04": "5fe7a149b40ee83a2d3e09f7fe5dc2f217cabe11",
}
MAX_TRANSFER = 32 * MIB


def filename(row):
    uid = row["scene_id"].removeprefix("clipgt-")
    return f"sample_set/{row['revision']}_release/{uid}/{uid}.usdz"


class RangeReader(io.RawIOBase):
    """Expose a seekable, read-only archive. Never silently accept a full HTTP response."""

    def __init__(self, row, token=None):
        super().__init__()
        commit = COMMITS[row["revision"]]
        self.url = (
            f"https://huggingface.co/datasets/{REPO}/resolve/{commit}/{filename(row)}"
        )
        self.token = token
        self.cursor = self.nbytes = self.requests = 0
        self.size = None
        self.cache = []
        self._fetch(0, 4095)

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.cursor

    def seek(self, offset, whence=0):
        pos = (0, self.cursor, self.size)[whence] + offset
        if pos < 0:
            raise OSError("negative seek")
        self.cursor = pos
        return pos

    def _fetch(self, start, stop):
        if self.nbytes + stop - start + 1 > MAX_TRANSFER or self.requests >= 80:
            raise AuditError("range_budget")
        for attempt in range(3):
            headers = {
                "Range": f"bytes={start}-{stop}",
                "Accept-Encoding": "identity",
                "User-Agent": "jepa-map-audit/1.0",
            }
            req = urllib.request.Request(self.url, headers=headers)
            # Never forward the HF token to the storage host during redirect.
            if self.token:
                req.add_unredirected_header("Authorization", "Bearer " + self.token)
            self.requests += 1
            try:
                with urllib.request.urlopen(req, timeout=35) as response:
                    if response.status != 206:
                        raise AuditError("range_not_supported")
                    cr = re.fullmatch(
                        r"bytes (\d+)-(\d+)/(\d+)",
                        response.headers.get("Content-Range", ""),
                    )
                    if not cr:
                        raise AuditError("bad_content_range")
                    a, b, n = map(int, cr.groups())
                    if (
                        a != start
                        or b != min(stop, n - 1)
                        or n <= 0
                        or self.size is not None
                        and self.size != n
                    ):
                        raise AuditError("bad_content_range")
                    self.size = n
                    data = response.read(b - a + 2)
                    self.nbytes += len(data)
                    if len(data) != b - a + 1:
                        raise AuditError("short_range")
                    self.cache.append((a, data))
                    return
            except urllib.error.HTTPError as e:
                code = e.code
                e.close()
                if code not in (408, 429, 500, 502, 503, 504) or attempt == 2:
                    raise AuditError("HTTP_" + str(code)) from None
            except (OSError, EOFError):
                if attempt == 2:
                    raise AuditError("transport_error") from None
            time.sleep(1 + 2 * attempt)

    def read(self, size=-1):
        if size is None or size < 0:
            size = max(0, self.size - self.cursor)
        end = min(self.size, self.cursor + size)
        if end - self.cursor > MAX_TRANSFER:
            raise AuditError("range_budget")
        out = bytearray()
        while self.cursor < end:
            for base, data in reversed(self.cache):
                if base <= self.cursor < base + len(data):
                    piece = data[self.cursor - base : end - base]
                    self.cursor += len(piece)
                    out.extend(piece)
                    break
            else:
                # Read adjacent members together. Avoid pulling distant images or weights.
                if self.size - self.cursor <= 128 * 1024:
                    a, b = max(0, self.size - 128 * 1024), self.size - 1
                else:
                    a = self.cursor
                    b = min(self.size, max(end, a + 512 * 1024)) - 1
                self._fetch(a, b)
        return bytes(out)


def cached_sources(row, args):
    artifact = row["artifact_uuid"] + ".usdz"
    for p in [args.project / "data/nre-artifacts/all-usdzs"] + args.usdz_dir:
        if (p / artifact).is_file():
            yield "artifact_uuid", p / artifact
    # Match the exact HF snapshot, never an ambiguous basename or mutable 'main'.
    roots = [
        *args.hub,
        Path.home() / "data/huggingface/hub",
        Path.home() / ".cache/huggingface/hub",
        args.project / ".local/huggingface/hub",
    ]
    try:
        import huggingface_hub.constants as constants

        roots.insert(0, Path(constants.HF_HUB_CACHE))
    except ImportError:
        pass
    for hub in dict.fromkeys(roots):
        p = (
            hub
            / ("datasets--" + REPO.replace("/", "--"))
            / "snapshots"
            / COMMITS[row["revision"]]
            / filename(row)
        )
        if p.is_file():
            yield "hf_snapshot", p


@contextmanager
def source(record, args):
    row = dict(
        scene_id=record["scene_id"],
        artifact_uuid=record["artifact_uuid"],
        revision=record["hf_revision"],
    )
    for origin, path in cached_sources(row, args):
        yield path, origin
        return
    if args.offline or os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    ):
        raise AuditError("offline_cache_miss")
    from huggingface_hub import get_token

    token = get_token()
    if not token:
        raise AuditError("HF_login_required")
    with RangeReader(row, token) as stream:
        yield stream, "range"
