"""Persistent cache for one manifest asset. Never replaces an existing USDZ."""
import fcntl
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
import zipfile
from .common import digest, require, one




def manifest_id(path):
    import yaml
    m = yaml.safe_load(Path(path).read_text())
    item = one(m["scenes"], "manifest scene")
    u = str(item["source"]["usdz_uuid"])
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,159}", u), "Invalid asset id")
    return u


def check(path, expected=None, deep=False):
    require(path.is_file() and path.stat().st_size > 0, "Asset missing or empty")
    with zipfile.ZipFile(path) as z:
        require(any(e.filename.lower().endswith((".usd", ".usdc", ".usda")) and e.file_size
                    for e in z.infolist()), "No USD layer found in asset")
        if deep:
            require(z.testzip() is None, "Asset CRC failure")
    sha = digest(path)
    require(not expected or sha == expected.lower(), "Asset checksum mismatch")
    return sha


def ensure(manifest, root, source=None, fetch=None, expected=None, deep=False):
    """Resolve by asset UUID. Fetch helper, when explicitly provided, accepts UUID and temp path."""
    uid = manifest_id(manifest)
    root = Path(root).expanduser().absolute()
    require(not (source and fetch), "Choose a local source OR a fetch helper")
    root.mkdir(parents=True, exist_ok=True)
    require(root.is_dir(), "Cache is not a directory")
    dst = root/(uid+".usdz")
    # Keep lock files on disk so two waiting writers never lock different inodes.
    lock_path = root/("."+uid+".lock")
    with lock_path.open("rb" if lock_path.exists() else "a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        origin = "HIT"
        if not os.path.lexists(dst):
            possible = [x for x in root.rglob(uid+".usdz") if x.is_file() and not any(".partial-" in part for part in x.parts)]
            if possible:
                dst = one(possible, "cached UUID match")
            else:
                require(source or fetch, "Cache miss. Supply --source or --fetch-helper on the cache command.")
                with TemporaryDirectory(dir=root, prefix="."+uid+".partial-") as td:
                    tmp = Path(td)/(uid+".usdz")
                    if source:
                        src = Path(source).expanduser()
                        require(src.name == dst.name or expected, "Wrong filename. Require trusted hash for a renamed asset.")
                        require(src.is_file(), "Invalid local source")
                        shutil.copyfile(src, tmp)
                        origin = "LOCAL_IMPORT"
                    else:
                        helper = Path(fetch).resolve(strict=True)
                        require(helper.is_file() and os.access(helper, os.X_OK), "Helper not executable")
                        subprocess.run([str(helper), uid, str(tmp)], check=True, shell=False)
                        origin = "FETCH"
                    require(not tmp.is_symlink(), "Fetcher must produce a local file")
                    sha = check(tmp, expected, True)
                    with tmp.open("rb") as data:
                        os.fsync(data.fileno())
                    # Publish on the same filesystem, refusing any concurrently created destination.
                    try:
                        os.link(tmp, dst)
                    except OSError as e:
                        import errno
                        if e.errno not in (errno.EPERM, errno.EOPNOTSUPP, errno.ENOSYS):
                            raise
                        # Some external disks cannot hardlink. Linux renameat2 with RENAME_NOREPLACE.
                        import ctypes
                        libc = ctypes.CDLL(use_errno=True)
                        fn = libc.renameat2
                        if fn(-100, os.fsencode(tmp), -100, os.fsencode(dst), 1):
                            raise OSError(ctypes.get_errno(), "Cannot publish cache entry safely")
        require(dst.resolve(strict=True).is_relative_to(root.resolve()), "Asset outside the cache root")
        if origin == "HIT":
            sha = check(dst, expected, deep)
        return dict(asset=uid, path=str(dst.resolve()), sha256=sha, size=dst.stat().st_size, origin=origin)
