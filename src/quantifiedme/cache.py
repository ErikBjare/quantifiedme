"""On-disk caching.

``memory`` (joblib) caches a function's result keyed on the function's code and
its arguments. So a cached function must take everything its result depends on
as arguments: if it reads a file or the config itself, the cache goes stale when
those change. Pass a :func:`files_fingerprint` or a :func:`joblib.hash` of the
data instead. Entries are never evicted; everything under ``cache_dir`` is safe
to delete (it is recomputed on demand).
"""

import gzip
import hashlib
import os
import pickle
import tempfile
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import TypeVar

from joblib import Memory

T = TypeVar("T")

cache_dir = Path("~/.cache/quantifiedme").expanduser()

memory = Memory(location=cache_dir, verbose=0)


def files_fingerprint(paths: Iterable[Path]) -> str:
    """Hash of the paths, sizes and mtimes of files, for use as a cache key."""
    h = hashlib.sha256()
    for p in sorted(paths):
        st = p.stat()
        h.update(f"{p}\0{st.st_size}\0{st.st_mtime_ns}\n".encode())
    return h.hexdigest()


def cached_pickle(
    prefix: str,
    key: str,
    compute: Callable[[], T],
    *,
    directory: Path | None = None,
) -> T:
    """Single-version atomic gzipped pickle cache that evicts stale files for ``prefix``.

    Unlike unbounded ``joblib.Memory`` caches, keeping only the current ``key``
    per ``prefix`` bounds disk usage to a single compact derived artifact.
    """
    base = directory if directory is not None else cache_dir
    path = base / f"{prefix}-{key}.pickle.gz"
    if path.exists():
        try:
            with gzip.open(path, "rb") as f:
                return pickle.load(f)
        except Exception:
            path.unlink(missing_ok=True)

    value = compute()
    base.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=base, prefix=f"{path.name}.", suffix=".tmp")
    try:
        with (
            os.fdopen(fd, "wb") as raw_f,
            gzip.GzipFile(filename="", mode="wb", fileobj=raw_f, compresslevel=3) as gz,
        ):
            pickle.dump(value, gz, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise

    for stale in base.glob(f"{prefix}-*.pickle*"):
        if stale != path and stale.suffix in (".pickle", ".gz"):
            stale.unlink(missing_ok=True)
    return value
