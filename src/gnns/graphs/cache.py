"""Disk cache of graphical lasso solves, shared by every construction, run and sweep.

At S&P 500 size one solve takes seconds to over a minute, and every `gnns train` run and
every sweep combination with the same estimate settings rebuilds the same windows; the
lead-lag construction solves the same windows as glasso_corr. The key hashes the solver's
input matrix (exact bytes), alpha, the number of returns, this module's VERSION and
sklearn's version, so a hit returns exactly what `glasso_precision` returned, and any
change of data, window, node set, settings or solver is a miss. Entries store the upper
triangle's nonzeros. Safe to delete at any time (`.cache/glasso/` at the repo root).
"""

import hashlib
import os
from pathlib import Path

import numpy as np
import sklearn

from gnns.config import ROOT
from gnns.graphs.stats import glasso_precision

CACHE_DIR = ROOT / ".cache" / "glasso"
VERSION = 1  # bump when glasso_precision's settings or algorithm change


def cached_precision(emp: np.ndarray, alpha: float, returns: int) -> tuple[np.ndarray, str]:
    """`glasso_precision(emp, alpha, returns)`, read from or written to the cache."""
    path = _path(emp, alpha, returns)
    if path.exists():
        with np.load(path, allow_pickle=False) as f:
            p = np.zeros((int(f["n"]), int(f["n"])))
            p[f["rows"], f["cols"]] = f["vals"]
            p[f["cols"], f["rows"]] = f["vals"]
            return p, str(f["solver"])
    p, solver = glasso_precision(emp, alpha, returns)
    rows, cols = np.nonzero(np.triu(p))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp.npz")
    np.savez(
        tmp,
        n=len(p),
        rows=rows.astype(np.int32),
        cols=cols.astype(np.int32),
        vals=p[rows, cols],
        solver=np.array(solver),
    )
    try:
        tmp.replace(path)  # atomic: a crash never leaves a half-written entry
    except PermissionError:
        # Windows won't replace a file another process has open; that process is reading
        # the same solve, already stored, so this copy isn't needed.
        tmp.unlink(missing_ok=True)
    return p, solver


def _path(emp: np.ndarray, alpha: float, returns: int) -> Path:
    h = hashlib.blake2b(digest_size=20)
    settings = f"v{VERSION}|sklearn {sklearn.__version__}|alpha {alpha!r}|returns {returns}"
    h.update(f"{settings}|{emp.shape}".encode())
    h.update(np.ascontiguousarray(emp, dtype=np.float64).tobytes())
    key = h.hexdigest()
    return CACHE_DIR / key[:2] / f"{key}.npz"
