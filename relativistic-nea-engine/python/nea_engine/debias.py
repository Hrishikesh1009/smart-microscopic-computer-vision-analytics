"""Star-catalogue debiasing (Eggl et al. 2020, Icarus 339, 113596).

The published corrections are relative to Gaia DR2. Astrometry already reduced
against a Gaia catalogue (DR2, EDR3, DR3) is left unchanged.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from . import ingest

# ADES astCat name -> MPC one-letter code, from the MPC catalogue-code table.
CATALOG_CODE = {
    "USNOA1": "a", "USNOSA1": "b", "USNOA2": "c", "USNOSA2": "d", "UCAC1": "e", "Tyc2": "g", "GSC1.1": "i",
    "GSC1.2": "j", "ACT": "l", "GSCACT": "m", "SDSS8": "n", "USNOB1": "o", "PPM": "p", "UCAC4": "q",
    "UCAC2": "r", "PPMXL": "t", "UCAC3": "u", "NOMAD": "v", "CMC14": "w", "2MASS": "L", "SDSS7": "N",
    "CMC15": "Q", "SSTRC4": "R", "URAT1": "S", "Gaia1": "U", "UCAC5": "Y",
}
NSIDE = 64


def ang2pix_ring(ra: float, dec: float, nside: int = NSIDE) -> int:
    """HEALPix RING-scheme pixel index (Gorski et al. 2005)."""
    z = np.sin(dec)
    za = abs(z)
    tt = (ra % (2 * np.pi)) / (np.pi / 2)  # [0, 4)
    npix = 12 * nside * nside
    if za <= 2.0 / 3.0:
        t1 = nside * (0.5 + tt)
        t2 = nside * z * 0.75
        jp = int(t1 - t2)
        jm = int(t1 + t2)
        ir = nside + 1 + jp - jm
        kshift = 1 - (ir & 1)
        ip = (jp + jm - nside + kshift + 1) // 2
        ip %= 4 * nside
        return 2 * nside * (nside - 1) + (ir - 1) * 4 * nside + ip
    tp = tt - int(tt)
    tmp = nside * np.sqrt(3 * (1 - za))
    jp = int(tp * tmp)
    jm = int((1.0 - tp) * tmp)
    ir = jp + jm + 1
    ip = int(tt * ir) % (4 * ir)
    if z > 0:
        return 2 * ir * (ir - 1) + ip
    return npix - 2 * ir * (ir + 1) + ip


@lru_cache(maxsize=1)
def _table() -> tuple[dict[str, int], np.ndarray]:
    path = ingest.fetch_debias()
    letters: list[str] = []
    rows = []
    with open(path) as f:
        for line in f:
            if line.startswith("!"):
                parts = line[1:].split()
                if len(parts) > 10 and all(len(p) == 1 for p in parts):
                    letters = parts
                continue
            if line.strip():
                rows.append(np.fromstring(line, sep=" "))
    data = np.vstack(rows)
    if data.shape != (12 * NSIDE * NSIDE, 4 * len(letters)):
        raise ValueError(f"unexpected debias table shape {data.shape} for {len(letters)} catalogues")
    return {c: i for i, c in enumerate(letters)}, data


def correction(astcat: str | None, ra: float, dec: float, jyear: float) -> tuple[float, float]:
    """(dRA*cos(dec), dDec) in arcsec to SUBTRACT from an observation."""
    code = CATALOG_CODE.get(astcat or "")
    if code is None:
        return 0.0, 0.0
    index, data = _table()
    col = index.get(code)
    if col is None:
        return 0.0, 0.0
    d_ra, d_dec, pm_ra, pm_dec = data[ang2pix_ring(ra, dec), 4 * col:4 * col + 4]
    dt = jyear - 2000.0
    return float(d_ra + dt * pm_ra / 1000.0), float(d_dec + dt * pm_dec / 1000.0)
