"""Pre-fit weighting of optical astrometry (blueprint section 8.1).

Sigma values are from Vereš, Farnocchia, Chesley & Chamberlin (2017), Icarus
296, 139 (arXiv:1703.03479), Tables 2-5. They apply when a record carries no
formal rmsRA / rmsDec. Records flagged by the observer are kept, never deleted,
and de-weighted.

MPC observing notes are case-sensitive: T = time uncertain, P = position
uncertain, f = involved with an emulsion, plate or CCD flaw. (t = trailed image,
p = poor image and F = faint image are different codes.)
"""
from __future__ import annotations

# Table 2: (station, change date as decimal year, sigma before, sigma after).
EPOCH_DEPENDENT = {"703": (2014.0, 1.0, 0.8), "691": (2003.0, 0.6, 0.5), "644": (2003.67, 0.6, 0.4)}
# Table 3: most active CCD surveys.
SURVEYS = {"704": 1.0, "G96": 0.5, "F51": 0.2, "G45": 0.6, "699": 0.8, "D29": 0.75, "C51": 1.0, "E12": 0.75,
           "608": 0.6, "J75": 1.0}
# Table 4: selected NEO follow-up observers, any catalogue.
FOLLOW_UP = {"645": 0.3, "673": 0.3, "689": 0.5, "950": 0.5, "H01": 0.3, "J04": 0.4, "W84": 0.5}
LCO = ("K91", "K92", "K93", "Q63", "Q64", "V37", "W85", "W86", "W87", "E10", "F65")
FLAG_CODES = "TPf"
FLAG_INFLATION = (1.0, 3.0, 5.0)  # for 0, 1 and 2 or more flags
NIGHT_BATCH = 4                   # positions per night before de-weighting


def _catalogue_rule(stn: str, cat: str) -> float | None:
    """Table 4 entries that depend on the reference catalogue (ADES astCat)."""
    gaia = cat.startswith("Gaia")
    if stn == "568":
        if gaia:
            return 0.1
        if cat == "PPMXL":
            return 0.2
        if cat.startswith("USNOB"):
            return 0.5
    if stn in ("T09", "T12", "T14") and gaia:
        return 0.1
    if stn == "Y28" and (gaia or cat == "PPMXL"):
        return 0.3
    if stn in ("G83", "309"):
        if gaia:
            return 0.2
        if cat in ("UCAC4", "PPMXL"):
            return 0.3
    return None


def veres_sigma(stn: str, astcat: str | None, mode: str | None, year: float, *, spacecraft: bool = False) -> float:
    """1-sigma per coordinate, arcsec, for a record without formal uncertainties."""
    mode = (mode or "").upper()
    if mode == "PHO":  # Table 5: photographic, by epoch
        return 10.0 if year < 1890 else (5.0 if year < 1950 else 2.5)
    fixed = {"OCC": 0.2, "MER": 0.5, "ENC": 0.75, "MIC": 2.0}
    if mode in fixed:
        return fixed[mode]
    cat = astcat or ""
    rule = _catalogue_rule(stn, cat)
    if rule is not None:
        return rule
    if stn in EPOCH_DEPENDENT:
        change, before, after = EPOCH_DEPENDENT[stn]
        return before if year < change else after
    if stn in SURVEYS:
        return SURVEYS[stn]
    if stn in FOLLOW_UP:
        return FOLLOW_UP[stn]
    if stn in LCO:
        return 0.4
    if spacecraft:
        return 1.5
    return 1.0 if cat and cat != "UNK" else 1.5


def flags(notes: str | None) -> str:
    """The de-weighting codes present in an ADES notes field."""
    return "".join(c for c in FLAG_CODES if c in (notes or ""))


def flag_inflation(notes: str | None) -> float:
    return FLAG_INFLATION[min(len(flags(notes)), 2)]


def night_inflation(count: int) -> float:
    """Correlated errors within one night's batch from one station."""
    return max(1.0, (count / NIGHT_BATCH) ** 0.5)
