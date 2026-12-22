"""Track-finding metrics: match predicted tracks to the true ones and summarise.

A predicted track is matched to the true track that most of its hits belong to
if its hit purity (share of its hits from that track) is at least min_purity and
its hit efficiency (share of that track's hits it holds) exceeds
min_efficiency. The match with the highest hit efficiency represents a true
track, further ones are clones; predictions without a match are fakes.
"""
import numpy as np
import pandas as pd

MIN_PURITY = 0.66
MIN_EFFICIENCY = 0.05
HIGH_EFFICIENCY = 0.75
PARAMETERS = ["px", "py", "pz", "vx", "vy", "vz", "charge"]


def match_tracks(predicted, truth, min_purity=MIN_PURITY, min_efficiency=MIN_EFFICIENCY):
    """Return (predicted, truth) with the matching added.

    predicted gains ``status`` (matched, clone, fake); truth gains ``found`` and,
    for found tracks, purity, efficiency and the predicted parameters (pred_*).
    """
    predicted = predicted.copy()
    good = (
        (predicted.matched_obj > 0)
        & (predicted.purity >= min_purity)
        & (predicted.efficiency > min_efficiency)
    )
    ranked = predicted[good].sort_values("efficiency", ascending=False, kind="stable")
    best = ranked.drop_duplicates(["event", "matched_obj"])
    predicted["status"] = np.where(good, "clone", "fake")
    predicted.loc[best.index, "status"] = "matched"

    best = best[["event", "matched_obj", "purity", "efficiency", *PARAMETERS]].rename(
        columns={"matched_obj": "objidx", **{name: f"pred_{name}" for name in PARAMETERS}}
    )
    truth = truth.merge(best, on=["event", "objidx"], how="left")
    truth["found"] = truth.purity.notna()
    return predicted, truth


def summarise(predicted, truth, n_events):
    """Headline numbers of matched tables (see match_tracks), as a Series."""
    pt = np.hypot(truth.px, truth.py)
    prompt = np.sqrt(truth.vx**2 + truth.vy**2 + truth.vz**2) < 1e-3  # cm
    found = truth[truth.found]
    pt_error = (np.hypot(found.pred_px, found.pred_py) / pt[truth.found] - 1).abs()
    vertex_error = np.sqrt(sum((found[f"pred_{v}"] - found[v]) ** 2 for v in ("vx", "vy", "vz")))
    return pd.Series(
        {
            "events": n_events,
            "true tracks": len(truth),
            "predicted tracks": len(predicted),
            "track efficiency": truth.found.mean(),
            "track efficiency, prompt": truth.found[prompt].mean(),
            "track efficiency, displaced": truth.found[~prompt].mean(),
            "track efficiency, pt < 0.4 GeV": truth.found[pt < 0.4].mean(),
            f"track efficiency, >= {HIGH_EFFICIENCY:.0%} of hits": (truth.efficiency >= HIGH_EFFICIENCY).mean(),
            "fake rate": (predicted.status == "fake").mean(),
            "clone rate": (predicted.status == "clone").mean(),
            "hit purity, mean": found.purity.mean(),
            "hit efficiency, mean": found.efficiency.mean(),
            "relative pt error, median": pt_error.median(),
            "vertex error / cm, median, prompt": vertex_error[prompt[truth.found]].median(),
            "vertex error / cm, median, displaced": vertex_error[~prompt[truth.found]].median(),
            "charge correct": ((found.pred_charge > 0.5) == (found.charge > 0.5)).mean(),
        },
        name="value",
        dtype=float,
    )
