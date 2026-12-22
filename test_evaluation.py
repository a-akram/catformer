"""
Tests for the evaluation stage (src/cat_finder/evaluation).

Uses a stand-in network that returns chosen predictions, so the right answer is
known. Covers: padding between events of different sizes, the number of events
evaluated, units, and the matching (found, clone, fake).

Usage:
    python test_evaluation.py
"""
import pandas as pd
import torch
from torch_geometric.data import Data

from cat_finder.evaluation import metrics
from cat_finder.evaluation.gnn_evaluation import Evaluation

COORD_DIM = 3


def event(n_per_object, evt_id):
    """An event with n_per_object[k] hits of object k (0 = background). x holds the prediction.

    Object k is clustered at latent (k, 0, 0): object 0 at the origin, where
    to_dense_batch also puts its padding."""
    obj = torch.cat([torch.full((n,), float(k)) for k, n in enumerate(n_per_object)])
    y = torch.zeros(len(obj), 9)
    y[:, 0], y[:, 1] = obj > 0, obj
    y[:, 2], y[:, 8] = obj, 1.0  # px = object number, charge +
    beta = torch.zeros(len(obj))
    for k in range(len(n_per_object)):
        if n_per_object[k]:
            beta[(obj == k).nonzero()[0]] = 0.9
    pred = torch.cat([beta[:, None], obj[:, None], torch.zeros(len(obj), 2), y[:, 2:]], dim=1)
    return Data(x=pred, y=y, evt_id=torch.tensor([evt_id]), file_idx=torch.tensor([0]))


def evaluate(events, **kwargs):
    ev = Evaluation.__new__(Evaluation)  # skip loading a trained run
    ev.net, ev.device = (lambda x, batch: x), "cpu"
    ev.config = {"model": {"coord_dim": COORD_DIM}}
    ev.gd, ev.source_files = events, ["a.csv"]
    ev.unscale = [lambda v: 100 * v] * 6
    ev.evaluate_minimal_dataset(radius=0.7, hit_radius=0.3, min_hit_num=7, **kwargs)
    ev.summarise()
    return ev


def test_padding():
    """Results do not depend on which events share a batch."""
    events = [event([20, 10, 12], 1), event([300, 40], 2)]
    batched, single = evaluate(events, batch_size=2), evaluate(events, batch_size=1)
    pd.testing.assert_frame_equal(batched.df, single.df)
    background = batched.df[(batched.df.event == 0) & (batched.df.matched_obj == 0)].iloc[0]
    assert (background.matched_hit_num, background.true_hit_num) == (20, 20), background
    print("padding: same results batched and one event at a time")


def test_all_events():
    """All events by default, more than the former limit of 1000."""
    events = [event([0, 10], i) for i in range(1100)]
    ev = evaluate(events)
    assert ev.n_events == 1100 and ev.df.event.nunique() == 1100 and len(ev.truth) == 1100
    assert evaluate(events, test_size=5).n_events == 5
    print("events: all evaluated by default, test_size limits them")


def test_perfect():
    """A perfect prediction finds every track, in CSV units; background is a fake."""
    ev = evaluate([event([20, 10, 12], 1)])
    s = ev.summary
    assert s["track efficiency"] == s["hit purity, mean"] == s["hit efficiency, mean"] == s["charge correct"] == 1
    assert s["relative pt error, median"] == 0
    assert ev.truth.px.tolist() == ev.truth.pred_px.tolist() == [100.0, 200.0]
    assert ev.truth.hits.tolist() == [10, 12]
    assert ev.df.status.value_counts().to_dict() == {"matched": 2, "fake": 1}
    print("perfect prediction: efficiency 1, truth and prediction in CSV units")


def test_matching():
    """Best match, clone, impure fake and a lost track."""
    zero = {name: 0.0 for name in metrics.PARAMETERS}
    truth = pd.DataFrame([{"event": 0, "objidx": k, "hits": 40, **zero, "px": 1.0} for k in (1, 2, 3)])
    predicted = pd.DataFrame(
        [{"event": 0, "matched_obj": float(o), "purity": p, "efficiency": e, **zero, "px": 1.0}
         for o, p, e in [(1, 0.9, 0.3), (1, 0.9, 0.6), (2, 0.5, 0.9), (3, 0.9, 0.8)]]
    )
    predicted, truth = metrics.match_tracks(predicted, truth)
    assert predicted.status.tolist() == ["clone", "matched", "fake", "matched"]
    assert truth.found.tolist() == [True, False, True]
    s = metrics.summarise(predicted, truth, 1)
    assert abs(s["track efficiency"] - 2 / 3) < 1e-9 and s["fake rate"] == s["clone rate"] == 0.25
    assert abs(s["track efficiency, >= 75% of hits"] - 1 / 3) < 1e-9
    print("matching: best match, clone, fake and lost track")


def test_no_tracks():
    """A model that finds nothing gives efficiency 0, not a crash."""
    silent = event([20, 10], 1)
    silent.x[:, 0] = 0.0
    ev = evaluate([silent])
    assert len(ev.df) == 0 and ev.summary["track efficiency"] == 0
    print("no predicted tracks: efficiency 0")


def main():
    for test in (test_padding, test_all_events, test_perfect, test_matching, test_no_tracks):
        test()
    print("\nAll evaluation tests passed.")


if __name__ == "__main__":
    main()
