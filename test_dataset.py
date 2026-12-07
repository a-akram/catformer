"""
Tests for the data stage and the dataset (src/cat_finder/training/dataset.py).

Uses the example CSV in paper_dataset/ and temporary directories; nothing is
written into the repo. Covers: equivalence with the original CDCDataset (via a
saved reference), file layouts, filters, the split, settings guards, loaders
and error paths.

Usage:
    python test_dataset.py
"""
import contextlib
import copy
import io
import json
import os
import shutil
import tempfile

import numpy as np
import pandas as pd
import torch

from cat_finder.training import dataset as ds
from cat_finder.training import utils

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, "paper_dataset", "cdchits.csv")
REFERENCE = os.path.join(HERE, "test_data", "cdcdataset_reference.npz")
BASE = utils.load_config(os.path.join(HERE, "config", "config.yaml"))["dataset"]


def quiet(fn, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


def csv_dir(tmp, name, frames=None):
    """A CSV directory: the example file, or ``{filename: DataFrame}``."""
    path = os.path.join(tmp, name)
    os.makedirs(path)
    if frames is None:
        shutil.copy(CSV, path)
    for filename, frame in (frames or {}).items():
        frame.to_csv(os.path.join(path, filename), index=False)
    return path


def prepare(tmp, name, input_dir, workers=1, **settings):
    cfg = {**copy.deepcopy(BASE), "input_dir": input_dir, "data_dir": os.path.join(tmp, name), **settings}
    quiet(ds.prepare, cfg, workers=workers, log=lambda *_: None)
    return cfg


def events(cfg, split):
    return ds.CDCEvents(cfg["data_dir"], split, cfg)


def all_events(cfg):
    """{evt_id: Data} over the three splits."""
    return {int(e.evt_id): e for s in ds.SPLITS for e in events(cfg, s)}


def expect_error(kind, text, fn, *args, **kwargs):
    try:
        quiet(fn, *args, **kwargs)
    except kind as err:
        assert text in str(err), f"expected '{text}' in: {err}"
        return
    raise AssertionError(f"expected {kind.__name__} mentioning '{text}'")


def test_equivalence(tmp):
    """Every event is bit-identical to what the original CDCDataset produced."""
    ref = np.load(REFERENCE)
    settings = json.loads(str(ref["settings"]))
    cfg = prepare(tmp, "eq", csv_dir(tmp, "eq_csv"), min_hits=0, **settings)
    got = all_events(cfg)
    assert sorted(got) == sorted(ref["evt_id"].tolist())
    for i, evt_id in enumerate(ref["evt_id"]):
        a, b = ref["ptr"][i], ref["ptr"][i + 1]
        assert torch.equal(got[int(evt_id)].x, torch.from_numpy(ref["x"][a:b])), evt_id
        assert torch.equal(got[int(evt_id)].y, torch.from_numpy(ref["y"][a:b])), evt_id
    print(f"equivalence: {len(got)} events bit-identical to the CDCDataset reference")


def test_layouts(tmp):
    """Chunk size, number of CSVs and workers do not change any event."""
    frame = pd.read_csv(CSV)
    base = all_events(prepare(tmp, "lay_base", csv_dir(tmp, "lay_csv")))
    two = csv_dir(tmp, "lay_two", {"a.csv": frame[frame.evt_id <= 5], "b.csv": frame[frame.evt_id > 5]})
    variants = {
        "one event per file": prepare(tmp, "lay_1", csv_dir(tmp, "lay_csv1"), events_per_file=1),
        "two CSVs, two workers": prepare(tmp, "lay_2", two, workers=2),
    }
    for name, cfg in variants.items():
        other = all_events(cfg)
        assert sorted(other) == sorted(base), name
        for k in base:
            assert torch.equal(other[k].x, base[k].x) and torch.equal(other[k].y, base[k].y), name
    n_files = len([f for f in os.listdir(os.path.join(variants["one event per file"]["data_dir"], "train")) if f.endswith(".pt")])
    assert n_files == len(events(variants["one event per file"], "train"))
    assert events(variants["two CSVs, two workers"], "train").source_files == ["a.csv", "b.csv"]
    print("layouts: chunk size, CSV count and workers leave the events unchanged")


def test_filters(tmp):
    """Events without signal tracks and below min_hits are dropped; max_events caps."""
    frame = pd.read_csv(CSV)
    sizes = frame.groupby("evt_id").size()
    noise = frame[frame.evt_id == 1].assign(evt_id=99, objidx=0, is_signal=0)
    data = csv_dir(tmp, "filt_csv", {"cdchits.csv": pd.concat([frame, noise])})

    kept = all_events(prepare(tmp, "filt_all", data, min_hits=0, split=[0.5, 0.25, 0.25]))
    assert 99 not in kept and len(kept) == 12
    cut = int(sizes.median())
    kept = all_events(prepare(tmp, "filt_min", data, min_hits=cut, split=[0.5, 0.25, 0.25]))
    assert sorted(kept) == sorted(sizes.index[sizes >= cut].tolist())
    kept = all_events(prepare(tmp, "filt_max", data, min_hits=0, max_events=8, split=[0.5, 0.25, 0.25]))
    assert len(kept) == 8
    print("filters: no-signal events, min_hits and max_events")


def test_split(tmp):
    """Disjoint and complete, reproducible with the seed, count form, empty-split error."""
    data = csv_dir(tmp, "split_csv")
    cfg = prepare(tmp, "split_a", data, min_hits=0)
    ids = {s: sorted(int(e.evt_id) for e in events(cfg, s)) for s in ds.SPLITS}
    assert [len(ids[s]) for s in ds.SPLITS] == [9, 1, 2]
    assert sorted(sum(ids.values(), [])) == list(range(1, 13))
    again = prepare(tmp, "split_b", data, min_hits=0)
    assert ids == {s: sorted(int(e.evt_id) for e in events(again, s)) for s in ds.SPLITS}
    other = prepare(tmp, "split_c", data, min_hits=0, seed=5)
    assert ids != {s: sorted(int(e.evt_id) for e in events(other, s)) for s in ds.SPLITS}
    counts = prepare(tmp, "split_d", data, min_hits=0, split=[5, 2, 3])
    assert [len(events(counts, s)) for s in ds.SPLITS] == [5, 2, 3]
    expect_error(ValueError, "leaves train or validation empty", prepare, tmp, "split_e", data, split=[1.0, 0.0, 0.0])
    print("split: disjoint, complete, seeded, count form, empty split refused")


def test_guards(tmp):
    """Readers refuse missing or mismatched data; prepare refuses to overwrite silently."""
    data = csv_dir(tmp, "guard_csv")
    cfg = prepare(tmp, "guard", data)
    for key, value in (("scaling", {**BASE["scaling"], "cdchit_adc": [500, 0]}), ("min_hits", 0), ("seed", 5)):
        expect_error(RuntimeError, key, ds.CDCEvents, cfg["data_dir"], "train", {**cfg, key: value})
    expect_error(FileNotFoundError, "Run training/prepare_data.py", ds.CDCEvents, os.path.join(tmp, "none"), "train")
    expect_error(FileExistsError, "--overwrite", ds.prepare, cfg, log=lambda *_: None)
    quiet(ds.prepare, {**cfg, "seed": 5}, overwrite=True, log=lambda *_: None)
    assert len(events({**cfg, "seed": 5}, "train")) == 9

    # the dataset/ layout: CSVs in data_dir/input_data/, outputs next to them
    root = os.path.join(tmp, "guard_layout")
    inputs = os.path.join(root, "input_data")
    os.makedirs(inputs)
    shutil.copy(CSV, inputs)
    layout = {**cfg, "input_dir": inputs, "data_dir": root}
    quiet(ds.prepare, layout, log=lambda *_: None)
    quiet(ds.prepare, layout, overwrite=True, log=lambda *_: None)
    assert os.listdir(inputs) == ["cdchits.csv"] and len(events(layout, "train")) == 9
    print("guards: settings mismatch, missing data and silent overwrite are refused; input CSVs survive --overwrite")


def test_loaders(tmp):
    """Fixed-size and hit-budget batches cover every event once, with worker processes."""
    cfg = prepare(tmp, "load", csv_dir(tmp, "load_csv"), min_hits=0)
    train = events(cfg, "train")
    config = {"train": {"batch_size": 4, "num_workers": 2}, "val": {"batch_size": 4, "num_workers": 0}}
    for max_hits in (None, 1500):
        config["train"]["max_hits_per_batch"] = max_hits
        seen = []
        for batch in ds.make_loader(train, config, "val", training=False):
            seen += batch.evt_id.tolist()
            if max_hits:
                assert batch.num_nodes <= max_hits or batch.num_graphs == 1
        assert sorted(seen) == sorted(int(e.evt_id) for e in train), max_hits
    seen = [i for b in ds.make_loader(train, {**config, "train": {**config["train"], "max_hits_per_batch": None}}, "train", True) for i in b.evt_id.tolist()]
    assert len(seen) == 8 and len(set(seen)) == 8  # drop_last with 9 events, batch 4
    print("loaders: fixed-size and hit-budget batches, worker processes")


def test_errors(tmp):
    """Bad inputs fail with a message naming the problem."""
    frame = pd.read_csv(CSV)
    missing = csv_dir(tmp, "err_missing", {"cdchits.csv": frame.drop(columns="cdchit_adc")})
    expect_error(ValueError, "cdchit_adc", prepare, tmp, "e1", missing)
    bad = frame.copy()
    bad.loc[5, "cdchit_tdc"] = np.nan
    expect_error(ValueError, "non-finite", prepare, tmp, "e2", csv_dir(tmp, "err_nan", {"cdchits.csv": bad}))
    expect_error(FileNotFoundError, "No .csv files", prepare, tmp, "e3", csv_dir(tmp, "err_empty", {}))
    expect_error(ValueError, "truth must be", prepare, tmp, "e4", csv_dir(tmp, "err_truth"), truth=BASE["truth"][1:])
    print("errors: missing column, non-finite value, no CSVs, wrong truth layout")


def main():
    with tempfile.TemporaryDirectory() as tmp:
        for test in (test_equivalence, test_layouts, test_filters, test_split, test_guards, test_loaders, test_errors):
            test(tmp)
    print("\nAll dataset tests passed.")


if __name__ == "__main__":
    main()
