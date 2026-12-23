"""Summarise CDC hit CSVs and compare them with a reference, as tables and plots.

Reads CSVs in the paper_dataset/cdchits.csv format (files or directories of
them) and reports per-event, per-track and per-hit distributions: hits and
tracks per event, signal fraction, hits per track, momentum, angles, vertex
displacement, charge balance, TDC/ADC. With --reference, each quantity is shown
next to the reference sample and the plots overlay both (normalised).

Writes distributions.png (1D distributions), hits_vs_pt.png (hits per track
against transverse momentum, to spot low-pt tracks curling in the CDC),
event_display.png (a few random events in the x-y plane, one colour per track,
background in grey) and summary.csv.

Needs pandas and matplotlib (the basf2 environment has both):

    python3 generation/analyze_data.py dataset/input_data/ --reference paper_dataset/cdchits.csv --output_dir plots/
"""
import glob
import os
from argparse import ArgumentParser

import numpy as np
import pandas as pd


def parse_args(argv=None):
    ap = ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("inputs", nargs="+", help="CSV files or directories of CSVs")
    ap.add_argument("--reference", default=None, help="CSV(s) to compare with, e.g. paper_dataset/cdchits.csv")
    ap.add_argument("--output_dir", default=None, help="write plots (PNG) and the summary table (CSV) here")
    ap.add_argument("--max_files", type=int, default=None, help="read at most this many files")
    ap.add_argument("--display_events", type=int, default=6, help="events per sample in event_display.png (0: none)")
    ap.add_argument("--seed", type=int, default=0, help="seed for picking the displayed events")
    return ap.parse_args(argv)


def list_csvs(inputs, max_files=None):
    files = []
    for item in inputs:
        files += sorted(glob.glob(os.path.join(item, "*.csv"))) if os.path.isdir(item) else [item]
    if not files:
        raise FileNotFoundError(f"no CSV files in {inputs}")
    return files[:max_files] if max_files else files


def load(files):
    """All hits, with a ``source`` column; events are (source, evt_id)."""
    return pd.concat([pd.read_csv(f).assign(source=os.path.basename(f)) for f in files], ignore_index=True)


def tables(hits):
    """Per-event and per-track tables."""
    key = ["source", "evt_id"]
    events = hits.groupby(key).agg(
        hits=("objidx", "size"),
        signal_hits=("is_signal", "sum"),
        tracks=("objidx", lambda o: o[o > 0].nunique()),
    )
    events["background_hits"] = events.hits - events.signal_hits
    events["signal_fraction"] = events.signal_hits / events.hits

    tracks = hits[hits.objidx > 0].groupby(key + ["objidx"]).agg(
        hits=("objidx", "size"),
        px=("cdchit_mc_px", "first"),
        py=("cdchit_mc_py", "first"),
        pz=("cdchit_mc_pz", "first"),
        vx=("cdchit_mc_productionvertex_x", "first"),
        vy=("cdchit_mc_productionvertex_y", "first"),
        vz=("cdchit_mc_productionvertex_z", "first"),
        charge=("cdchit_mc_charge", "first"),
    )
    tracks["p"] = np.sqrt(tracks.px**2 + tracks.py**2 + tracks.pz**2)
    tracks["pt"] = np.hypot(tracks.px, tracks.py)
    tracks["theta_deg"] = np.degrees(np.arctan2(tracks.pt, tracks.pz))
    tracks["phi_deg"] = np.degrees(np.arctan2(tracks.py, tracks.px))
    tracks["vertex_r3d"] = np.sqrt(tracks.vx**2 + tracks.vy**2 + tracks.vz**2)
    tracks["vertex_rxy"] = np.hypot(tracks.vx, tracks.vy)
    tracks["prompt"] = tracks.vertex_r3d < 5.0  # cm; the gun smears the origin
    return events, tracks


def summary(hits, events, tracks):
    """One column of headline numbers."""
    q = lambda s: f"{s.mean():.3g} [{s.min():.3g}, {s.max():.3g}]" if len(s) else "-"
    return pd.Series(
        {
            "files": hits.source.nunique(),
            "events": len(events),
            "hits": len(hits),
            "hits / event, mean [min, max]": q(events.hits),
            "signal hits / event": q(events.signal_hits),
            "background hits / event": q(events.background_hits),
            "signal fraction of hits": f"{hits.is_signal.mean():.3f}",
            "tracks / event": q(events.tracks),
            "events without a track": int((events.tracks == 0).sum()),
            "hits / track": q(tracks.hits),
            "tracks with > 100 hits": f"{(tracks.hits > 100).mean():.3f}",
            "p / GeV": q(tracks.p),
            "pt / GeV": q(tracks.pt),
            "theta / deg": q(tracks.theta_deg),
            "prompt fraction of tracks": f"{tracks.prompt.mean():.3f}",
            "vertex r3d / cm (displaced)": q(tracks.vertex_r3d[~tracks.prompt]),
            "mean charge": f"{tracks.charge.mean():+.3f}",
            "TDC": q(hits.cdchit_tdc),
            "ADC": q(hits.cdchit_adc),
            "max hits on one wire in an event": int(hits.groupby(["source", "evt_id", "cdchit_clayer", "cdchit_wire"]).size().max()),
        }
    )


PLOTS = [  # (table, column, label, bins)
    ("events", "hits", "hits per event", 40),
    ("events", "tracks", "signal tracks per event", np.arange(-0.5, 15.5)),
    ("events", "background_hits", "background hits per event", 40),
    ("tracks", "hits", "hits per signal track", 40),
    ("tracks", "p", "p [GeV]", 40),
    ("tracks", "pt", "pt [GeV]", 40),
    ("tracks", "theta_deg", "theta [deg]", 40),
    ("tracks", "phi_deg", "phi [deg]", 36),
    ("tracks", "vertex_r3d", "production vertex r3d [cm]", 40),
    ("hits", "cdchit_tdc", "TDC count", 50),
    ("hits", "cdchit_adc", "ADC count (clipped at 600)", 50),
    ("hits", "cdchit_clayer", "continuous layer", np.arange(-0.5, 56.5)),
]


def plot(samples, output_dir, display_events=0, seed=0):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 4, figsize=(18, 12))
    for ax, (table, column, label, bins) in zip(axes.flat, PLOTS):
        for name, data in samples.items():
            values = data[table][column]
            if column == "cdchit_adc":
                values = values.clip(upper=600)
            ax.hist(values, bins=bins, density=True, histtype="step", linewidth=1.5, label=f"{name} ({len(values)})")
        ax.set_xlabel(label)
        ax.set_ylabel("normalised")
        ax.legend(fontsize=7)
    fig.tight_layout()
    path = os.path.join(output_dir, "distributions.png")
    fig.savefig(path, dpi=100)
    plt.close(fig)
    print(f"Plots: {path}")
    plot_hits_vs_pt(samples, output_dir, plt)
    if display_events > 0:
        plot_events(samples, output_dir, plt, display_events, seed)


# pt below which a track from the origin curls inside the CDC: diameter 2 r = outer radius,
# r [m] = pt [GeV] / (0.3 B [T]) with B = 1.5 T and an outer wire radius of 1.13 m
PT_CURL = 0.3 * 1.5 * 1.13 / 2


def plot_hits_vs_pt(samples, output_dir, plt):
    """Hits per signal track against pt: the first sample as a 2D histogram, the others as points."""
    from matplotlib.colors import LogNorm

    fig, ax = plt.subplots(figsize=(8, 6))
    pt_bins = np.logspace(-2, np.log10(25), 60)
    hit_bins = np.logspace(np.log10(5), np.log10(2000), 50)
    markers = iter(["o", "s", "^"])
    for i, (name, data) in enumerate(samples.items()):
        tracks = data["tracks"]
        if i == 0:
            *_, image = ax.hist2d(tracks.pt, tracks.hits, bins=[pt_bins, hit_bins], norm=LogNorm(), cmap="viridis")
            fig.colorbar(image, ax=ax, label=f"{name} tracks ({len(tracks)})")
        else:
            ax.scatter(tracks.pt, tracks.hits, s=14, marker=next(markers), facecolors="none",
                       edgecolors="tab:orange", label=f"{name} ({len(tracks)})")
    ax.axvline(PT_CURL, color="grey", linestyle="--", linewidth=1,
               label=f"pt = {PT_CURL:.2f} GeV: prompt tracks curl inside the CDC below")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("pt [GeV]")
    ax.set_ylabel("hits per signal track")
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    path = os.path.join(output_dir, "hits_vs_pt.png")
    fig.savefig(path, dpi=100)
    plt.close(fig)
    print(f"Plots: {path}")


def main(args):
    names = {"sample": list_csvs(args.inputs, args.max_files)}
    if args.reference:
        names["reference"] = list_csvs([args.reference])
    samples, columns = {}, {}
    for name, files in names.items():
        hits = load(files)
        events, tracks = tables(hits)
        samples[name] = {"hits": hits, "events": events, "tracks": tracks}
        columns[name] = summary(hits, events, tracks)
    table = pd.DataFrame(columns)
    with pd.option_context("display.max_colwidth", 60, "display.width", 200):
        print(table.to_string())
    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)
        table.to_csv(os.path.join(args.output_dir, "summary.csv"))
        plot(samples, args.output_dir, args.display_events, args.seed)



def plot_events(samples, output_dir, plt, n_events, seed):
    """Event displays in the x-y plane: n random events per sample, one row per sample.

    Hits are drawn at the wire midpoints (cdchit_middle_x/y). For stereo layers the
    hit lies elsewhere along the wire, so their tracks look slightly smeared.
    Each signal track has its own colour and a cross at its production vertex;
    background hits are grey. Circles mark the innermost and outermost hit radius.
    """
    rng = np.random.default_rng(seed)
    radius = np.hypot(*(pd.concat([d["hits"] for d in samples.values()])[c] for c in ("cdchit_middle_x", "cdchit_middle_y")))
    r_min, r_max = radius.min(), radius.max()
    colours = plt.get_cmap("tab20").colors

    fig, axes = plt.subplots(len(samples), n_events, figsize=(4 * n_events, 4.3 * len(samples)), squeeze=False)
    for row, (name, data) in zip(axes, samples.items()):
        events = data["events"]
        chosen = events.iloc[rng.choice(len(events), size=min(n_events, len(events)), replace=False)]
        chosen = chosen.sort_values("tracks")
        hits = data["hits"].set_index(["source", "evt_id"])
        for ax, ((source, evt_id), info) in zip(row, chosen.iterrows()):
            event = hits.loc[(source, evt_id)]
            background = event[event.objidx == 0]
            ax.scatter(background.cdchit_middle_x, background.cdchit_middle_y, s=2, c="lightgrey", label="background")
            for k, (obj, track) in enumerate(event[event.objidx > 0].groupby("objidx")):
                colour = colours[k % len(colours)]
                ax.scatter(track.cdchit_middle_x, track.cdchit_middle_y, s=4, color=colour)
                ax.plot(track.cdchit_mc_productionvertex_x.iloc[0], track.cdchit_mc_productionvertex_y.iloc[0],
                        "x", color=colour, markersize=7, markeredgewidth=2)
            for r in (r_min, r_max):
                ax.add_patch(plt.Circle((0, 0), r, fill=False, color="black", linewidth=0.5, linestyle=":"))
            ax.plot(0, 0, "+", color="black", markersize=8)
            ax.set_xlim(-1.05 * r_max, 1.05 * r_max)
            ax.set_ylim(-1.05 * r_max, 1.05 * r_max)
            ax.set_aspect("equal")
            ax.set_title(f"{name}: {source} evt {evt_id}\n"
                         f"{int(info.tracks)} tracks, {int(info.hits)} hits ({int(info.background_hits)} background)",
                         fontsize=8)
            ax.set_xlabel("x [cm]", fontsize=8)
            ax.set_ylabel("y [cm]", fontsize=8)
            ax.tick_params(labelsize=7)
        for ax in row[len(chosen):]:
            ax.axis("off")
    fig.tight_layout()
    path = os.path.join(output_dir, "event_display.png")
    fig.savefig(path, dpi=100)
    plt.close(fig)
    print(f"Plots: {path}")

if __name__ == "__main__":
    main(parse_args())
