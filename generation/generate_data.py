"""Generate one job of CDC training data: particle gun -> basf2 simulation -> CSV.

The job number is the random seed (plus seed_offset from the config), so a
failed job is simply rerun with the same number and produces the same file.
Each job writes <output_dir>/cdchits_job<NNNNNN>.csv with events_per_job events
(evt_id = basf2 event number, 1..N) in the paper_dataset/cdchits.csv format,
plus a .json with the job's settings and counts. Settings: config/generation.yaml.

Needs the basf2 environment; run from the repository root:

    source /cvmfs/belle.cern.ch/tools/b2setup release-09-00-20
    basf2 generation/generate_data.py -- --job 42
    python3 generation/generate_data.py --job 42 --events 10      # same, quick test
    basf2 generation/generate_data.py -- --job 42 --background    # with beam background (KEKCC)

Without --background no beam background is added, whatever the config says; with it,
the files matching simulation.background_files are overlaid (or mixed in). Cluster
job arrays: generation/generate_lsf.sh.
"""
import glob
import json
import os
import socket
import sys
import time
from argparse import ArgumentParser

import yaml

# the basf2 launcher defines no __file__; the script path is then argv[0]
sys.path.insert(0, os.path.dirname(os.path.abspath(globals().get("__file__", sys.argv[0]))))
import cdc_csv_writer  # noqa: E402
import particle_gun  # noqa: E402


def parse_args(argv=None):
    ap = ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--job", type=int, required=True, help="job number: names the output and seeds the job")
    ap.add_argument("--config", default="config/generation.yaml", help="generation settings")
    ap.add_argument("--events", type=int, default=None, help="events in this job (overrides events_per_job)")
    ap.add_argument("--output_dir", default=None, help="output directory (overrides output_dir)")
    ap.add_argument("--background", action="store_true",
                    help="add beam background from simulation.background_files (e.g. on KEKCC)")
    return ap.parse_args(argv)


def main(args):
    import basf2 as b2
    import simulation as si

    with open(args.config) as handle:
        cfg = yaml.safe_load(handle)
    events = args.events or cfg["events_per_job"]
    output_dir = args.output_dir or cfg["output_dir"]
    path = os.path.join(output_dir, cfg["output_name"].format(job=args.job))
    seed = cfg.get("seed_offset", 0) + args.job
    sim = cfg["simulation"]

    background, pattern = None, None
    if args.background:
        pattern = os.path.expandvars(sim.get("background_files") or "")
        background = sorted(glob.glob(pattern)) if pattern else []
        if not background:
            raise FileNotFoundError(
                f"--background: no files match simulation.background_files = '{pattern}' "
                "(set it in the config, or set BELLE2_BACKGROUND_DIR)")

    b2.set_random_seed(seed)
    b2.set_log_level(b2.LogLevel.WARNING)
    main_path = b2.Path()
    main_path.add_module("EventInfoSetter", evtNumList=[events], expList=[cfg["experiment"]], runList=[cfg["run"]])
    main_path.add_module("Progress")
    gun = particle_gun.make_module(cfg["gun"])
    main_path.add_module(gun)
    si.add_simulation(
        main_path,
        components=sim.get("components"),
        bkgfiles=background,
        bkgOverlay=bool(background) and bool(sim.get("background_overlay", True)),
    )
    writer = cdc_csv_writer.make_module(path, min_signal_hits=cfg["truth"]["min_signal_hits"])
    main_path.add_module(writer)

    start = time.time()
    b2.process(main_path)
    writer.publish(events)

    info = {
        "job": args.job,
        "seed": seed,
        "events": events,
        "csv": os.path.basename(path),
        "basf2_release": os.environ.get("BELLE2_RELEASE"),
        "host": socket.gethostname(),
        "seconds": round(time.time() - start, 1),
        "counts": writer.counts,
        "samples": gun.samples,
        "background": args.background,
        "background_files": len(background or []),
        "background_source": pattern if background else None,
        "config": cfg,
    }
    with open(os.path.splitext(path)[0] + ".json", "w") as handle:
        json.dump(info, handle, indent=1)
    print(f"Wrote {path}: {writer.counts} in {info['seconds']} s")


if __name__ == "__main__":
    main(parse_args())
