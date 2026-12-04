"""Data stage: turn the hit CSVs into ready-to-use train/val/test events.

Reads the CSVs in dataset.input_dir and writes to dataset.data_dir the events
with features and truth selected, clipped, scaled, filtered and split exactly
as the dataset section of the config says. Training and evaluation only read
the result. Rerun with --overwrite after changing that section or the CSVs.

    python3 training/prepare_data.py --config config/config.yaml [--overwrite]
"""
import time
from argparse import ArgumentParser

from cat_finder.training import dataset, utils


def parse_args(argv=None):
    ap = ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True, help="config to read the dataset section from")
    ap.add_argument("--input_dir", default=None, help="CSV directory (overrides dataset.input_dir)")
    ap.add_argument("--data_dir", default=None, help="output directory (overrides dataset.data_dir)")
    ap.add_argument("--overwrite", action="store_true", help="replace existing prepared data")
    return ap.parse_args(argv)


def main(args):
    cfg = utils.load_config(args.config)["dataset"]
    if args.input_dir is not None:
        cfg["input_dir"] = args.input_dir
    if args.data_dir is not None:
        cfg["data_dir"] = args.data_dir

    start = time.time()
    dataset.prepare(cfg, workers=cfg.get("prepare_workers", 1), overwrite=args.overwrite)
    print(f"Data ready at {cfg['data_dir']} ({time.time() - start:.1f} s)")


if __name__ == "__main__":
    main(parse_args())
