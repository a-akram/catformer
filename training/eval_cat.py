"""Evaluation stage: track finding on the test events of a trained run.

Rebuilds the model from <trainings_dir>/config.yaml and best_model.pt, runs it
on the test split of the run's prepared data (or of --dataset), and writes
per-track purity, efficiency and predicted parameters in CSV units.

    python3 training/eval_cat.py --trainings_dir results/hept_v1/
"""
from argparse import ArgumentParser

from cat_finder.evaluation.gnn_evaluation import Evaluation


def parse_args(argv=None):
    ap = ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--trainings_dir", required=True, help="run directory written by train_cat.py")
    ap.add_argument("--model", default="best_model", help="checkpoint name in the run directory, without .pt")
    ap.add_argument(
        "--dataset",
        default=None,
        help="prepared data whose test events to evaluate; default: the run's dataset.data_dir",
    )
    ap.add_argument("--output_dir", default=None, help="where to write the results; default: the run directory")
    ap.add_argument("--filename", default="evaluation_results", help="results file name, without .csv")
    return ap.parse_args(argv)


def main(args):
    evaluation = Evaluation(outputdir=args.trainings_dir, model=args.model)
    evaluation.get_dataset(data_dir=args.dataset)
    evaluation.evaluate_minimal_dataset(
        radius=0.7,
        hit_radius=0.3,
        threshold=0.3,
        min_hit_num=7,
    )
    evaluation.save_results(outputdir=args.output_dir, filename=args.filename)


if __name__ == "__main__":
    main(parse_args())
