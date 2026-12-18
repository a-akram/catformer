from argparse import ArgumentParser, ArgumentTypeError


def str2bool(value):
    if value.lower() in ("1", "true", "yes", "y"):
        return True
    if value.lower() in ("0", "false", "no", "n"):
        return False
    raise ArgumentTypeError(f"expected a boolean, got '{value}'")


def training_parser():
    ap = ArgumentParser()
    ap.add_argument("--config", default="config.yaml", help="train config to load")
    ap.add_argument("--run", default=None, help="Run name for training")
    ap.add_argument(
        "--data_dir",
        default=None,
        type=str,
        help="prepared data to train on (overrides dataset.data_dir)",
    )
    ap.add_argument(
        "--backbone",
        default=None,
        help="feature extractor: gravnet, hept or eggnet (overrides model.backbone)",
    )
    ap.add_argument("--batch", default=None, type=int, help="batch size")
    ap.add_argument(
        "--early_stopping", default=None, type=int, help="if early stopping"
    )
    ap.add_argument(
        "--pretrained",
        default=None,
        nargs="?",
        const=True,
        type=str2bool,
        help="start from --pretrained_model; bare flag or true/false",
    )
    ap.add_argument("--pretrained_model", default=None, type=str, help="path to pretrained model")
    ap.add_argument(
        "--epochs", default=None, type=int, help="number of epochs to train on"
    )
    ap.add_argument("--output_dir", default=None, type=str, help="path to output")
    ap.add_argument("--logging", default=None, type=str, help="path to logging")
    return ap
