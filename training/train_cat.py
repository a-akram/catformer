"""Training stage: train CDCNet on prepared events and save the run.

Reads dataset.data_dir (made by prepare_data.py) and writes to
<output.output_dir>/<run>/: best_model.pt, epoch checkpoints, config.yaml and
data_manifest.json (which prepared data the run used).

    python3 training/train_cat.py --config config/config.yaml --run hept_v1
"""
import json
import os

import torch
import wandb
import yaml

from cat_finder.training import dataset, gnn_model, utils
from cat_finder.training.training_functions import train
from cat_finder.training.training_parser import training_parser


def parse_args(argv=None):
    return training_parser().parse_args(argv)


def main(args):
    config = utils.get_config(args)
    run = config["output"]["run_name"]

    outputdir = config["output"]["output_dir"] + f"/{run}/"
    os.makedirs(outputdir, exist_ok=True)

    # read the prepared events; the data stage (prepare_data.py) made them
    data_dir = dataset.data_dir_of(config)
    gd = dataset.CDCEvents(data_dir, "train", config["dataset"])
    gd_val = dataset.CDCEvents(data_dir, "val", config["dataset"])
    print(f"Training on {len(gd)} events, validating on {len(gd_val)} (from {data_dir})")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # set input dim to feature size
    net = gnn_model.build_model(config).float()
    print(net)

    if config["train"]["pretrained"]:
        # load_model strips the "module." prefix DataParallel adds on save
        loaded_model = utils.load_model(config["train"]["pretrained_model"])
        net.load_state_dict(loaded_model["model_state_dict"])

    train_data = dataset.make_loader(gd, config, "train", training=True)
    val_data = dataset.make_loader(gd_val, config, "val", training=False)

    # save model config in output, and which prepared data the run used
    with open(outputdir + "/config.yaml", "w") as file:
        yaml.dump(config, file, default_flow_style=False)
    with open(outputdir + "/" + dataset.RUN_MANIFEST, "w") as file:
        json.dump(gd.manifest, file, indent=1)

    # set up wandb logging for the training
    # (entity: WANDB_ENTITY, else the account's default; WANDB_MODE=offline logs locally)
    wandb.init(
        project="CAT_Finder",
        name=config["output"]["run_name"],
        tags=[config["model"]["backbone"]],
        config=config,
    )
    wandb.define_metric("epoch")
    wandb.define_metric("*", step_metric="epoch")  # plot every metric against the epoch

    # data parallel
    net = torch.nn.DataParallel(net)
    net = net.to(device)
    # set optimizer and scheduling
    learning_rate = config["train"]["learning_rate"]
    optimizer = torch.optim.Adam(net.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        verbose=True,
        patience=30,
        factor=0.5,
        cooldown=10,
    )

    trained_net, final_epoch = train(
        device=device,
        net=net,
        epochs=config["train"]["epochs"],
        optimizer=optimizer,
        scheduler=scheduler,
        dataloader=train_data,
        valloader=val_data,
        wandb=wandb,
        output_dir=outputdir,
        coord_dim=config["model"]["coord_dim"],
    )

    torch.save(trained_net.state_dict(), outputdir + f"model_{final_epoch}_epoch.pt")

    print(f"Stopped training after {final_epoch} epochs")


if __name__ == "__main__":
    main(parse_args())
