import argparse

from unet import train

from analysis import plot_baselines, plot_exemple_scatter, plot_robust
from uq import run_uq


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--step",
        default="train",
        choices=["train", "uq", "plot"],
        help="What script to run",
    )
    args = parser.parse_args()
    return args


if __name__ == "__main__":
    steps = [
        train,
        run_uq,
        plot_exemple_scatter,
        plot_baselines,
        plot_robust,
    ]
    args = parse_args()
    step = args.step
    if step == "train":
        steps = [steps[0]]
    elif step == "uq":
        steps = [steps[1]]
    elif step == "plot":
        steps = steps[2:]
    for step in steps:
        step()
