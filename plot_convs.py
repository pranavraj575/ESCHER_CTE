import numpy as np
from matplotlib import pyplot as plt
import os, json

lines = {
    "default": "Default (network (256, 128))",
    "deep_nets": "Deeper network (256, 256, 128)",
    "smaller_nets": "Smaller network (128, 128)",
    "tiny_nets": "Shallow network (256, )",
    "lr_small": "Smaller lr (x1/10)",
    "batch_large": "Larger batch (x4)",
}
DIR = os.path.dirname(os.path.abspath(__file__))

import argparse

p = argparse.ArgumentParser()

p.add_argument("--dir", default=os.path.join(DIR, "output", "kuhn"), help="directory to look for experiments", type=str)
args = p.parse_args()

output_dir = args.dir

game = None
for l in os.listdir(output_dir):
    pth = os.path.join(output_dir, l, "_convs.npy")
    pth2 = os.path.join(output_dir, l, "args.json")
    if not os.path.exists(pth2):
        continue
    with open(pth2) as f:
        args = json.load(f)

    if os.path.exists(pth) and l in lines:
        convs = np.load(pth)
        plt.plot(np.arange(len(convs)) * args["check_exploitability_every"], convs, label=lines[l])

    assert game is None or game == args["game"]
    game = args["game"]
plt.ylim(0, plt.ylim()[1])
plt.xlabel("Iterations")
plt.ylabel("Nash convergence gap")
plt.legend()


def convert_game(g):
    if "matrix_rps" in g:
        return "rock paper scissors"
    return g


plt.title(f"Convergence in {convert_game(game)}")
plt.savefig(os.path.join(output_dir, "convs_plot.png"))
