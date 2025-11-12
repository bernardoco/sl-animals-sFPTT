"""Parse log files and generate test loss and accuracy curve per epoch."""

import os
import re
from pathlib import Path

import matplotlib.pyplot as plt

path = os.path.join(Path(__file__).parent.resolve(), "logs")
log_files = [file[:-4] for file in os.listdir(path) if file.endswith(".log")]
plot_files = [file[:-4] for file in os.listdir(path) if file.endswith(".png")]

update = [file for file in log_files if file not in plot_files]

# Regex to extract loss and accuracy
loss_pattern = re.compile(r"Test set: Average loss: ([0-9.]+)")
acc_pattern = re.compile(r"Accuracy: (\d+)/(\d+) \(([0-9.]+)%\)")


for file in update:
    test_losses = []
    test_accuracies = []
    with open(os.path.join(path, file+".log"), mode="r") as f:
        for line in f:
            # Find loss values
            loss_match = loss_pattern.search(line)
            if loss_match:
                test_losses.append(float(loss_match.group(1)))

            # Find accuracy values
            acc_match = acc_pattern.search(line)
            if acc_match:
                # group(3) contains the percentage accuracy
                test_accuracies.append(float(acc_match.group(3)))

    # --- Plot with two y-axes ---
    fig, ax1 = plt.subplots(figsize=(8, 5))

    # Loss on primary y-axis
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Test Loss", color="tab:red")
    ax1.plot(range(len(test_losses)), test_losses, marker="o", color="tab:red", label="Loss")
    ax1.tick_params(axis="y", labelcolor="tab:red")

    # Accuracy on secondary y-axis
    ax2 = ax1.twinx()
    ax2.set_ylabel("Accuracy (%)", color="tab:blue")
    ax2.plot(range(len(test_accuracies)), test_accuracies, marker="o", color="tab:blue", label="Accuracy")
    ax2.tick_params(axis="y", labelcolor="tab:blue")
    ax2.set_ylim(0, 100)

    plt.title("Test Loss and Accuracy per Epoch")
    fig.tight_layout()
    plt.savefig(os.path.join(path, file+".png"), bbox_inches="tight")
    print("Saved plot:", Path(os.path.join(path, file+'.png')).resolve())