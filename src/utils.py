import argparse
import random
import logging
import shutil

import numpy as np
import torch.nn.functional as F
import torch
from torch import nn


def save_checkpoint(state, is_best, prefix, filename):
    print("saving at ", prefix + filename)
    torch.save(state, prefix + filename)
    if is_best:
        shutil.copyfile(prefix + filename, prefix + "_model_best.pth.tar")


def count_parameters(model):
    return sum(p.numel() for p in model.network.parameters() if p.requires_grad)


def init_logger(exp_name):
    logger = logging.getLogger("trainer")

    file_log_handler = logging.FileHandler("./logs/" + exp_name + ".log")
    logger.addHandler(file_log_handler)

    stderr_log_handler = logging.StreamHandler()
    logger.addHandler(stderr_log_handler)

    # nice output format
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    file_log_handler.setFormatter(formatter)
    stderr_log_handler.setFormatter(formatter)
    return logger


def init_argparse():
    parser = argparse.ArgumentParser(description="Sequential Decision Making..")

    parser.add_argument("--alpha", type=float, default=0.1, help="Alpha")
    parser.add_argument("--beta", type=float, default=0.5, help="Beta")
    parser.add_argument("--rho", type=float, default=0.0, help="Rho")
    parser.add_argument("--lmbda", type=float, default=2.0, help="Lambda")
    parser.add_argument("--debias", action="store_true", help="FedDyn debias algorithm")
    parser.add_argument(
        "--K", type=int, default=1, help="Number of iterations for debias algorithm"
    )

    parser.add_argument(
        "--model",
        type=str,
        default="LSTM",
        help="type of recurrent net (RNN_TANH, RNN_RELU, LSTM, GRU)",
    )
    parser.add_argument(
        "--emsize", type=int, default=256, help="size of word embeddings"
    )
    parser.add_argument("--nlayers", type=int, default=1, help="number of layers")  # 2,
    parser.add_argument("--bptt", type=int, default=300, help="sequence length")  # 35,
    parser.add_argument(
        "--tied", action="store_true", help="tie the word embedding and softmax weights"
    )

    parser.add_argument("--n_experts", type=int, default=15, help="PTB-Word n_experts")
    parser.add_argument(
        "--nhid", type=int, default=256, help="number of hidden units per layer"
    )
    parser.add_argument(
        "--nhidlast", type=int, default=620, help="number of hidden units per layer"
    )
    parser.add_argument(
        "--lr", type=float, default=5e-3, help="initial learning rate (default: 4e-3)"
    )
    parser.add_argument(
        "--clip", type=float, default=1.0, help="gradient clipping"  # 0.5,
    )
    parser.add_argument(
        "--epochs", type=int, default=200, help="upper epoch limit (default: 200)"
    )
    parser.add_argument(
        "--folds", type=int, default=1, help="number of folds (default: 1)"
    )
    parser.add_argument(
        "--parts",
        type=int,
        default=10,
        help="Parts to split the sequential input into (default: 10)",
    )
    parser.add_argument("--T", type=int, default=20, help="Frames of DVS")
    parser.add_argument(
        "--batch_size", type=int, default=128, metavar="N", help="batch size"
    )
    parser.add_argument(
        "--small_batch_size", type=int, default=-1, metavar="N", help="batch size"
    )
    parser.add_argument(
        "--max_seq_len_delta", type=int, default=40, metavar="N", help="batch size"
    )
    parser.add_argument(
        "--eval_batch_size", type=int, default=10, metavar="N", help="batch size"
    )

    parser.add_argument(
        "--resume", type=str, default="", help="path of model to resume"
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.05,
        help="output locked dropout (0 = no dropout)",
    )
    parser.add_argument(
        "--dropouti",
        type=float,
        default=0.2,
        help="input locked dropout (0 = no dropout)",
    )
    parser.add_argument(
        "--dropoutl",
        type=float,
        default=0.29,
        help="input locked dropout (0 = no dropout)",
    )
    parser.add_argument(
        "--wdrop",
        type=float,
        default=0.1,
        help="dropout applied to weights (0 = no dropout)",
    )
    parser.add_argument(
        "--dropouth",
        type=float,
        default=0.2,
        help="dropout applied to hidden layers (0 = no dropout)",
    )
    parser.add_argument(
        "--dropoute",
        type=float,
        default=0,
        help="dropout to remove words from embedding layer (0 = no dropout)",
    )
    parser.add_argument(
        "--wnorm", action="store_false", help="use weight normalization (default: True)"
    )
    parser.add_argument(
        "--temporalwdrop",
        action="store_false",
        help="only drop the temporal weights (default: True)",
    )
    parser.add_argument("--wdecay", type=float, default=0.0, help="weight decay")
    parser.add_argument("--seed", type=int, default=1111, help="random seed")
    parser.add_argument("--nonmono", type=int, default=5, help="random seed")
    parser.add_argument(
        "--log-interval", type=int, default=2 * 8, metavar="N", help="report interval"
    )
    parser.add_argument("--optim", type=str, default="Adam", help="optimizer to use")
    parser.add_argument(
        "--when",
        nargs="+",
        type=int,
        default=[10, 20, 40, 80, 120, 150],  # [30,70,120],#[10,20,50, 75, 90],
        help="When to decay the learning rate",
    )
    parser.add_argument("--load", type=str, default="", help="path to load the model")
    parser.add_argument(
        "--save", type=str, default="./models_ckp/", help="path to load the model"
    )

    parser.add_argument(
        "--per_ex_stats",
        action="store_true",
        help="Use per example stats to compute the KL loss (default: False)",
    )
    parser.add_argument(
        "--permute", action="store_true", help="use permuted dataset (default: False)"
    )
    parser.add_argument(
        "--dataset", type=str, default="CIFAR-10", help="dataset to use"
    )
    parser.add_argument(
        "--dataroot", type=str, default="./data/", help="root location of the dataset"
    )

    return parser


def save_convergence_plot(data, filename="add_task_1000.pdf"):
    import matplotlib.pyplot as plt
    from scipy.ndimage.filters import gaussian_filter1d

    for key in data:
        data[key] = gaussian_filter1d(data[key], sigma=2)

    legends = []
    f = plt.figure()
    for label in data.keys():
        losses = data[label]
        plt.plot(1 + np.arange(len(losses)), losses)
        legends.append(label)

    plt.legend(legends, loc="upper right")
    plt.title("Training Error")
    plt.xlabel("Training Steps")
    plt.ylabel("Mean Squared Error")
    plt.ylim(0.0, 0.5)

    # plt.show()
    f.savefig(filename, bbox_inches="tight", dpi=1200)
    plt.close()


def get_xt(p, step, T, inputs):
    start = p * step
    end = (p + 1) * step
    if end >= T:
        end = T

    x = inputs[start:end]
    return x, start, end


class EntropyLoss(nn.Module):
    def __init__(self):
        super(EntropyLoss, self).__init__()

    def forward(self, x):
        b = F.softmax(x, dim=1) * F.log_softmax(x, dim=1)
        b = -1.0 * b.sum()
        return b


def update_prob_estimates(
    model,
    args,
    train_loader,
    permute,
    estimatedDistribution,
    estimate_class_distribution,
    input_channels,
    seq_length,
    first_update=False,
):
    PARTS = args.parts
    model.eval()

    print("Find current distribution for each image...")
    for batch_idx, (data, target) in enumerate(train_loader):
        if args.cuda:
            data, target = data.cuda(), target.cuda()
        data = data.view(-1, input_channels, seq_length)
        if args.permute:
            data = data[:, :, permute]

        B = target.size()[0]
        step = model.network[0].step
        xdata = data.clone()

        inputs = xdata.permute(2, 0, 1)
        T = inputs.size()[0]

        for p in range(PARTS):
            x, start, end = get_xt(p, step, T, inputs)

            with torch.no_grad():
                if p == 0:
                    h = model.init_hidden(xdata.size(0))
                else:
                    # _, h = model.network[0].rnn( inputs[:end], h )
                    h = (h[0].detach(), h[1].detach())

                o, h = model.network[0].rnn(x, h)
                out = F.dropout(model.linear2(model.linear1((h[0]))), model.dropout)
                out = out.squeeze(dim=0)
                prob_out = F.softmax(out, dim=1)

                if first_update == False:
                    estimatedDistribution[
                        batch_idx * args.batch_size : (batch_idx + 1) * args.batch_size, p
                    ] = prob_out
                else:
                    A = estimatedDistribution[
                        batch_idx * args.batch_size : (batch_idx + 1) * args.batch_size, p
                    ]
                    B = prob_out
                    estimatedDistribution[
                        batch_idx * args.batch_size : (batch_idx + 1) * args.batch_size, p
                    ] = (0.6 * A + 0.4 * B)

    # estimate_class_distribution = torch.zeros(n_classes, PARTS, n_classes, dtype=torch.float)

    print("Find best for each class...")
    for batch_idx, (data, target) in enumerate(train_loader):
        j = 0
        for idx in range(batch_idx * args.batch_size, (batch_idx + 1) * args.batch_size):
            y = target[j].item()

            for p in range(PARTS):
                current_distribution = estimatedDistribution[idx, p]
                # print('y=', y, ' --> torch.argmax(current_distribution) ', torch.argmax(current_distribution))

                if torch.argmax(current_distribution) == target[j]:
                    # print('estimate_class_distribution[y, p] = ', estimate_class_distribution[y, p].size())
                    # print('current_distribution = ', current_distribution.size())
                    if first_update == False:
                        estimate_class_distribution[y, p] = current_distribution
                    else:
                        if random.randint(0, 8) == 2:
                            estimate_class_distribution[y, p] = current_distribution
                        # estimate_class_distribution[y, p] = 0.9* estimate_class_distribution[y, p] + 0.1*current_distribution

            j += 1

    print("In the current example estimates replace where you have mistakes...")
    for batch_idx, (data, target) in enumerate(train_loader):
        # if batch_idx%100==0:
        #    print('batch .. ', batch_idx)

        j = 0
        for idx in range(batch_idx * args.batch_size, (batch_idx + 1) * args.batch_size):
            y = target[j].item()

            for p in range(PARTS):
                current_distribution = estimatedDistribution[idx, p]
                # print('y=', y, ' --> torch.argmax(current_distribution) ', torch.argmax(current_distribution))

                if torch.argmax(current_distribution) != target[j]:
                    estimatedDistribution[idx, p] = estimate_class_distribution[y, p]

            j += 1

    first_update = True
    return first_update
