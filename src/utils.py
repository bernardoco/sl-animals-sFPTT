import argparse
import random
import logging
import shutil
import os
import json

import boto3
from botocore.client import ClientError
import torch.nn.functional as F
import torch
from torch import nn


def upload_to_s3(bucket_name, logger):
    files = os.listdir("./logs/")
    s3_client = boto3.client("s3")
    for file in files:
        s3_client.upload_file(file, bucket_name)
        logger.info(f"File {file} successfully saved.")


def check_s3_access(bucket_name, logger):
    s3 = boto3.resource('s3')
    bucket = s3.Bucket(bucket_name)
    try:
        s3.meta.client.head_bucket(Bucket=bucket.name)
    except ClientError as e:
        # The bucket does not exist or you have no access.
        logger.critical("Error connecting to S3 bucket.")
        logger.critical(e)
        raise e
    return True


def save_checkpoint(state, is_best, prefix):
    print("saving at ", prefix)
    torch.save(state, prefix)
    if is_best:
        shutil.copyfile(prefix, prefix + "_model_best.pth.tar")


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
    with open('arguments.json') as f:
        arguments = json.load(f)
    
    for argument, params in arguments.items():
        if "type" in params.keys():
            params["type"] = eval(params["type"])
        parser.add_argument(f"--{argument}", **params)

    return parser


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
    PARTS = args.sequence_length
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
