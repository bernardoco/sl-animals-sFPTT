import importlib
import sys
import time
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

from dataset import data_generator
import utils


def get_stats_named_params(model):
    named_params = {}
    for name, param in model.named_parameters():
        sm, lm, dm = (
            param.detach().clone(),
            0.0 * param.detach().clone(),
            0.0 * param.detach().clone(),
        )
        named_params[name] = (param, sm, lm, dm)
    return named_params


def post_optimizer_updates(named_params, args, epoch):
    alpha = args.alpha
    beta = args.beta
    rho = args.rho
    for name in named_params:
        param, sm, lm, dm = named_params[name]
        if args.debias:
            beta = 1.0 / (1.0 + epoch)
            sm.data.mul_((1.0 - beta))
            sm.data.add_(beta * param)

            rho = 1.0 / (1.0 + epoch)
            dm.data.mul_((1.0 - rho))
            dm.data.add_(rho * lm)
        else:
            lm.data.add_(-alpha * (param - sm))
            sm.data.mul_((1.0 - beta))
            sm.data.add_(beta * param - (beta / alpha) * lm)


def get_regularizer_named_params(named_params, args, _lambda=1.0):
    alpha = args.alpha
    rho = args.rho
    regularization = torch.zeros([], device=args.device)
    for name in named_params:
        param, sm, lm, dm = named_params[name]
        regularization += (rho - 1.0) * torch.sum(param * lm)
        if args.debias:
            regularization += (1.0 - rho) * torch.sum(param * dm)
        else:
            r_p = _lambda * 0.5 * alpha * torch.sum(torch.square(param - sm))
            regularization += r_p

    return regularization


def reset_named_params(named_params, args):
    if args.debias:
        return
    for name in named_params:
        param, sm, lm, dm = named_params[name]
        param.data.copy_(sm.data)


def test(model, test_loader, logger):
    model.eval()
    test_loss = 0
    correct = 0

    for data, target in test_loader:
        if args.cuda:
            data, target = data.to(device), target.to(device)
        data = data.view(-1, seq_length, 2, 128, 128)
        
        with torch.no_grad():
            model.eval()
            hidden = model.init_hidden(data.size(0))
            outputs, hidden, recon_loss = model(data, hidden)
            output = outputs[-1]

            test_loss += F.nll_loss(output, target, reduction="sum").data.item()
            pred = output.data.max(1, keepdim=True)[1]

        correct += pred.eq(target.data.view_as(pred)).cpu().sum()
        torch.cuda.empty_cache()

    test_loss /= len(test_loader.dataset)
    logger.info(
        "Test set: Average loss: {:.4f}, Accuracy: {}/{} ({:.3f}%)".format(
            test_loss,
            correct,
            len(test_loader.dataset),
            100.0 * correct / len(test_loader.dataset),
        )
    )
    sys.stdout.flush()
    return test_loss, 100.0 * correct / len(test_loader.dataset)


def train(
    epoch,
    args,
    train_loader,
    permute,
    n_classes,
    model,
    named_params,
    logger,
    fold,
    folds,
):
    global steps
    global estimate_class_distribution

    batch_size = args.batch_size
    alpha = args.alpha
    beta = args.beta

    train_loss = 0
    total_clf_loss = 0
    total_regularizaton_loss = 0
    total_oracle_loss = 0
    fr_mean = []
    model.train()

    for batch_idx, (data, target) in enumerate(train_loader):
        if args.cuda:
            data, target = data.to(device), target.to(device)

        B = target.size()[0]
        step = model.network.step
        Delta = torch.zeros(B, dtype=data.dtype, device=data.device)

        for p in range(args.sequence_length):
            if p == 0:
                h = model.init_hidden(
                    data.size(0)
                )  # initialize the hidden states at first timestep
            else:
                h = tuple(
                    v.detach() for v in h
                )  # detach the gradient from previous timestep

            if p < args.sequence_length - 1:
                if epoch < 10:
                    if args.per_ex_stats:
                        oracle_prob = estimatedDistribution[
                            batch_idx * batch_size : (batch_idx + 1) * batch_size, p
                        ]
                    else:
                        oracle_prob = 0 * estimate_class_distribution[target, p] + (
                            1.0 / n_classes
                        )
                else:
                    oracle_prob = estimate_class_distribution[target, p]
            else:
                oracle_prob = F.one_hot(target, n_classes).float()

            o, h, hs = model.network.forward(data[:, p, :, :, :], h)
            fr_mean.append(model.network.fr)

            prob_out = F.softmax(h[-1], dim=1)
            output = F.log_softmax(h[-1], dim=1)

            if p < args.sequence_length - 1:
                with torch.no_grad():
                    filled_class = [0] * n_classes
                    n_filled = 0
                    for j in range(B):
                        if n_filled == n_classes:
                            break

                        y = target[j].item()
                        if filled_class[y] == 0 and (
                            torch.argmax(prob_out[j]) != target[j]
                        ):
                            filled_class[y] = 1
                            estimate_class_distribution[y, p] = prob_out[j].detach()
                            n_filled += 1

            optimizer.zero_grad()

            # clf_loss = (p+1)/(_PARTS)*F.nll_loss(output, target) # rnn
            # clf_loss = F.cross_entropy(output, target) # cnn
            clf_loss = (p + 1) / (args.sequence_length) * F.cross_entropy(output, target)  # cnn

            oracle_loss = (
                (1 - (p + 1) / (args.sequence_length)) * 1.0 * torch.mean(-oracle_prob * output)
            )

            regularizer = get_regularizer_named_params(named_params, args, _lambda=1.0)
            loss = clf_loss + oracle_loss + regularizer

            # loss.backward(retain_graph=True)
            loss.backward()
            # print(model.network.layer1_x.weight.grad, model.network.tau_m_r1.grad)

            if args.clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)

            optimizer.step()
            post_optimizer_updates(named_params, args, epoch)

            train_loss += loss.item()
            total_clf_loss += clf_loss.item()
            total_regularizaton_loss += regularizer  # .item()
            total_oracle_loss += oracle_loss.item()

        torch.cuda.empty_cache()

        steps += seq_length
        if batch_idx > 0 and batch_idx % args.log_interval == 0:
            logger.info(
                f"Fold: {fold + 1}/{folds} "
                f"Train Epoch: {epoch} [{batch_idx * batch_size}/{len(train_loader.dataset)} "
                f"({100.0 * batch_idx / len(train_loader):.0f}%)]\t"
                f"lr: {lr:.6f}\tLoss: {train_loss / args.log_interval:.6f}\t"
                f"Oracle: {total_oracle_loss / args.log_interval:.6f}\tClf: {total_clf_loss / args.log_interval:.6f}\t"
                f"Reg: {total_regularizaton_loss / args.log_interval:.6f}\tFr: {np.mean(fr_mean):.6f}\tSteps: {steps}"
            )
            train_loss = 0
            total_clf_loss = 0
            total_regularizaton_loss = 0
            total_oracle_loss = 0

            sys.stdout.flush()


parser = utils.init_argparse()
args = parser.parse_args()
now = datetime.today().strftime("%Y-%m-%d_%H:%M")

args.cuda = True
exp_name = "-".join(
    [args.model, "nhid", str(args.nhid), "lr", str(args.lr), "optim", args.optim, now]
)

if args.permute:
    exp_name += "-perm-" + str(args.permute)
if args.per_ex_stats:
    exp_name += "-per-ex-stats-"
if args.debias:
    exp_name += "-debias-"

prefix = "./models_ckp/" + exp_name

logger = utils.init_logger(exp_name)
logger.setLevel("DEBUG")

logger.info("Args: {}".format(args))
logger.info("Exp_name = " + exp_name)
logger.info("Prefix = " + prefix)

print(args.save_s3)

if args.save_s3:
    if not args.bucket:
        logger.critical("Bucket name is required to save in S3")
        raise "Bucket name is required to save in S3"
    if utils.check_s3_access(args.bucket, logger):
        logger.info(f"Successfully connected to S3 bucket {args.bucket}")


torch.backends.cudnn.benchmark = True
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
args.device = device

# Set the random seed manually for reproducibility.
torch.manual_seed(args.seed)
torch.cuda.manual_seed(args.seed)

torch.set_default_tensor_type("torch.FloatTensor")
if torch.cuda.is_available():
    torch.set_default_tensor_type("torch.cuda.FloatTensor")


all_scores = []
folds = args.folds
for fold in range(folds):
    logger.info(f"Starting fold {fold+1}/{folds}")
    steps = 0
    train_loader, test_loader, seq_length, input_channels, n_classes = data_generator(
        batch_size=args.batch_size, sequence_length=args.sequence_length, folds=args.folds, fold=fold
    )

    permute = torch.Tensor(
        np.random.permutation(seq_length).astype(np.float64)
    ).long()  # Use only if args.permute is True

    estimate_class_distribution = torch.zeros(
        n_classes, seq_length, n_classes, dtype=torch.float
    )
    estimatedDistribution = None
    if args.per_ex_stats:
        estimatedDistribution = torch.zeros(
            len(train_loader) * args.batch_size,
            args.sequence_length,
            n_classes,
            dtype=torch.float,
        )

    optimizer = None
    lr = args.lr

    SeqModel = getattr(importlib.import_module(f"models.{args.model}"), "SeqModel")
    model = SeqModel(
        ninp=[2, 128, 128],
        nhid=args.nhid,
        nout=n_classes,
        dropout=args.dropout,
        dropouti=args.dropouti,
        dropouth=args.dropouth,
        wdrop=args.wdrop,
        temporalwdrop=args.temporalwdrop,
        wnorm=args.wnorm,
        n_timesteps=seq_length,
        parts=args.sequence_length,
    )

    total_params = utils.count_parameters(model)
    if args.cuda:
        permute = permute.cuda()
    if len(args.load) > 0:
        logger.info("Loaded model\n")
        model_ckp = torch.load(args.load)
        model.load_state_dict(model_ckp["state_dict"])
        optimizer = getattr(optim, args.optim)(
            model.parameters(), lr=lr, weight_decay=args.wdecay
        )
        optimizer.load_state_dict(model_ckp["optimizer"])
        print("best acc of loaded model: ", model_ckp["best_acc1"])

    if args.cuda:
        model.cuda()

    if optimizer is None:
        optimizer = getattr(optim, args.optim)(
            model.parameters(), lr=lr, weight_decay=args.wdecay
        )
        if args.optim == "SGD":
            optimizer = getattr(optim, args.optim)(
                model.parameters(), lr=lr, momentum=0.9, weight_decay=args.wdecay
            )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)  # cnn

    logger.info("Optimizer = " + str(optimizer))
    logger.info("Model total parameters: {}".format(total_params))

    all_test_losses = []
    epochs = args.epochs
    best_acc1 = 0.0
    best_val_loss = None
    first_update = False
    named_params = get_stats_named_params(model)
    for epoch in range(1, epochs + 1):
        start = time.time()

        if args.per_ex_stats and epoch % 5 == 1:
            first_update = utils.update_prob_estimates(
                model,
                args,
                train_loader,
                permute,
                estimatedDistribution,
                estimate_class_distribution,
                input_channels,
                seq_length,
                first_update,
            )

        train(
            epoch,
            args,
            train_loader,
            permute,
            n_classes,
            model,
            named_params,
            logger,
            fold,
            folds,
        )
        reset_named_params(named_params, args)
        test_loss, acc1 = test(model, test_loader, logger)
        logger.info("time taken = " + str(time.time() - start))
        scheduler.step()

        # remember best acc@1 and save checkpoint
        is_best = acc1 > best_acc1
        best_acc1 = max(acc1, best_acc1)
        logger.info(f"Current best: {best_acc1:.2f}%\n")

        utils.save_checkpoint(
            {
                "epoch": epoch + 1,
                "state_dict": model.state_dict(),
                "best_acc1": best_acc1,
                "optimizer": optimizer.state_dict(),
            },
            is_best,
            prefix=prefix,
        )

        all_test_losses.append(test_loss)

    test_loss, acc1 = test(model, test_loader, logger)
    logger.info(f"Best Accuracy: {best_acc1}")
    all_scores.append(best_acc1)

logger.info(
    f"Accuracy: {np.array(all_scores).mean():.2f}% +- {np.array(all_scores).std():.2f}"
)

if args.save_s3:
    utils.upload_to_s3(args.bucket, logger)
