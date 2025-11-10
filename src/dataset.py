import os

import numpy as np
import pandas as pd
import tonic
import torch
from torch.utils.data import Dataset


class AnimalsDvsSliced(Dataset):
    """
    The sliced Animals DVS dataset. Much faster loading and processing!
    Make sure to run "slice_data.py" for the 1st time before using this
    dataset to slice and save the files in the correct path.
    """

    def __init__(
        self, data_path, transform, folds, fold, seed=32, train=True, shuffle=False
    ):
        self.data_path = data_path
        self.sliced_path = data_path + "sliced_recordings/"
        self.sensor_size = (128, 128, 2)
        self.transform = transform
        self.classes = pd.read_csv(
            data_path + "SL-Animals-DVS_gestures_definitions.csv"
        )
        self.shuffle = shuffle

        np.random.seed(seed)
        self.files = os.listdir(self.sliced_path)

        users = sorted(list(set([file.split("_")[0] for file in self.files])))
        if shuffle:
            np.random.shuffle(users)

        fraction = len(users) // folds
        start = fold * fraction
        end = (fold + 1) * fraction
        test_users = users[start:end]

        if train:
            self.files = [
                file for file in self.files if file.split("_")[0] not in test_users
            ]
        else:
            self.files = [
                file for file in self.files if file.split("_")[0] in test_users
            ]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        events = np.load(self.sliced_path + self.files[index])
        target = int(self.files[index].split("_")[-1].strip(".npy"))

        frames = self.transform(events)
        return (frames, target)


def data_generator(batch_size, sequence_length, folds, fold):
    frame_transform = tonic.transforms.Compose(
        [
            tonic.transforms.Downsample(time_factor=0.001),  # us to ms
            tonic.transforms.TimeAlignment(),
            tonic.transforms.ToFrame(
                sensor_size=(128, 128, 2), n_time_bins=sequence_length
            ),
        ]
    )

    train_dataset = AnimalsDvsSliced(
        data_path="../data/",
        transform=frame_transform,
        seed=32,
        train=True,
        folds=folds,
        fold=fold,
        shuffle=True,
    )
    test_dataset = AnimalsDvsSliced(
        data_path="../data/",
        transform=frame_transform,
        seed=32,
        train=False,
        folds=folds,
        fold=fold,
        shuffle=True,
    )

    cached_trainset = tonic.DiskCachedDataset(
        train_dataset, cache_path="../data/cache/sl_animals/train", reset_cache=True
    )
    cached_testnset = tonic.DiskCachedDataset(
        test_dataset, cache_path="../data/cache/sl_animals/test", reset_cache=True
    )

    train_loader = torch.utils.data.DataLoader(
        cached_trainset,
        batch_size=batch_size,
        collate_fn=tonic.collation.PadTensors(batch_first=True),
        shuffle=True,
        drop_last=True,
        generator=torch.Generator(device="cuda"),
    )

    test_loader = torch.utils.data.DataLoader(
        cached_testnset,
        batch_size=batch_size,
        collate_fn=tonic.collation.PadTensors(batch_first=True),
        shuffle=True,
        drop_last=False,
        generator=torch.Generator(device="cuda"),
    )

    n_classes = 19
    seq_length = sequence_length
    input_channels = 2
    return train_loader, test_loader, seq_length, input_channels, n_classes
