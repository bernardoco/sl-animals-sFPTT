import os

import numpy as np
import pandas as pd
from torch.utils.data import Dataset


class AnimalsDvsSliced(Dataset):
    """
    The sliced Animals DVS dataset. Much faster loading and processing!
    Make sure to run "slice_data.py" for the 1st time before using this
    dataset to slice and save the files in the correct path.
    """
    
    def __init__(self, data_path, transform, folds, fold, seed=32, train=True, shuffle=False):
        self.data_path = data_path
        self.sliced_path = data_path + 'sliced_recordings/'
        self.sensor_size = (128, 128, 2)
        self.transform = transform
        self.classes = pd.read_csv(
            data_path + 'SL-Animals-DVS_gestures_definitions.csv')
        self.shuffle = shuffle
    
        np.random.seed(seed)
        self.files = os.listdir(self.sliced_path)

        users = list(set([file.split("_")[0] for file in self.files]))
        if shuffle:
            np.random.shuffle(users)

        fraction = len(users) // folds
        start = fold * fraction
        end = (fold+1) * fraction
        test_users = users[start:end]
        
        if train:
            self.files = [file for file in self.files if file.split("_")[0] not in test_users]
        else:
            self.files = [file for file in self.files if file.split("_")[0] in test_users]
    

    def __len__(self):
        return len(self.files)
    

    def __getitem__(self, index):
        events = np.load(self.sliced_path + self.files[index])
        target = int(self.files[index].split("_")[-1].strip(".npy"))

        frames = self.transform(events)
        return (frames, target)
