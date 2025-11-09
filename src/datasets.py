import torch

def data_generator(batch_size, sequence_length, folds, fold):    
    from dataset import AnimalsDvsSliced
    import tonic

    frame_transform = tonic.transforms.Compose([
        tonic.transforms.Downsample(time_factor=0.001),  # us to ms
        tonic.transforms.TimeAlignment(),
        tonic.transforms.ToFrame(
            sensor_size=(128,128,2), 
            n_time_bins=sequence_length
            )])

    train_dataset = AnimalsDvsSliced(data_path="../data/", transform=frame_transform, seed=32, train=True, folds=folds, fold=fold, shuffle=True)
    test_dataset = AnimalsDvsSliced(data_path="../data/", transform=frame_transform, seed=32, train=False, folds=folds, fold=fold, shuffle=True)

    cached_trainset = tonic.DiskCachedDataset(train_dataset, cache_path='../data/cache/sl_animals/train', reset_cache=True)
    cached_testnset = tonic.DiskCachedDataset(test_dataset, cache_path='../data/cache/sl_animals/test', reset_cache=True)

    train_loader = torch.utils.data.DataLoader(
        cached_trainset, 
        batch_size=batch_size, 
        collate_fn=tonic.collation.PadTensors(batch_first=True), 
        shuffle=True,
        drop_last=True,
        generator=torch.Generator(device='cuda'))

    test_loader = torch.utils.data.DataLoader(
        cached_testnset, 
        batch_size=batch_size, 
        collate_fn=tonic.collation.PadTensors(batch_first=True), 
        shuffle=True, 
        drop_last=False,
        generator=torch.Generator(device='cuda'))

    n_classes = 19
    seq_length = sequence_length
    input_channels = 2
    return train_loader, test_loader, seq_length, input_channels, n_classes
