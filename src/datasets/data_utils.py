from itertools import repeat

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch.utils.data import WeightedRandomSampler

from src.datasets.collate import collate_fn
from src.utils.init_utils import set_worker_seed


def inf_loop(dataloader):
    """
    Wrapper function for endless dataloader.
    Used for iteration-based training scheme.

    Args:
        dataloader (DataLoader): classic finite dataloader.
    """
    for loader in repeat(dataloader):
        yield from loader


def move_batch_transforms_to_device(batch_transforms, device):
    """
    Move batch_transforms to device.

    Notice that batch transforms are applied on the batch
    that may be on GPU. Therefore, it is required to put
    batch transforms on the device. We do it here.

    Batch transforms are required to be an instance of nn.Module.
    If several transforms are applied sequentially, use nn.Sequential
    in the config (not torchvision.Compose).

    Args:
        batch_transforms (dict[Callable] | None): transforms that
            should be applied on the whole batch. Depend on the
            tensor name.
        device (str): device to use for batch transforms.
    """
    for transform_type in batch_transforms.keys():
        transforms = batch_transforms.get(transform_type)
        if transforms is not None:
            for transform_name in transforms.keys():
                transforms[transform_name] = transforms[transform_name].to(device)


def get_dataloaders(config, device):
    """
    Create dataloaders for each of the dataset partitions.
    Also creates instance and batch transforms.

    Args:
        config (DictConfig): hydra experiment config.
        device (str): device to use for batch transforms.
    Returns:
        dataloaders (dict[DataLoader]): dict containing dataloader for a
            partition defined by key.
        batch_transforms (dict[Callable] | None): transforms that
            should be applied on the whole batch. Depend on the
            tensor name.
    """
    # transforms or augmentations init
    batch_transforms = instantiate(config.transforms.batch_transforms)
    move_batch_transforms_to_device(batch_transforms, device)

    # dataset partitions init
    datasets = instantiate(config.datasets)  # instance transforms are defined inside

    dataloader_config = OmegaConf.to_container(config.dataloader, resolve=True)
    use_weighted_train_sampler = dataloader_config.pop(
        "use_weighted_train_sampler", False
    )

    dataloaders = {}
    for dataset_partition in config.datasets.keys():
        dataset = datasets[dataset_partition]

        assert config.dataloader.batch_size <= len(dataset), (
            f"The batch size ({config.dataloader.batch_size}) cannot "
            f"be larger than the dataset length ({len(dataset)})"
        )

        sampler = None
        shuffle = dataset_partition == "train"
        if dataset_partition == "train":
            labels = _get_dataset_labels(dataset)
            if labels is not None:
                labels = torch.as_tensor(labels, dtype=torch.long)
                print("Labels:", torch.bincount(labels, minlength=2))
                print("First labels:", labels[:20])
            if use_weighted_train_sampler:
                sampler = _build_weighted_sampler(labels, dataset)
                shuffle = False

        partition_dataloader = instantiate(
            dataloader_config,
            dataset=dataset,
            collate_fn=collate_fn,
            drop_last=(dataset_partition == "train"),
            shuffle=shuffle,
            sampler=sampler,
            worker_init_fn=set_worker_seed,
        )
        dataloaders[dataset_partition] = partition_dataloader

    return dataloaders, batch_transforms


def _get_dataset_labels(dataset):
    if hasattr(dataset, "labels"):
        return list(dataset.labels)
    if hasattr(dataset, "indices") and hasattr(dataset, "dataset"):
        labels = _get_dataset_labels(dataset.dataset)
        if labels is None:
            return None
        return [labels[index] for index in dataset.indices]
    if hasattr(dataset, "datasets"):
        labels = []
        for nested_dataset in dataset.datasets:
            nested_labels = _get_dataset_labels(nested_dataset)
            if nested_labels is None:
                return None
            labels.extend(nested_labels)
        return labels
    return None


def _build_weighted_sampler(labels, dataset):
    if labels is None:
        raise ValueError("WeightedRandomSampler requires dataset.labels")
    if labels.ndim != 1:
        raise ValueError(f"Expected 1D labels tensor, got shape {tuple(labels.shape)}")
    if labels.shape[0] != len(dataset):
        raise ValueError(
            "WeightedRandomSampler labels length mismatch: "
            f"{labels.shape[0]} vs {len(dataset)}"
        )
    if not torch.isin(labels, torch.tensor([0, 1])).all():
        raise ValueError("WeightedRandomSampler expects labels 0 and 1")

    class_counts = torch.bincount(labels, minlength=2)
    if (class_counts == 0).any():
        raise ValueError(
            "WeightedRandomSampler requires both classes, "
            f"got counts={class_counts.tolist()}"
        )

    class_weights = 1.0 / class_counts.float()
    sample_weights = class_weights[labels]
    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(dataset),
        replacement=True,
    )
