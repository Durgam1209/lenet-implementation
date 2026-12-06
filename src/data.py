from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


CLASS_NAMES = (
    "0",
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8",
    "9",
)
MNIST_MEAN = 0.1307
MNIST_STD = 0.3081


def make_train_loader(dataset, batch_size: int, seed: int, num_workers: int = 0):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        generator=torch.Generator().manual_seed(seed),
    )


def get_dataloaders(
    data_dir: str | Path = ".mnist-cache",
    batch_size: int = 64,
    seed: int = 42,
    train_size: int = 55_000,
    val_size: int = 5_000,
    num_workers: int = 0,
    download: bool = True,
):
    if train_size <= 0 or val_size <= 0:
        raise ValueError("Training and validation sizes must be positive.")

    transform = transforms.Compose(
        [
            transforms.Pad(2),
            transforms.ToTensor(),
            transforms.Normalize((MNIST_MEAN,), (MNIST_STD,)),
        ]
    )
    train_data = datasets.MNIST(
        root=str(data_dir),
        train=True,
        download=download,
        transform=transform,
    )
    test_data = datasets.MNIST(
        root=str(data_dir),
        train=False,
        download=download,
        transform=transform,
    )
    if train_size + val_size != len(train_data):
        raise ValueError(
            "Training and validation sizes must total the training dataset "
            f"size ({len(train_data)} examples)."
        )
    train_set, val_set = random_split(
        train_data,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(seed),
    )

    return {
        "train_dataset": train_set,
        "val_dataset": val_set,
        "test_dataset": test_data,
        "train_loader": make_train_loader(train_set, batch_size, seed, num_workers),
        "val_loader": DataLoader(
            val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers
        ),
        "test_loader": DataLoader(
            test_data, batch_size=batch_size, shuffle=False, num_workers=num_workers
        ),
    }
