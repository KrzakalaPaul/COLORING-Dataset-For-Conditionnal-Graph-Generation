"""Memory-mapped COLORING images for image-only VAE training."""

from __future__ import annotations

from pathlib import Path

import lightning.pytorch as pl
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class ImageDataset(Dataset):
    """Read only ``images.npy`` and keep original sample order when unfiltered."""

    def __init__(
        self,
        dataset_dir: str | Path,
        indices: np.ndarray | None = None,
        augment: bool = False,
    ):
        self.path = Path(dataset_dir) / "images.npy"
        images = np.load(self.path, mmap_mode="r")
        if images.ndim != 3 or images.shape[1] != images.shape[2]:
            raise ValueError("images.npy must have shape (samples, pixels, pixels).")
        self.n_pixels = int(images.shape[1])
        self.indices = (
            np.arange(images.shape[0], dtype=np.int64)
            if indices is None
            else np.asarray(indices, dtype=np.int64)
        )
        self.augment = augment
        self._images = None  # Open lazily in each DataLoader worker.

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> torch.Tensor:
        if self._images is None:
            self._images = np.load(self.path, mmap_mode="r")
        image = np.array(self._images[int(self.indices[index])], copy=True)
        image_ids = torch.from_numpy(image).long()
        if self.augment:
            # The eight square symmetries preserve colors, regions, and adjacency.
            image_ids = torch.rot90(image_ids, int(torch.randint(4, ()).item()), (0, 1))
            if bool(torch.rand(()) < 0.5):
                image_ids = torch.flip(image_ids, (1,))
        return image_ids


class ImageDataModule(pl.LightningDataModule):
    """Seeded, disjoint image-only train/validation/test subsets."""

    def __init__(
        self,
        dataset_dir: str | Path,
        batch_size: int = 32,
        val_fraction: float = 0.1,
        test_fraction: float = 0.1,
        num_workers: int = 0,
        seed: int = 1234,
    ):
        super().__init__()
        self.dataset_dir = Path(dataset_dir)
        self.batch_size = batch_size
        self.val_fraction = val_fraction
        self.test_fraction = test_fraction
        self.num_workers = num_workers
        self.seed = seed

    def setup(self, stage: str | None = None) -> None:
        images = ImageDataset(self.dataset_dir)
        if (
            len(images) < 3
            or not 0 < self.val_fraction < 1
            or not 0 < self.test_fraction < 1
            or self.val_fraction + self.test_fraction >= 1
        ):
            raise ValueError("Need at least three images and positive validation/test fractions summing to less than one.")
        order = np.random.default_rng(self.seed).permutation(len(images))
        n_val = max(1, round(len(images) * self.val_fraction))
        n_test = max(1, round(len(images) * self.test_fraction))
        if n_val + n_test >= len(images):
            raise ValueError("Validation and test subsets leave no training images.")
        self.train_set = ImageDataset(self.dataset_dir, order[n_val + n_test:], augment=True)
        self.val_set = ImageDataset(self.dataset_dir, order[:n_val])
        self.test_set = ImageDataset(self.dataset_dir, order[n_val : n_val + n_test])
        self.n_pixels = images.n_pixels

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_set,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_set,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
        )

    def test_dataloader(self) -> DataLoader:
        return DataLoader(
            self.test_set,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
        )
