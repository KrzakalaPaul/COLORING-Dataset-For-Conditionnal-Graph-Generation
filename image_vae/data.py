"""Memory-mapped COLORING images for image-only VAE training."""

from __future__ import annotations

import os
from pathlib import Path
from tempfile import TemporaryDirectory

import lightning.pytorch as pl
import numpy as np
import torch
from scipy import ndimage
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm


def component_area_map(image: np.ndarray) -> np.ndarray:
    """Return the area of each pixel's same-color 4-connected component."""
    areas = np.empty(image.shape, dtype=np.uint16)
    for color in np.unique(image):
        mask = image == color
        labels, _ = ndimage.label(mask)
        sizes = np.bincount(labels[mask].ravel())
        areas[mask] = sizes[labels[mask]]
    return areas


def ensure_component_areas(dataset_dir: str | Path) -> Path:
    """Build a reusable image-derived area cache, atomically if absent or stale."""
    directory = Path(dataset_dir)
    images_path = directory / "images.npy"
    areas_path = directory / "component_areas.npy"
    images = np.load(images_path, mmap_mode="r")
    if areas_path.exists() and areas_path.stat().st_mtime_ns >= images_path.stat().st_mtime_ns:
        areas = np.load(areas_path, mmap_mode="r")
        if areas.shape == images.shape and areas.dtype == np.uint16:
            return areas_path
    with TemporaryDirectory(prefix=".component-areas-", dir=directory) as temp:
        staged = Path(temp) / "component_areas.npy"
        areas = np.lib.format.open_memmap(staged, mode="w+", dtype=np.uint16, shape=images.shape)
        for index in tqdm(range(len(images)), desc="Caching component areas", unit="image"):
            areas[index] = component_area_map(images[index])
        areas.flush()
        del areas
        os.replace(staged, areas_path)
    return areas_path


class ImageDataset(Dataset):
    """Read only ``images.npy`` and keep original sample order when unfiltered."""

    def __init__(
        self,
        dataset_dir: str | Path,
        indices: np.ndarray | None = None,
        augment: bool = False,
        use_component_areas: bool = False,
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
        self.areas_path = self.path.parent / "component_areas.npy" if use_component_areas else None
        self._images = None  # Open lazily in each DataLoader worker.
        self._areas = None

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if self._images is None:
            self._images = np.load(self.path, mmap_mode="r")
        sample_index = int(self.indices[index])
        image = np.array(self._images[sample_index], copy=True)
        image_ids = torch.from_numpy(image).long()
        areas = None
        if self.areas_path is not None:
            if self._areas is None:
                self._areas = np.load(self.areas_path, mmap_mode="r")
            areas = torch.from_numpy(np.array(self._areas[sample_index], copy=True)).long()
        if self.augment:
            # The eight square symmetries preserve colors, regions, and adjacency.
            turns = int(torch.randint(4, ()).item())
            image_ids = torch.rot90(image_ids, turns, (0, 1))
            if areas is not None:
                areas = torch.rot90(areas, turns, (0, 1))
            if bool(torch.rand(()) < 0.5):
                image_ids = torch.flip(image_ids, (1,))
                if areas is not None:
                    areas = torch.flip(areas, (1,))
        return image_ids if areas is None else (image_ids, areas)


class ImageDataModule(pl.LightningDataModule):
    """Seeded, disjoint image-only train/validation/test subsets."""

    def __init__(
        self,
        dataset_dir: str | Path,
        batch_size: int = 32,
        val_fraction: float = 0.1,
        test_fraction: float = 0.1,
        use_component_areas: bool = False,
        num_workers: int = 0,
        seed: int = 1234,
    ):
        super().__init__()
        self.dataset_dir = Path(dataset_dir)
        self.batch_size = batch_size
        self.val_fraction = val_fraction
        self.test_fraction = test_fraction
        self.use_component_areas = use_component_areas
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
        self.train_set = ImageDataset(
            self.dataset_dir, order[n_val + n_test:], augment=True,
            use_component_areas=self.use_component_areas,
        )
        self.val_set = ImageDataset(
            self.dataset_dir, order[:n_val],
            use_component_areas=self.use_component_areas,
        )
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
