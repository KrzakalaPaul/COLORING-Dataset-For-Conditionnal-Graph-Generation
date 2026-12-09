"""Small shape and metric checks for the optional image-only pipeline."""

import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

_HAS_LIGHTNING = importlib.util.find_spec("lightning") is not None
if _HAS_LIGHTNING:
    import torch

    from image_vae.data import (
        ImageDataModule, ImageDataset, component_area_map, ensure_component_areas,
    )
    from image_vae.metrics import boundary_mask, graph_recovery
    from image_vae.model import ConvVAE
    from image_vae.module import ImageVAEModule


@unittest.skipUnless(_HAS_LIGHTNING, "image VAE dependencies are optional")
class ImageVAETests(unittest.TestCase):
    def test_component_area_cache_and_augmentation(self):
        diagonal = np.array([[0, 1], [1, 0]], dtype=np.uint8)
        self.assertTrue(np.array_equal(component_area_map(diagonal), np.ones((2, 2))))
        with TemporaryDirectory() as temp:
            path = Path(temp)
            image = np.zeros((32, 32), dtype=np.uint8)
            image[:, 16:] = 1
            image[0, 0] = 2
            np.save(path / "images.npy", image[None])
            ensure_component_areas(path)
            dataset = ImageDataset(path, augment=True, use_component_areas=True)
            for _ in range(16):
                transformed, areas = dataset[0]
                self.assertTrue(np.array_equal(
                    component_area_map(transformed.numpy()), areas.numpy()
                ))

    def test_cosine_schedule_reaches_floor_and_stays_there(self):
        model = ImageVAEModule(
            n_pixels=32, base_channels=8, scheduler_steps=4,
            learning_rate=1e-3, min_learning_rate=1e-5,
        )
        configuration = model.configure_optimizers()
        optimizer = configuration["optimizer"]
        scheduler = configuration["lr_scheduler"]["scheduler"]
        self.assertEqual(configuration["lr_scheduler"]["interval"], "step")
        rates = [optimizer.param_groups[0]["lr"]]
        for _ in range(6):
            optimizer.step()
            scheduler.step()
            rates.append(optimizer.param_groups[0]["lr"])
        self.assertAlmostEqual(rates[0], 1e-3)
        self.assertTrue(all(a >= b for a, b in zip(rates, rates[1:])))
        for rate in rates[4:]:
            self.assertAlmostEqual(rate, 1e-5)

    def test_training_augmentation_preserves_colors_and_validation_orientation(self):
        with TemporaryDirectory() as temp:
            path = Path(temp)
            image = np.zeros((32, 32), dtype=np.uint8)
            image[:16, 16:] = 1
            image[16:, :16] = 2
            image[16:, 16:] = 3
            np.save(path / "images.npy", np.stack((image, image, image)))
            data = ImageDataModule(
                path, batch_size=1, val_fraction=0.25, test_fraction=0.25
            )
            data.setup()

            self.assertTrue(np.array_equal(data.val_set[0].numpy(), image))
            self.assertTrue(np.array_equal(data.test_set[0].numpy(), image))
            train, val, test = (
                set(subset.indices)
                for subset in (data.train_set, data.val_set, data.test_set)
            )
            self.assertFalse(train & val)
            self.assertFalse(train & test)
            self.assertFalse(val & test)
            seen = set()
            for _ in range(32):
                transformed = data.train_set[0].numpy()
                self.assertEqual(np.bincount(transformed.ravel()).tolist(), [256] * 4)
                seen.add(transformed.tobytes())
            self.assertGreater(len(seen), 1)

    def test_all_resolutions_and_tunable_latent(self):
        for n_pixels in (32, 64, 128):
            with self.subTest(n_pixels=n_pixels):
                model = ConvVAE(n_pixels, latent_dim=7, base_channels=8)
                images = torch.zeros((2, n_pixels, n_pixels), dtype=torch.long)
                logits, mu, logvar = model(images, sample_latent=False)
                self.assertEqual(logits.shape, (2, 4, n_pixels, n_pixels))
                self.assertEqual(mu.shape, (2, 7))
                self.assertEqual(logvar.shape, (2, 7))

    def test_boundary_and_graph_metrics(self):
        image = torch.tensor([[[0, 0], [1, 1]]])
        self.assertTrue(boundary_mask(image).all())
        node_error, same = graph_recovery(image[0].numpy(), image[0].numpy())
        self.assertEqual((node_error, same), (0, 1))


if __name__ == "__main__":
    unittest.main()
