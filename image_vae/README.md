# Image-only COLORING VAE

This folder trains an encoder on COLORING images without reading graph labels.
Use a **separately generated corpus** for pretraining: even unlabeled training
on a colleague's eventual test images would expose the encoder to those inputs.
The encoder returns a deterministic posterior mean of 128 floats by default.

## Local test

From the repository root, install `image_vae/requirements.txt` in a PyTorch
environment. These commands create three independent pretraining corpora and run
short CPU checks. `--wandb-mode offline` records W&B runs locally without a
login; omit it after `wandb login` to send runs to the default
`coloring-image-vae` project:

```bash
python -m image_vae.train --preset tiny \
  --dataset-dir data/vae_pretrain_32_8 --run-dir runs/vae_32_8 \
  --generate-samples 64 --generation-seed 2200 \
  --epochs 1 --batch-size 8 --base-channels 8 --accelerator cpu \
  --wandb-mode offline

python -m image_vae.train --preset small \
  --dataset-dir data/vae_pretrain_64_16 --run-dir runs/vae_64_16 \
  --generate-samples 64 --generation-seed 2201 \
  --epochs 1 --batch-size 8 --base-channels 8 --accelerator cpu \
  --wandb-mode offline

python -m image_vae.train --preset large \
  --dataset-dir data/vae_pretrain_128_64 --run-dir runs/vae_128_64 \
  --generate-samples 64 --generation-seed 2202 \
  --epochs 1 --batch-size 8 --base-channels 8 --accelerator cpu \
  --wandb-mode offline
```

`tiny` means 32×32 images with exactly 8 nodes, `small` means 64×64 images
with exactly 16 nodes, and `large` means 128×128 images with exactly 64 nodes.
The generator writes graphs as usual, but the VAE's DataLoader opens **only**
`images.npy`. By default, 10% of the pretraining corpus is held out for
validation and a separate 10% for test previews; the training subset gets
the remaining 80%. During training, each image receives a random multiple
of a 90° rotation and an optional horizontal flip. Validation, evaluation,
and export use the original image orientation. The CPU examples use width 8
for speed; omit `--base-channels 8` to use the default width of 16. For a real
run, use many more independently generated images and more epochs. Rerunning
training on an existing corpus uses
`--generate-samples 0`; generation refuses to overwrite an existing corpus.

After every epoch, `runs/.../previews/epoch_0001.png`, `epoch_0002.png`, etc.
show the first 20 test images next to their deterministic reconstructions.
If the test subset has fewer than 20 images, the plot uses all of them. The
same figure is also logged to W&B as `test/reconstructions`. Preview images are
never augmented and do not affect checkpoint selection, which uses validation
loss. Adjust the split with `--val-fraction` and `--test-fraction`.

## Evaluation and export

```bash
python -m image_vae.evaluate \
  --checkpoint runs/vae_64_16/checkpoints/best.ckpt \
  --dataset-dir data/vae_pretrain_64_16 --n-samples 32

python -m image_vae.export \
  --checkpoint runs/vae_64_16/checkpoints/best.ckpt \
  --dataset-dir data/another_64_pixel_dataset \
  --output data/another_64_pixel_dataset/embeddings.npy
```

`evaluate` reports categorical cross-entropy, pixel accuracy, boundary pixel
accuracy, node-count error, and exact graph recovery of reconstructed images.
The graph metrics use `get_graph` **after training**, solely to assess whether
the image reconstruction preserved topology. `export` saves a float32 array of
shape `(n_samples, latent_dim)` in original `images.npy` order. The saved
checkpoint contains the encoder, decoder, and architecture hyperparameters.
The export dataset must have the same image resolution and color IDs as the
pretraining corpus.

To embed an image batch directly, load the checkpoint and call the module.
Images must be integer color maps with shape `(batch, pixels, pixels)`:

```python
from image_vae.module import ImageVAEModule

encoder = ImageVAEModule.load_from_checkpoint(
    "runs/vae_64_16/checkpoints/best.ckpt", map_location="cpu"
).eval()
embeddings = encoder(images)  # (batch, latent_dim), deterministic
```

## Parameters to tune

`--latent-dim` (default 128), `--base-channels` (16), `--kl-weight` (0.001),
`--boundary-weight` (2), and `--learning-rate` (0.001) control the model.
AdamW uses a step-based cosine schedule: `--scheduler-steps` defaults to 10,000
optimizer updates and `--min-learning-rate` defaults to 0.00001. The learning
rate stays at that minimum after the specified number of steps. For a short
local run, set `--scheduler-steps` to roughly the number of training batches
across all epochs to see the full decay.
`--epochs` (10) and `--batch-size` (32) control training. The reconstruction
loss is categorical cross-entropy on integer color IDs, with optional extra
weight on pixels adjacent to a color boundary. The KL term regularizes the
Gaussian latent. Each epoch logs `train/` and `val/` total loss, weighted
reconstruction loss, unweighted cross-entropy, raw KL, weighted KL contribution,
pixel accuracy, and boundary accuracy to both CSV and W&B. The learning rate
is logged each optimizer step. The run config also
records the preset, seeds, dataset path, and hyperparameters. Use
`--wandb-project`, `--wandb-entity`, and `--wandb-name` to organize runs, or
`--wandb-mode disabled` for CSV only. Lightning saves `best.ckpt`, `last.ckpt`,
and CSV logs in the run directory. `--help` lists all arguments.
