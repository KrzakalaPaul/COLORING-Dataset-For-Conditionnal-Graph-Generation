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
  --dataset-dir data/vae_pretrain_64_16 --split val --n-samples 0

python -m image_vae.export \
  --checkpoint runs/vae_64_16/checkpoints/best.ckpt \
  --dataset-dir data/another_64_pixel_dataset \
  --output data/another_64_pixel_dataset/embeddings.npy
```

`evaluate` reports categorical cross-entropy, pixel accuracy, boundary pixel
accuracy, node-count error, and exact graph recovery of reconstructed images.
`--split val` or `--split test` uses the same seeded partition as training;
`--n-samples 0` evaluates the whole subset. `--split all` preserves the old
behavior of sampling the full dataset. Match `--seed`, `--val-fraction`, and
`--test-fraction` to the training run when you override their defaults.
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

`--latent-dim` (default 128), `--base-channels` (16), `--kl-weight` (0.0001),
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

For image-only weighting experiments, `--color-balance-power 0.5` weights
pixels by the inverse square root of their color's total area in that image.
`--component-balance-power 0.5` instead uses the area of each four-connected
same-color component. Component areas are computed from images alone and
cached as `component_areas.npy` in the dataset directory; the cache follows
training flips and rotations. Both options default to zero. The optional
`--edge-loss-weight` adds a separate boundary term; it was not used in the
selected checkpoint below.

## Tiny preset: initial local pilot

On 10,000 independently generated 32×32, 8-node images, four 20-epoch runs
used the same split, seed, batch size, and cosine schedule. The best checkpoints
gave these results on the 1,000-image validation subset:

| Width | KL weight | Boundary weight | Pixel accuracy | Boundary accuracy | Exact graph recovery |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 0.001 | 2 | 95.9% | 81.7% | 41.9% |
| 16 | 0.0001 | 2 | 96.8% | 85.7% | **43.1%** |
| 24 | 0.0001 | 2 | **97.3%** | **87.8%** | 41.3% |
| 16 | 0.0001 | 4 | 97.0% | 86.6% | 41.9% |

The width-16, KL-0.0001 run led this initial pilot. On the held-out 1,000-image
test subset, it reached 96.8%
pixel accuracy, 85.6% boundary accuracy, and 39.9% exact graph recovery.
The original default reached 95.8%, 81.6%, and 39.6%, respectively. These
are single-seed comparisons; the exact-graph difference is small.

## Extended tiny search

The next search kept the latent dimension at 128 and selected checkpoints using
validation data. A separate 100,000-image corpus was generated with seed 2028;
the fixed comparison set remained the 1,000-image validation subset of the
original 10,000-image corpus (seed 2027, split seed 1234). Exact graph recovery
was measured by `python -m image_vae.evaluate --split val --n-samples 0`.

| Training | Width | KL weight | Validation exact graph recovery |
| --- | ---: | ---: | ---: |
| 10k images, 60 epochs | 24 | 1e-6 | 54.2% |
| 10k images, 120 epochs | 32 | 1e-6 | 62.4% |
| 100k images, 80 epochs | 32 | 1e-6 | 78.0% |
| Previous checkpoint + 40 epochs | 32 | 1e-6 | 79.3% |
| Previous checkpoint + edge loss, 40 epochs | 32 | 1e-6 | 78.7% |
| Previous checkpoint + color balance, 40 epochs | 32 | 1e-6 | 80.2% |
| Previous checkpoint + component balance, 40 epochs | 32 | 1e-6 | 79.6% |
| Previous checkpoint + deterministic training, 40 epochs | 32 | 1e-6 | 79.3% |
| Color-balanced checkpoint + 20 epochs | 32 | 1e-6 | **80.6%** |

The selected local checkpoint is
`runs/vae_32_8_100k_hpo_w32_colorbalance05_final20/checkpoints/best.ckpt`.
Its 128-dimensional encoder has 975,684 trainable parameters. On the original
1,000-image test subset, it achieved 99.66% pixel accuracy, 98.38% boundary
accuracy, and 76.2% exact graph recovery. On the separate 10,000-image test
subset of the larger corpus, it achieved 99.66% pixel accuracy, 98.41%
boundary accuracy, and 81.25% exact graph recovery. The variation in exact
graph recovery between these subsets matters when comparing close candidates.

The two useful changes were more independently generated training images and
longer training. The final 40- and 20-epoch stages initialized from the
previous best checkpoint using `--init-checkpoint`, which loads weights and
starts a fresh AdamW optimizer and cosine schedule. The last two stages used
`--color-balance-power 0.5` to give rare colors within each image more weight.
`--edge-loss-weight 0.2` and `--deterministic-train` were tested but did not
improve exact graph recovery here. All graph scores above used the same
resolution and 128-dimensional latent.
The component-balance run used `--component-balance-power 0.5` and the same
initial checkpoint, training duration, and fixed validation set as the
40-epoch color-balance run. It did not improve exact graph recovery over
color balance in this experiment.

## Repeat the weighting comparison on new images

From the repository root, run:

```bash
python -m image_vae.compare_weighting
```

This **replaces** `data/vae_32_8_100k_seed2028` with 100,000 newly generated
32×32, 8-node images (generation seed 3031). Three variants train independently
from epoch 1 for 120 continuous epochs: global color weighting with boundary
weight 2, local component weighting with boundary weight 2, and global color
weighting with boundary weight 1 (no extra boundary emphasis). AdamW state is
preserved throughout each run, with one cosine schedule over 75,000 steps.
All three use identical splits, architecture, random seed, and training duration.
The script evaluates exact graph recovery on
all held-out validation and test images and writes
`runs/vae_32_8_weight_comparison_seed3031/comparison.json`. Existing training
runs are retained. The run directory must be fresh. Use `--dataset-dir`,
`--run-dir`, `--samples`, or `--generation-seed` to change those defaults;
`--accelerator cpu` is available if needed.

## Overnight sweep for 16- and 64-node images

Run from the repository root on the local GPU:

```bash
python -m image_vae.overnight_sweep
```

The script generates separate image-only pretraining corpora and runs four
configurations per setting. All use a 128-dimensional latent, global color
weighting with power 0.5, AdamW, and one cosine schedule across the full run.
The candidates vary one parameter at a time around the baseline:

| Setting | Images | Batch | Epochs | Baseline width | Wider width | KL weights tried | Boundary weights tried |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64×64, 16 nodes | 100,000 | 128 | 100 | 32 | 48 | 1e-6, 1e-5 | 2, 1 |
| 128×128, 64 nodes | 40,000 | 64 | 80 | 24 | 32 | 1e-6, 1e-5 | 2, 1 |

The wider, higher-KL, and boundary-weight-1 runs each differ from the baseline
in only that parameter. Candidate selection uses exact graph recovery on a
fixed 2,000-image validation subset; node-count error and reconstruction
accuracy break ties. The selected candidate for each setting is then scored
on the full validation and test subsets. Training reads only images; graph
recovery is evaluation-only. Results are saved in
`runs/vae_overnight_small_large/results.json`, with interim scores in
`validation_summary.json`. Re-running the same command skips finished runs
and resumes an interrupted run from `last.ckpt`, preserving its optimizer and
scheduler state. Use `--wandb-mode online` to upload logs directly; the default
keeps W&B logs offline. Use `--presets small` or `--presets large` to run only
one setting in a fresh `--run-root`.
