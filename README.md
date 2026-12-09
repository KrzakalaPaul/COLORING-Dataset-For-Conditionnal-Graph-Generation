# COLORING

COLORING is a synthetic dataset of image/graph pairs.  Each integer image is a
Voronoi partition whose region adjacency is the target planar graph; adjacent
regions are assigned different color IDs.

Run [demo_defog_simplified.py](demo_defog_simplified.py) to generate COLORING in a PyTorch Geometric
format similar to DeFoG: `train.pt`, `val.pt`, and `test.pt`. Load one training
sample with PyTorch and PyG:

```python
import torch
from torch_geometric.data import InMemoryDataset
from torch_geometric.utils import to_dense_adj

dataset = InMemoryDataset(root=None)
dataset.data, dataset.slices = torch.load(
    "data/coloring_defog_16nodes_1000_pt/train.pt", map_location="cpu", weights_only=False
)
sample = dataset[0]
print(to_dense_adj(sample.edge_index, max_num_nodes=sample.num_nodes)[0])  # adjacency
print(sample.x)          # one-hot node colors
if "image" in sample:
    print(sample.image[0])  # pixels or a precomputed vector, per input type
```

- **Top row**: Input image  
- **Bottom row**: Target graph  

<p align="center">
  <img src="Coloring_Inputs.png" width="700" alt="Coloring dataset illustration">
</p>

---

Install the dependencies with `python3 -m pip install -r requirements.txt`.

For image-only pretrained embeddings, see the [CNN-VAE pipeline](image_vae/README.md).

## Generate a dataset

```python
from data_generation import create_coloring_dataset

create_coloring_dataset(
    "data/coloring_10",
    n_samples=100_000,
    n_pixels=32,
    n_nodes_max=10,
    n_nodes_min=4,
    n_colors=4,
    seed=1234,
)
```

This creates one dataset containing memory-mapped `.npy` files:

- `images.npy`: integer array of shape `(n_samples, n_pixels, n_pixels)`;
- `adjacency_matrices.npy`: boolean padded adjacency array of shape
  `(n_samples, n_nodes_max, n_nodes_max)`;
- `node_colors.npy`: integer padded node-color array of shape
  `(n_samples, n_nodes_max)`. Entries after each sample's `n_nodes` value are
  padding and must be ignored;
- `n_nodes.npy`: integer array of shape `(n_samples,)`.
- `summary.json`: generation parameters and array file metadata.

Color arrays use the smallest unsigned dtype that represents their color IDs
(usually `uint8`); `n_nodes.npy` similarly uses the smallest unsigned dtype
that represents `n_nodes_max`.

Generation displays a `tqdm` progress bar as worker processes complete samples.
It retries Voronoi draws with empty regions or regions disconnected under
four-neighbor connectivity before constructing or coloring the graph. This
ensures each newly generated node is exactly one four-connected image component,
including when same-color pixels touch only at a corner.
Generation also retries a draw if coloring exceeds 1,000 recursive search steps.
This limit applies only to dataset generation; an unlimited
`exact_color_graph` call remains available for a conclusive coloring result.
During generation, tied nodes and available colors are tried in seeded random
order. This avoids systematically favoring low color IDs and improves the
balance of colors within each sample, although equal class sizes are not
guaranteed.

Load a dataset lazily, including a slice of samples, with:

```python
import numpy as np

images = np.load("data/coloring_10/images.npy", mmap_mode="r")
image_batch = images[1_000:1_032]
```

## Create a WL-aware split

```python
from splitting import create_wl_split

summary = create_wl_split(
    "data/coloring_10",
    "data/coloring_10/folds.csv",
    train_fraction=0.9,
    valid_fraction=0.05,
    test_fraction=0.05,
    n_max_wl_test=10,
    seed=1234,
)
```

`folds.csv` has exactly one `train`, `valid`, or `test` value per sample, in
dataset-index order and without a header.  The splitter starts 1-WL from `node_colors`
and keeps every final WL-equivalence group in one fold.

Pass the same `seed` to repeat dataset generation or split tie-breaking
exactly. Without a generation seed, a fresh random dataset is created; a split
without a seed uses stable dataset-index order for ties.

## Export DeFoG-style `.pt` files

Run [demo_defog.py](demo_defog.py) to see dataset creation, WL splitting, and
conversion in sequence, with detailed options and either raw image or no image.
For 8-, 16-, 32-, or 64-node fixed settings with graph fingerprints or pretrained
image embeddings, use [demo_defog_simplified.py](demo_defog_simplified.py): edit
only `SETTING`, `N_GRAPHS`, and `INPUT_TYPE` at the top.
The demo saves a plot of a few image/graph pairs as `sample_preview.png` in the
output directory immediately after dataset creation.
This step additionally requires PyTorch and PyTorch Geometric in the environment.

```python
from defog_conversion import convert_to_defog_pt

paths = convert_to_defog_pt(
    "data/coloring_10",
    "data/coloring_10_pt",
    folds="data/coloring_10/folds.csv",  # Required; pass None for a random split.
    input_image="full",
    delete_source=False,
    seed=1234,
)
```

The converter writes `train.pt`, `val.pt`, and `test.pt`; COLORING's `valid`
fold becomes DeFoG's `val.pt`. Each file stores the PyG `(data, slices)` pair
used by DeFoG's processed dataset loader. Each graph has one-hot node colors
`x`, both directions of each edge in `edge_index`, binary one-hot `edge_attr`,
empty `y`, and `n_nodes`. `INPUT_TYPE` in the simplified demo selects the optional
`image` field:

| Mode | `image` field per graph |
| --- | --- |
| `None` | Omitted |
| `"fingerprint"` | 242 / 274 / 338 / 296 float32 graph features for 8 / 16 / 32 / 64 nodes |
| `"embedding"` | 128 float32 pretrained image features for 8 or 16 nodes |
| `"concat"` | Image then graph features: 370 / 402 floats for 8 / 16 nodes |
| `"full"` | Original uint8 pixels, shape `(1, H, W)` |

The two pretrained encoders and four fixed graph-motif vocabularies are tracked in
[artifacts/coloring_embeddings](artifacts/coloring_embeddings/README.md).
`precompute_embeddings(dataset_dir, input_image, fingerprint_workers=4)` in
[dataset_embeddings.py](dataset_embeddings.py) writes `fingerprints.npy` and/or
`image_embeddings.npy` in original sample order before conversion. Fingerprint
precomputation uses worker processes; image precomputation uses a GPU when
available and warns before falling back to CPU. The pretrained image encoders
are for exactly 8 nodes at 32×32 or 16 nodes at 64×64. The 32- and 64-node
settings use 128×128 images and support fingerprints and raw images;
`embedding` and `concat` raise an error until their encoders are available.

Pass `folds=None` explicitly to generate a seeded random 90/5/5 split without
running WL splitting. `input_image=None` gives a graph-only export.
`delete_source=True` removes the four original `.npy` files, any precomputed
feature arrays, `summary.json`, and a supplied folds CSV inside the source directory after
all three `.pt` files have been written and checked. Other files are retained.
The DeFoG model must still be adapted to consume `image` for image-conditioned
training; adding the field to `.pt` does not change the model's inputs.

## Load and visualize samples

```python
from dataset import ColoringDataset
from visualization import plot_graph, plot_image

train_dataset = ColoringDataset(
    "data/coloring_10",
    folds_csv="data/coloring_10/folds.csv",
    fold="train",
)
sample = train_dataset[0]
plot_image(sample.image)
plot_graph(sample.adjacency_matrix, sample.node_colors)
```

`ColoringDataset` is NumPy-only and opens arrays as read-only memory maps. A
sample contains an unpadded `adjacency_matrix` and `node_colors` values; these
together define its graph. It also contains its image, its
original dataset index, and its fold when available.

Both plotting functions leave titles unset by default; pass `title="..."` to
set one. `plot_graph` also accepts `node_positions`, an `(n_nodes, 2)` array;
without it, a Kamada--Kawai layout is computed.
By default, both plots use the yellow, blue, green, and red palette from
`Coloring_Inputs.png`; pass `cmap` to choose another Matplotlib colormap.

## Reconstruct a graph from an image

```python
from utils import get_graph

graph, adjacency_matrix, node_positions = get_graph(sample.image)
```

`get_graph` separates same-color connected components into nodes, reconstructs
the adjacency matrix from shared pixel boundaries, and estimates normalized
`(x, y)` node positions from component centers. The recovered graph equals the
one encoded by the image up to node permutation.

## Evaluate graphs

```python
from metrics import is_same, is_valid

target_graph = (sample.adjacency_matrix, sample.node_colors)
predicted_graph = (reconstructed_adjacency, reconstructed_graph.node_colors)

is_valid(predicted_graph)             # planar and properly colored
is_same(predicted_graph, target_graph)  # color-preserving isomorphism
```

Both metrics return `0` or `1`. `is_same` applies cheap graph invariants and a
stable labeled 1-WL test before exact planarity and VF2 isomorphism checks. 

## Canonize a graph

```python
from canonization import canonize_graph

canonized_adjacency, canonized_node_colors = canonize_graph(
    (sample.adjacency_matrix, sample.node_colors),
    wl_iterations=3,
)
```

The position-free WL/BFS ordering is adapted from
[GraViti](https://github.com/RomanBresson/GraViti) by Roman Bresson. It reduces
arbitrary node-order variance but, without geometric tie-breakers, unresolved
symmetries fall back to input indices. 

## References

```bibtex
@article{krzakala2024any2graph,
  title={Any2graph: Deep end-to-end supervised graph prediction with an optimal transport loss},
  author={Krzakala, Paul and Yang, Junjie and Flamary, R{\'e}mi and d'Alch{\'e}-Buc, Florence and Laclau, Charlotte and Labeau, Matthieu},
  journal={Advances in Neural Information Processing Systems},
  volume={37},
  pages={101552--101588},
  year={2024}
}

@article{krzakala2025quest,
  title={The quest for the GRAph Level autoEncoder (GRALE)},
  author={Krzakala, Paul and Melo, Gabriel and Laclau, Charlotte and d'Alch{\'e}-Buc, Florence and Flamary, R{\'e}mi},
  journal={arXiv preprint arXiv:2505.22109},
  year={2025}
}
```
