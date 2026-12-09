# Fixed COLORING representations

This tracked folder contains setting-specific fixed motif vocabularies and the
selected deterministic image encoders for 8 and 16 nodes. There are no trained
32- or 64-node image encoders yet.

| Artifact | Input | Output | Source |
| --- | --- | ---: | --- |
| `encoder_8.pt` | 32×32 color-ID image, exactly 8 nodes | 128 floats | Selected 8-node VAE checkpoint |
| `encoder_16.pt` | 64×64 color-ID image, exactly 16 nodes | 128 floats | Selected width-48 16-node VAE checkpoint |
| `vocabulary_8.json` | Four-color graph, at most 8 nodes | 242 floats | Exact 2–4-node motifs |
| `vocabulary_16.json` | Four-color graph, at most 16 nodes | 274 floats | Exact 2–4-node motifs |
| `vocabulary_32.json` | Four-color graph, at most 32 nodes | 338 floats | Exact 2–4-node motifs |
| `vocabulary_64.json` | Four-color graph, at most 64 nodes | 296 floats | Exact 2–3-node motifs |

The encoders contain only convolutional layers and the posterior-mean head.
Their weights are float32. `image_vae.prepare_artifacts` reproduces these
files from the local training checkpoints; no optimizer, decoder, or
log-variance parameters are included. `image_vae.encoder.load_encoder` loads
them with tensor-only PyTorch deserialization. Embeddings are deterministic.

The fingerprint coordinates are, in order:

1. Frequencies of connected, properly colored induced motifs (204 types for
   8/16/32 nodes, 34 types for 64 nodes), each divided by the number of possible
   vertex subsets of its size;
2. Color-by-degree frequencies (four colors × degrees 0 to `max_nodes-1`),
   divided by the graph's node count;
3. four node-color frequencies, divided by node count;
4. node count divided by the vocabulary's maximum and edge count divided by the planar maximum
   `max(1, 3*n_nodes-6)`.

The 8/16/32-node motif lists contain all 6 colored edges, 28 colored three-node
motifs, and 170 colored four-node motifs up to vertex reordering. The 64-node
vocabulary stops at three nodes to avoid enumerating 635,376 four-vertex
subsets for every graph. Color IDs are preserved. Every motif has its
own coordinate, with no hash buckets or vocabulary fitted to a dataset split.
Different whole graphs can still share the same counts. Concatenation puts
the 128 raw image features first, then the fingerprint (370 values total for
8 nodes, 402 for 16); the two blocks have not been standardized together.

In a 10,000-sample check of each independent pretraining corpus, the 8-node
graphs produced 7,038 distinct fingerprints; every repeated fingerprint we
checked represented an exactly isomorphic colored graph. All 10,000 sampled
16-node fingerprints were distinct. This is a sample check, not a proof that
the fingerprint uniquely identifies every possible graph.

From the repository root:

```python
from dataset_embeddings import precompute_embeddings

paths = precompute_embeddings("data/my_64_16_dataset", "concat", fingerprint_workers=4)
print(paths)  # fingerprints.npy and image_embeddings.npy
```
