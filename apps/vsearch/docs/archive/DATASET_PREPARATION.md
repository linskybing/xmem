# Dataset preparation

For the public DEEP1B prefixes used by E11–E13 and E16, follow the staged [DEEP scalability preparation guide](DEEP_SCALABILITY.md). The fixture and generic input workflow below remain available.

Run the tool with Python 3.11 or newer. Input, packing, artifact hashing and validation use the standard library. Preparing exact truth requires installed NumPy. CPU IVF-PQ training, serialization and optional manifest index validation use the installed FAISS Python bindings. FAISS Python CPU serialization must be compatible with the GPU FAISS used by the application.

## Tiny fixture

```sh
python3 apps/vsearch/prepare_dataset.py fixture ./fixture
python3 apps/vsearch/prepare_dataset.py validate ./fixture --require-index
```

The fixture uses 256 clustered 16-dimensional base rows, four queries, squared L2, and IVF-PQ `nlist=1, M=4, nbits=8`. Use `VSEARCH_NPROBE=1`, `VSEARCH_BATCH=1` or `2`, `VSEARCH_R=60` and the 16384-byte logical range. FAISS may warn that 256 samples is below its recommended clustering sample size. The fixture deliberately uses the minimum required for the eight-bit codebook. With `--without-index`, the fixture exercises packing, queries, truth and manifest validation and needs a matching index before running scored search.

FP32 inputs must be little endian. For headerless input use `--base-format raw`. For an eight-byte count-and-dimension header use `--base-format fbin`. Both require `--base FILE`. Use the corresponding query options independently. Only selected external base rows are scanned for nonfinite values. An input file cannot supply dimension or element type metadata in headerless mode, so those are part of the caller's format declaration. `--base-format generated --rows N` supports uniform, Gaussian and clustered distributions. Generated base and queries use independent seeds, share fixed cluster centers, and produce the same bytes across chunk sizes on the same Python implementation. The manifest records Python and NumPy versions.

## Production prefixes

The teammate's dataset, preprocessing, query corpus, IVF-PQ settings and training procedure remain unknown. Supply them before reproducing the original experiments. Confirm that the selected GPU FAISS supports the specified PQ code size, subquantizer configuration and GPU clone options. The preparer checks CPU configuration. The deployment fixture checks GPU cloning.

```sh
# Set BASE, QUERIES, DIM, NLIST, M, NBITS, TRAIN_SIZE, TRAIN_SEED and K from the dataset owner.
python3 apps/vsearch/prepare_dataset.py prepare ./dataset-prefixes \
  --base-format fbin --base "$BASE" --query-format fbin --queries "$QUERIES" \
  --dim "$DIM" --prefix 1000000 --prefix 10000000 --prefix 40000000 \
  --metric l2 --nlist "$NLIST" --m "$M" --nbits "$NBITS" --train-size "$TRAIN_SIZE" \
  --train-seed "$TRAIN_SEED" --k "$K" --chunk 8192 --base-tile 8192 --query-tile 16
python3 apps/vsearch/prepare_dataset.py validate ./dataset-prefixes --require-index
```

Add `--prefix 30000000` or `--prefix 100000000` when the source and storage budget permit. Add `--share-packed` when all smaller prefixes end on a page boundary. Pass each experiment's `first` and `length` from the manifest to vsearch. A shared packed file still has separate index and truth artifacts per cardinality. Output must be a new directory. Preparation writes the manifest after artifact checks, and normal exceptions remove the newly created output directory. An interrupted process can leave a directory without `manifest.json`. Validation requires the manifest and rejects unexpected format, checksum, layout, length, padding, count, or ID metadata.

With `--shared-training`, training samples the largest prefix and one incremental add pass writes independent CPU index checkpoints. The default trains independently on each prefix. Use `--trained PATH` to reuse a compatible trained empty CPU database from an earlier run. Supply the original training configuration for provenance. The IVF-PQ parameters and empty state are checked against the imported index. Training sample count and seed are supplied provenance for imported models. Use immutable source files during preparation. Packing checks the prepared bytes against the selected source rows. Index and truth read the packed snapshot.

## Resource estimates

For 96 dimensions, each page contains ten 384-byte vectors and 256 padding bytes. A shared maximum-size file occupies 0.410, 4.096, 12.288, 16.384 or 40.960 GB at 1M, 10M, 30M, 40M or 100M vectors. Separate files add those sizes. For each IVF-PQ index, budget roughly `N * (ceil(M * nbits / 8) + 8)` bytes for codes and IDs plus centroids, codebooks and serialization overhead. Budget `8 + 4*nq*dim` bytes for the query file and `8 + 8*nq*k` bytes per truth file. Keep space for the input, every saved checkpoint and any existing artifacts.

Packing uses input chunks and one page buffer. Exact search uses a base tile, one FP64 coordinate-difference tile at a time, query tiles and `O(query_tile*k)` retained neighbors. At 8192 base rows and 96 dimensions, two FP64 tiles and one FP32 input tile account for about 15 MiB before sort scratch, I/O buffers and Python overhead. Exact work scales as `O(nq*N*dim)` per experiment. Each query tile scans the prefix. CPU time and repeated packed reads can dominate larger preparations. Truth ranks by the directly accumulated FP64 squared L2 distance then ID, and rounds the selected distances to FP32 for storage. Distinct FP64 distances can round to the same FP32 value. Scored application rerank uses FP32.

FAISS training additionally holds the FP32 representative sample (`4 * train_size * dim` bytes), sampled row IDs, Python sampling temporaries, and FAISS workspaces. The populated CPU index holds its database codes and IDs in memory. Memory use during load, training, storage and GPU cloning depends on FAISS.
