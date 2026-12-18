# Vector search

Vector search with the full vectors on a drive. FAISS GPU IVF-PQ gives each query its top R candidates, one read path
(the arm) brings the pages that hold them into VRAM, and an exact float32 re-rank keeps the 10 nearest. Only the read
phase differs between arms: `vram` (all vectors in VRAM), `uring` (io_uring into pinned host RAM, then a copy), `cpuq`
(a polled reserved queue), `gpu` (GPU-issued P2P reads), `arb` and `arbz` (a tenant of the arbiter, requests from the
host or from the GPU), `skip` (no read). Arms, arguments and variables: the header comment of `vsearch.cu`.

## Layout

| Path | What it is |
|---|---|
| `vsearch.cu`, `vsearch_host.cpp` | The program, and its host-only half (packing for the drive, self-test). |
| `data.h`, `pages.h`, `recall.h`, `diagnostics.h`, `allocation_diagnostics.h` | What every arm shares: file formats, the page list, recall, diagnostics. |
| `read/` | One reader per arm, host staging, and the scatter kernel of the arbiter arms. |
| `pipeline/` | Two batches in flight (`VSEARCH_PIPELINE=2`, arms `uring`, `arb`, `arbz`): schedule, read thread, CUDA side. |
| `dataset/` | Dataset preparation: packing, FAISS index and exact ground truth (`prepare_dataset.py`), nested DEEP prefixes (`prepare_deep.py`, `deep_exact.cu`). |
| `experiments/` | The experiment suite: [experiments/README.md](experiments/README.md). |

## Build and test

```sh
make vsearch FAISS_DIR=... URING_DIR=...   # build/apps/vsearch/{vsearch,vsearch_host,dataset/deep_exact}
make check-host                            # vsearch_host --selftest, test_formats, pipeline/test_pipeline
make check-gpu-arbiter                     # read/test_scatter (GPU, no drive)
make check-vsearch-py                      # dataset and experiment tools (Python 3, numpy)
```

## Run

`prepare_dataset.py` writes, per row count N, the vectors packed for the drive (`packed-N.bin`), the index
(`index-N.faiss`) and the ground truth (`truth-N.bin`), beside `queries.fbin` and `manifest.json`. The program reads
`packed-N.bin` at byte FIRST of a partition that is not mounted (`vsearch_host repack` packs other float32 rows the same
way), or from a regular file with `VSEARCH_FILE` (arms `vram`, `uring`, `skip`):

```sh
python3 dataset/prepare_dataset.py prepare OUT --dim 96 --base-format fbin --base BASE --query-format fbin --queries Q
XMEM_PART=PARTITION VSEARCH_INDEX=OUT/index-N.faiss VSEARCH_QUERIES=OUT/queries.fbin VSEARCH_GT=OUT/truth-N.bin \
  build/apps/vsearch/vsearch uring FIRST LEN
```
