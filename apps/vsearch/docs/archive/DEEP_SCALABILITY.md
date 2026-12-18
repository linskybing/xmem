# DEEP scalability preparation

`prepare_deep.py` builds the six nested public DEEP1B prefixes for E11–E13 and supplies the same inputs for E16. The experiment suite uses the export directly for E11–E13. E16 comparison with xmem uses a separate experiment workflow. The original DEEP10M under `$HOME/deps/data` remains the default for the other baseline groups. The scalability export points to a separately trained DEEP10M index.

## Source and file formats

- Yandex publishes 1,000,000,000 96-dimensional FP32 image embeddings and 10,000 public queries. The benchmark loader uses Yandex's `DEEP/base.1B.fbin` and `DEEP/query.public.10K.fbin`. Both start with two little-endian 32-bit integers for count and dimension, followed by row-major FP32. [Yandex dataset announcement](https://research.yandex.com/blog/benchmarks-for-billion-scale-similarity-search) · [Benchmark source and endpoint selection](https://raw.githubusercontent.com/harsha-simhadri/big-ann-benchmarks/main/benchmark/datasets.py)
- The original base object must be 384,000,000,008 bytes including its header. The downloader first requests bytes 0–7 and verifies the exact `206 Partial Content`, total object length and original header. All payload requests use exact validated ranges. It writes a 100,000,000-row header into its own fbin and downloads original offsets 8 through 38,400,000,007. HTTPS endpoints, Range support and validators are checked at execution.
- The benchmark publishes official `GT_10M/deep-10M` and `GT_100M/deep-100M` for the respective crops of this same base. Competition k-NN files contain an eight-byte `(nq, k)` header, a row-major int32 ID matrix and a row-major FP32 distance matrix. The vsearch reader uses the same layout with nonnegative 32-bit IDs. [Benchmark subset preparation](https://raw.githubusercontent.com/harsha-simhadri/big-ann-benchmarks/main/benchmark/datasets.py) · [Benchmark k-NN file reader](https://raw.githubusercontent.com/harsha-simhadri/big-ann-benchmarks/main/benchmark/dataset_io.py)
- The query stage downloads the bounded official query artifact, records its SHA-256 and checks the length and SHA-256 of the existing query fbin when given `--existing-queries`. The official truth import checks 10,000 queries, top-100, exact file size, unique in-range IDs and finite ordered distances. It recomputes squared L2 in FP64 for every returned query/ID pair against the selected prefix. If the pairs match Euclidean distances, it squares them for vsearch. A match uses relative tolerance `2e-4` and absolute tolerance `2e-6`. The receipt records the source SHA-256 and distance representation. The ranking itself comes from the published benchmark file. Pairwise verification cannot establish that an omitted vector is farther away.
- The packed file uses 4,096-byte pages with ten sequential 384-byte vectors and 256 zero padding bytes. All six entries start at byte zero. Each logical length stops at its own final page. The pack stage compares all stored FP32 words and padding with the fbin before publication.

| Prefix | Packed logical bytes | Estimated serialized IVF-PQ bytes | VRAM prediction |
| --- | ---: | ---: | --- |
| DEEP10M | 4,096,000,000 | 433,554,432 | fit |
| DEEP20M | 8,192,000,000 | 833,554,432 | fit |
| DEEP30M | 12,288,000,000 | 1,233,554,432 | auto |
| DEEP40M | 16,384,000,000 | 1,633,554,432 | oom |
| DEEP50M | 20,480,000,000 | 2,033,554,432 | oom |
| DEEP100M | 40,960,000,000 | 4,033,554,432 | oom |

The VRAM reader allocates the full packed logical byte range. Available VRAM, the GPU FAISS clone and other buffers affect the 20M and 30M boundary. Review E11's observed outcome and allocation stage independently of the predictions. Export accepts repeatable overrides such as `--vram 20=auto`. Use `--config-name scalability-20m-auto.json` to publish an additional configuration alongside an existing export.

## Resource budget

| Artifact or working allocation | Default bytes |
| --- | ---: |
| DEEP100M fbin including header | 38,400,000,008 |
| Shared packed file | 40,960,000,000 |
| Six IVF-PQ snapshots | 10,201,326,592 |
| Trained empty IVF-PQ allowance | 33,554,432 |
| Canonical public query fbin | 3,840,008 |
| Six top-100 ground truths | 48,000,048 |
| Current exact checkpoint and its atomic replacement | 16,016,400 |
| Filesystem metadata, receipts and additional temporary allowance | 134,217,728 |
| Peak additional disk usage in an empty workspace | 89,796,955,216 |
| Default disk reserve | 12,884,901,888 |

The default plan peaks at about **83.63 GiB**. With the 12 GiB reserve it requires **95.63 GiB** available at preflight. An actual 127 GiB starting balance would leave approximately 43.37 GiB free at peak. Use current measured free space. The estimates count the destination and its staged version once because file data is published on the same filesystem. A compact index uses roughly 32 PQ bytes and eight ID bytes per row plus an allowance of 32 MiB for centroids, codebooks and serialized metadata. A previous exact checkpoint and the pending checkpoint coexist briefly. Interrupted downloads consume the reported committed bytes plus at most one uncommitted 64 MiB range. There is one fbin and one shared packed file.

With `--index-checkpoint-millions 10`, budget **3,633,554,432 additional bytes** (3.38 GiB) and **93,430,509,648 bytes** (87.01 GiB) at peak. With the reserve, preflight requires **99.01 GiB**. Two rolling snapshots can coexist while the new one is serialized and verified. This occurs before the final 100M write, so the disk space already budgeted for that write covers the older rolling snapshot. Only the newest rolling snapshot overlaps final serialization. Pass the same checkpoint interval to preflight and index construction. A previous run's retained scratch after an uncatchable kill still consumes filesystem space.

Host budgets are about **8.49 GiB** for training, **13.27 GiB** for index construction and validation, and **1.11 GiB** for the default exact run, plus a 4 GiB host reserve. The training estimate allows six times the FP32 sample bytes plus 3 GiB for FAISS clustering assignments, distances, residual or sampled copies, centroid data, BLAS blocks and allocator overhead. FAISS grows the ID and code vectors for each inverted list independently. Index preflight now allows three times the compact serialized size plus 2 GiB to cover spare vector capacity, old buffers during reallocation, and encoding workspaces. Serialization spills to disk and reopen verification uses mmap on Linux. These are conservative estimates for the configured FAISS path and standard vector allocation growth. Use measured peak RSS to check the target build. Linux preflight reads available memory and exposed cgroup v2 limits. [FAISS inverted lists](https://raw.githubusercontent.com/facebookresearch/faiss/main/faiss/invlists/InvertedLists.cpp) · [FAISS clustering](https://raw.githubusercontent.com/facebookresearch/faiss/main/faiss/Clustering.cpp) · [FAISS distance and BLAS workspaces](https://raw.githubusercontent.com/facebookresearch/faiss/main/faiss/utils/distances.cpp)

The worker's default explicit CUDA buffers total **63,488,004 bytes** (60.55 MiB) under a 512 MiB cap. They include two FP32 database tiles, one FP32 query tile, two arrays of 64-bit keys of size `ceil(base_tile/1024) * query_tile * k`, and a status word. Preflight recomputes this amount when tile sizes or k change. At runtime the worker requires another 256 MiB of free device headroom after CUDA context initialization. The benchmark reports explicit allocation and device free memory after context initialization and again after allocating buffers. These samples can include activity from other processes and do not measure transient CUDA high-water usage.

`plan`, `preflight` and `--dry-run` perform read-only metadata checks. On a host that denies resource measurements, the plan reports an unavailable value and preflight returns a failure. A real stage reruns its resource checks under the shared lock before opening large inputs. Change reserves with `--disk-reserve` and `--host-reserve` in bytes. Reuse credit in preflight is based on artifact receipts and filesystem metadata. A stage verifies content hashes before reusing an artifact.

## Exhaustive ground truth

The standalone CUDA worker uses the existing CUDA toolkit and CUB on logical CUDA device 0, with the usual `CUDA_VISIBLE_DEVICES` mapping. The host reads each DB tile once, transfers it to the GPU, and evaluates it against all query tiles before advancing. It retains top-k for every query and takes a snapshot at each of 20M, 30M, 40M and 50M. At 50M this evaluates 500 billion squared distances. The fbin traversal covers 19.2 GB of vector payload, plus the earlier standalone SHA-256 verification of the fbin.

Each CUDA block sorts 1,024 distances by a single key containing nonnegative FP32 distance bits and the global numeric ID. Pairwise merges reduce the block lists to the tile's top-k on the GPU. The host merges those retained keys with the existing top-k for each query. Any vector excluded from a block's top-k already has k preceding vectors in that block, so no discarded vector can enter the global top-k. Equal FP32 distances select the lowest global IDs deterministically. Block tails carry sentinels, and the worker aborts on nonfinite distances.

Distances use direct FP32 subtraction followed by a round-to-nearest FP32 fused multiply-add per coordinate, in coordinate order. This avoids cancellation from norm and dot-product expansion. The existing CPU reference uses FP64 coordinate differences and summation before rounding selected distances to FP32. FP32 rounding can affect the relative order of close distances. `cuda-check` runs the tiny prefix oracle and a 96-dimensional top-100 fixture with 3,572 base rows and 13 queries, split into tiles of 1,153 and 5. Seeded FP32 random vectors include duplicates, exact ties at the cutoff and nearby distances. The check reports mean and worst absolute distance error, worst relative error, strict order agreement and accepted near-cutoff substitutions. It rejects IDs with errors outside the `8e-6` relative FP32 envelope and checks the lowest IDs at a known exact tie. Configure production with `--query-tile`, `--base-tile`, `--gpu-budget` (bytes), `--k` and `--interval` (database rows). Official truth retains its published top-100 even when the intermediate k changes.

`cuda-benchmark` needs only the standalone worker and generated vectors. It acquires the shared lock and uses bounded tiles, with at most one billion evaluated pairs across repeats. Its elapsed interval includes fixture generation, worker pipe traffic, transfer, search and host top-k merge. It excludes process startup and production fbin reads, checksums and durable checkpoints. The estimate divides the production total of 500 billion pairs by measured end-to-end fixture throughput. Treat it as a throughput extrapolation for the selected tiles and k. For an instrumented pass, `--cuda-profile` adds CUDA event timings for uploads, database transpose, rank, reductions and result transfer. The events add synchronization, so use the plain run for the runtime estimate.

## Shared IVF-PQ model

Train once using residual L2 IVF-PQ with 96 dimensions, 65,536 lists, 32 subquantizers and eight-bit codes. The default uniform sample draws 2,560,000 distinct IDs from all 100M rows without replacement using seed 12345. It occupies 983,040,000 bytes as FP32. This gives about 39 samples per coarse centroid. Keep the chosen `--train-size` and `--train-seed` consistent for planning, training, indexing and export. The implementation bounds input chunks, sample size and CPU threads. Serialized preparation indexes omit the runtime precomputed table. Validation reopens snapshots as CPU indexes and checks every ID and the actual coarse/PQ codebooks against the saved model.

This workflow uses CPU FAISS with a flat coarse quantizer. One full coarse assignment pass on the training sample compares about 168 billion sample/centroid pairs. The stage reports sample preparation, FAISS training and model serialization time. `train --train-verbose` enables iteration progress through the installed FAISS clustering bindings. If training is interrupted before the trained model is published, it restarts the sample and training from scratch. A compatible published model is reusable. Build the 10M checkpoint first with `indexes --through 10` to measure encoding throughput before committing to the 100M run. The stage reports total rows, rows per second during FAISS encoding, and each checkpoint's serialization time. Control logging granularity with `--index-progress-rows`. CPU FAISS build, BLAS, thread count and sample configuration can affect results.

C++ GPU FAISS could accelerate the coarse assignment with a batched `GpuIndexFlatL2` inside `faiss::Clustering`, retain the coarse centers in a CPU `IndexFlatL2` and train residual PQ for CPU serialization. A bounded implementation would cap queries per batch and check GPU scratch allocations and cross-version decoding on the target. Cloning the full growing IVF-PQ index to the GPU would add GPU memory and checkpoint conversion dependencies. The current workflow uses only CPU FAISS for training and indexing. GPU-assisted IVF-PQ timing, compatibility and memory usage remain unmeasured. [FAISS clustering and IVF-PQ implementation notes](https://github.com/facebookresearch/faiss/wiki/Implementation-notes)

## Checkpointing and recovery

- **Download.** `base.part` is incomplete until the final hard link publishes `base.fbin`. The JSON journal stores the requested and effective URL, original shape, chosen validator, expected length, committed bytes and streaming SHA-256. Strong ETag is preferred. Last-Modified is accepted at publisher timestamp granularity. Each 64 MiB range is flushed before its progress is committed. Resume rehashes committed data, verifies current source identity, then discards any bytes past the last committed boundary. If the validator changes or is unavailable, resume stops with the partial intact. The completed fbin SHA-256 verifies the local copy against its journal.
- **Pack and official import.** Each published directory contains `data` and `receipt.json`. Once verified, publication is atomic and refuses an existing destination. Completed stages check their receipts and can be rerun. Incomplete packing restarts from the fbin. If the second official import fails, the first remains reusable.
- **Exact truth.** `exact.npz` is atomically replaced after each interval and each requested prefix. It contains the database cursor and every query's retained keys. The signature binds it to the downloaded base, verified queries, k, algorithm and CUDA worker binary. A failure between the prefix checkpoint and truth publication is recovered by publishing the snapshot from that checkpoint. Earlier prefix snapshots must still exist. An interruption can discard up to one checkpoint interval of compute.
- **Indexes.** The trained model is itself a checkpoint. All six official prefixes are independently readable. A restart verifies available checkpoints, opens the latest populated index in writable memory and seeks directly to the next base row. The default 50M-to-100M gap can require repeating 50M encodes after an interruption. `--index-checkpoint-millions 10` keeps one rolling checkpoint past 50M, publishing each successor before retiring the previous checkpoint. This bounds the last gap's rework to 10M rows. Final publication retires the latest rolling checkpoint. Rolling files are excluded from export. `--through` releases the machine after a selected official prefix.
- **Early download interruption.** An initial journal records the staged empty file's device and inode before that file is published as `base.part`. If only the journal exists and it records zero committed bytes, reissuing `download` verifies the remote identity and reserves a new empty file. If the empty partial exists and its recorded identity matches, resume writes the fbin header and commits the first checkpoint. A legacy or unrelated `base.part` with no recorded ownership is retained and blocks resume. Inspect it with the machine owner before moving it aside, or use a new `--name deep-...` workspace. A partial with committed data requires its matching journal and identity. Keep preserved data separate from the new workspace when investigating a mismatch.
- **Ownership.** A Linux supervisor holds `/tmp/sky-box-lock` for each real stage, including both CUDA fixture commands. INT, TERM and HUP request cleanup of the owned process group. The supervisor keeps the session leader unreaped while terminating and waiting for live group members. It removes its staging directory and releases the lock after cleanup. A process stuck in uninterruptible kernel I/O can delay lock release. An uncatchable supervisor kill or host failure can leave the lock or staging directory. Coordinate with the owner to confirm that the group has exited before handling leftovers. Preserve the fbin journal, exact state and finished bundles. Artifact mismatches stop the stage.

## Manual Linux deployment

Make the `baseline` source available in a user-controlled location, for example `$HOME/vsearch-baseline/datasets/deep-prep-tools`. This guide assumes a prebuilt conventional vsearch executable from the existing deployment and the existing Python virtual environment, CUDA toolkit, and a regular filesystem with direct I/O support. Keep all the commands in the activated virtual environment. They use Python 3.11+, NumPy and CPU FAISS with index I/O flags and a serialization format compatible with the vsearch GPU FAISS build. The CUDA worker links the CUDA runtime and uses toolkit CUB headers.

```bash
src="$HOME/vsearch-baseline/datasets/deep-prep-tools"
prep="$src/apps/vsearch/prepare_deep.py"
out="$HOME/vsearch-baseline/datasets/deep-scalability-v1"
worker="$src/deep_exact"
queries="$(realpath "$HOME/deps/data/query.public.10K.fbin")"
python -c 'import numpy, faiss; print(numpy.__version__, faiss.__version__); print(faiss.IO_FLAG_SKIP_PRECOMPUTE_TABLE)'
python "$prep" plan
python "$prep" preflight

# CUDA compile and fixture gate. Keep the worker binary for exact-search resume.
mkdir -p "$src/build-tmp"
TMPDIR="$src/build-tmp" nvcc -O3 -std=c++17 -arch=native --ftz=false \
  "$src/apps/vsearch/deep_exact.cu" -o "$worker"
python "$prep" cuda-check --cuda-worker "$worker"
python "$prep" cuda-benchmark --cuda-worker "$worker" \
  --base-tile 65536 --query-tile 128 --k 100 --bench-rows 262177 --bench-queries 512 --bench-repeats 2
python "$prep" cuda-benchmark --cuda-worker "$worker" --cuda-profile \
  --base-tile 65536 --query-tile 128 --k 100 --bench-rows 262177 --bench-queries 512 --bench-repeats 2

python "$prep" download
python "$prep" pack
python "$prep" official --existing-queries "$queries"
python "$prep" exact --cuda-worker "$worker" --existing-queries "$queries"
python "$prep" train --train-verbose
python "$prep" indexes --through 10
python "$prep" indexes
python "$prep" validate
python "$prep" export
```

The existing query symlink under `$HOME/deps/data` resolves to the shared file under `$HOME/sky/s109/data`. `realpath` passes its regular-file target for read-only identity validation. If the existing query file is unavailable, omit `--existing-queries` to use the canonical public download. Reissue the same stage command to resume. Review the CUDA check, throughput report and 10M encoding logs before scheduling the longer runs.

To opt into rolling index checkpoints, use these commands for the final index build.

```bash
python "$prep" preflight --index-checkpoint-millions 10
python "$prep" indexes --index-checkpoint-millions 10
```

The Linux supervisor tests use the standard library, temporary locks and small generated fixtures. The dataset regression suite also uses NumPy and exercises FAISS when its CPU bindings are available.

```bash
python -B -m unittest discover -s "$src/apps/vsearch" -p test_prepare_deep.py -v
python -B -m unittest discover -s "$src/apps/vsearch/experiments" -p test_experiments.py -v
```

Set `app` to the existing executable and use the export with the scalability group. Start with a dry-run and confirm the input paths, then run the quick profile to validate target loading and observed capacity before the formal profile.

```bash
app=/absolute/path/to/the/verified/vsearch
suite="$src/apps/vsearch/experiments/run_all.sh"
bash "$suite" scalability --dry-run --profile full --app "$app" --scale-datasets "$out/scalability.json"
bash "$suite" scalability --profile quick --app "$app" --scale-datasets "$out/scalability.json"
bash "$suite" scalability --profile full --app "$app" --scale-datasets "$out/scalability.json"
```

The [example JSON](../../experiments/deep_scalability.example.json) uses paths relative to its own location, like the export. For an offline suite dry-run with the example, missing files are expected and the declared ranges drive planning. The validated export lives next to the actual artifact directories.
