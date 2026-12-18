# Manual Linux deployment and validation

Run these gates manually on the target machine when it is available. Use regular files for all search inputs. The examples assume the audited source and final source are already available as separate local trees on that machine, along with the installed CUDA toolkit, GPU FAISS, liburing and an existing CCCL tree. Stop at the first failed gate and retain the logs.

## 1. Build and test the audited baseline

```bash
set -euo pipefail
AUDITED_SRC=/path/to/audited/xmem
FINAL_SRC=/path/to/final/xmem
CCCL_DIR=/path/to/existing/cccl
FAISS_PREFIX=/path/to/installed/gpu-faiss
URING_PREFIX=/path/to/installed/liburing
out=$(mktemp -d)
test "$(git -C "$AUDITED_SRC" rev-parse HEAD)" = bb1880141775e4cce390abf9bc87fed4471a0cde

make -C "$AUDITED_SRC" CCCL="$CCCL_DIR" FAISS_DIR="$FAISS_PREFIX" URING_DIR="$URING_PREFIX" \
  vsearch build/apps/vsearch/test_scatter
ldd "$AUDITED_SRC/build/apps/vsearch/vsearch" | tee "$out/audited.ldd"
if grep -F 'not found' "$out/audited.ldd"; then exit 1; fi
"$AUDITED_SRC/build/apps/vsearch/vsearch_host" --selftest
"$AUDITED_SRC/build/apps/vsearch/test_scatter"
```

Confirm the expected CUDA, GPU FAISS and io_uring build dependencies and run-time driver/device availability.

## 2. Build and test the modified application

```bash
cd "$FINAL_SRC"
make CCCL="$CCCL_DIR" FAISS_DIR="$FAISS_PREFIX" URING_DIR="$URING_PREFIX" \
  vsearch build/apps/vsearch/test_scatter build/apps/vsearch/test_pipeline build/apps/vsearch/test_formats
app="$FINAL_SRC/build/apps/vsearch/vsearch"
ldd "$app" | tee "$out/final.ldd"
if grep -F 'not found' "$out/final.ldd"; then exit 1; fi
build/apps/vsearch/vsearch_host --selftest
build/apps/vsearch/test_scatter
build/apps/vsearch/test_pipeline
build/apps/vsearch/test_formats "$out/formats"
python3 -B -m unittest discover -s apps/vsearch -p 'test_*.py' -v
```

Investigate any unexpected FAISS skip. Run the Python test with installed NumPy and CPU-capable FAISS bindings to validate training, serialization and trained-model reuse. The C++ GPU FAISS build and Python FAISS bindings can be distinct installations. Gate 3 verifies compatibility of their serialized indexes.

## 3. Generate and compare the small scored fixture on V0

```bash
python3 apps/vsearch/prepare_dataset.py fixture "$out/fixture"
python3 apps/vsearch/prepare_dataset.py validate "$out/fixture" --require-index
export VSEARCH_FILE="$out/fixture/packed-256.bin"
export VSEARCH_INDEX="$out/fixture/index-256.faiss"
export VSEARCH_QUERIES="$out/fixture/queries.fbin"
export VSEARCH_GT="$out/fixture/truth-256.bin"
len=$(stat -c %s -- "$VSEARCH_FILE")
test "$len" -eq 16384
export VSEARCH_BATCH=1 VSEARCH_NPROBE=1 VSEARCH_R=60 VSEARCH_WARM=1 VSEARCH_BATCHES=5
export VSEARCH_SYNTH=0 VSEARCH_QPS=0 VSEARCH_FIXED=1 VSEARCH_RINGS=1
export VSEARCH_IOPOLL=0 VSEARCH_SQPOLL=0 VSEARCH_VERIFY=exhaustive

run_scored() {
  local depth=$1 arm=$2 copy=$3 tag=$4
  VSEARCH_PIPELINE="$depth" VSEARCH_COPY="$copy" VSEARCH_RESULT_DUMP="$out/$tag.tsv" \
    "$app" "$arm" 0 "$len" >"$out/$tag.stdout" 2>"$out/$tag.stderr"
  grep -E 'verify mode=.* status=pass ' "$out/$tag.stderr"
}

run_scored 1 vram pages v0-vram
run_scored 1 uring pages v0-pages
run_scored 1 uring records v0-records
python3 apps/vsearch/compare_results.py "$out/v0-vram.tsv" "$out/v0-pages.tsv"
python3 apps/vsearch/compare_results.py "$out/v0-vram.tsv" "$out/v0-records.tsv"
```

These runs exercise repeated query blocks and final placement-specific byte verification. Keep the exact comparator as the first check. Investigate FAISS tie ordering or nondeterminism if two runs disagree.

## 4. Exercise V1 and compare exact dumps

```bash
run_scored 2 uring pages v1-pages
run_scored 2 uring records v1-records
for copy in pages records; do
  python3 apps/vsearch/compare_results.py "$out/v0-$copy.tsv" "$out/v1-$copy.tsv"
  python3 apps/vsearch/compare_results.py "$out/v0-vram.tsv" "$out/v1-$copy.tsv"
done

for spec in '0 1 0 1' '0 2 0 1' '0 3 40 1' '2 7 1000 2' '3 8 0 2'; do
  read -r VSEARCH_WARM VSEARCH_BATCHES VSEARCH_QPS VSEARCH_RINGS <<< "$spec"
  export VSEARCH_WARM VSEARCH_BATCHES VSEARCH_QPS VSEARCH_RINGS
  key="warm$VSEARCH_WARM-batches$VSEARCH_BATCHES-qps$VSEARCH_QPS-rings$VSEARCH_RINGS"
  for copy in pages records; do
    run_scored 1 uring "$copy" "v0-$copy-$key"
    run_scored 2 uring "$copy" "v1-$copy-$key"
    python3 apps/vsearch/compare_results.py "$out/v0-$copy-$key.tsv" "$out/v1-$copy-$key.tsv"
  done
done

export VSEARCH_VERIFY=sampled VSEARCH_FIXED=0 VSEARCH_RINGS=1 VSEARCH_CHUNK=1
run_scored 2 uring pages v1-sampled-pages
run_scored 2 uring records v1-sampled-records
```

Check batch counts and records in the normal benchmark TSV, intended arrival ordering, and measured window boundaries. Repeat with unset `VSEARCH_PIPELINE` and with value `1` to check default compatibility. Confirm that unsupported depths, V1 synthetic mode and a V1 non-uring arm exit nonzero. Check file-based short-read and failure cleanup on a disposable fixture, including multiple rings, fixed registration fallback where available and pipeline drain. For fault injection, use a dedicated copy and controlled test conditions so no shared dataset is modified.

## 5. Prepare and validate 10M and 40M prefixes

Obtain the original dataset, queries, training configurations and intended IVF-PQ settings from the owners. Validate any supplied artifacts against their provenance and logical byte ranges. If using newly prepared workloads, use explicit production settings and label generated data separately. See the commands for 1M, 10M and 40M and the optional prefixes. [Dataset preparation](DATASET_PREPARATION.md)

```bash
DATASET_DIR=/path/to/prepared-dataset-prefixes
python3 apps/vsearch/prepare_dataset.py validate "$DATASET_DIR" --require-index
python3 - "$DATASET_DIR" <<'PY'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
m = json.loads((p / "manifest.json").read_text())
for e in m["experiments"]:
    print(e["rows"], e["first"], e["length"], e["packed"], e["index"], m["queries"], e["truth"])
PY
```

Use the exact index and truth for each prefix. Use a query count divisible by the scored batch size and truth top-k of at least ten. Choose a regular-file filesystem that supports the existing direct I/O path.

## 6. Validate fitting and non-fitting full-vector allocations

Set the helper below with entries read from the manifest. Select the fitting and larger ranges based on the target's available memory after allowing for FAISS and the other run-time allocations. A particular vector count does not imply OOM on every GPU.

```bash
select_workload() {
  local root=$1 packed=$2 index=$3 queries=$4 truth=$5
  export VSEARCH_FILE="$root/$packed" VSEARCH_INDEX="$root/$index"
  export VSEARCH_QUERIES="$root/$queries" VSEARCH_GT="$root/$truth"
  first=$6
  len=$7
}
unset VSEARCH_RESULT_DUMP
export VSEARCH_VERIFY=sampled VSEARCH_FIXED=1 VSEARCH_RINGS=1 VSEARCH_CHUNK=1024
export VSEARCH_QPS=0
# Set BATCH, R, NPROBE, WARM and BATCHES to the same valid values for all capacity runs.
export VSEARCH_BATCH="$BATCH" VSEARCH_R="$R" VSEARCH_NPROBE="$NPROBE"
export VSEARCH_WARM="$WARM" VSEARCH_BATCHES="$BATCHES"

select_workload "$FITTING_ROOT" "$FITTING_PACKED" "$FITTING_INDEX" "$FITTING_QUERIES" \
  "$FITTING_GT" "$FITTING_FIRST" "$FITTING_LEN"
VSEARCH_PIPELINE=1 VSEARCH_COPY=pages "$app" vram "$first" "$len" \
  >"$out/fitting-vram.stdout" 2>"$out/fitting-vram.stderr"

select_workload "$LARGE_ROOT" "$LARGE_PACKED" "$LARGE_INDEX" "$LARGE_QUERIES" \
  "$LARGE_GT" "$LARGE_FIRST" "$LARGE_LEN"
if VSEARCH_PIPELINE=1 VSEARCH_COPY=pages "$app" vram "$first" "$len" \
  >"$out/large-vram.stdout" 2>"$out/large-vram.stderr"; then
  echo "Full-vector allocation fit. Choose a larger verified range for this gate." >&2
  exit 1
fi
grep -iE 'vram_reader::all_ full-vector database allocation.*(out of memory|cudaErrorMemoryAllocation)' \
  "$out/large-vram.stderr"

for depth in 1 2; do
  for copy in pages records; do
    VSEARCH_PIPELINE="$depth" VSEARCH_COPY="$copy" "$app" uring "$first" "$len" \
      >"$out/large-$depth-$copy.stdout" 2>"$out/large-$depth-$copy.stderr"
    grep -E 'verify mode=sampled status=pass ' "$out/large-$depth-$copy.stderr"
  done
done
```

A failed command by itself does not establish a capacity limit. Confirm that the full-vector allocation failure line contains the CUDA OOM and that the identical larger prefix runs through both staging modes.

## 7. Performance comparison

```bash
unset VSEARCH_RESULT_DUMP VSEARCH_VERIFY
# Use the same workload, arrival mode, placement, warm-up, batching, nprobe and reader knobs.
for depth in 1 2; do
  VSEARCH_PIPELINE="$depth" VSEARCH_COPY=pages XMEM_LAT_DUMP="$out/perf-$depth.lat" \
    "$app" uring "$first" "$len" >"$out/perf-$depth.stdout" 2>"$out/perf-$depth.stderr"
done
```

Compare measured query counts, QPS, latency percentiles, page and byte counters and recall. Repeat for records placement with distinct output names. Coordinate repetitions and control cache, storage and competing workload conditions with the profiling teammate. Confirm physical overlap only from real measurements.

## Profiling interface and decisions

The TSV benchmark continues to number measured batches from zero. The P0 dump uses zero-based logical batch IDs spanning warm-up and measurement. Absolute query rows are obtained from logical batch modulo the number of query blocks, then the row within the block. V1 emits its depth on stderr and keeps `window_start_epoch` for alignment. `XMEM_LAT_DUMP` carries float32 microsecond samples in logical retirement order. Page, drive-byte and host-byte counts use the existing reader definitions. [Pipeline timing definitions](PIPELINE.md)

Relevant source locations are `run_measurements` in `vsearch.cu`, `run_pipeline_phase` in `pipeline_schedule.h`, `cuda_pipeline` in `pipeline_cuda.cuh`, and `uring_reader::read_into` in `read_uring.h`. Agree on treatment of the FAISS barrier, host observation delay, overlapped stage durations, the measurement marker, and whether a future version should attach a phase-aware batch identifier to external traces. Use explicit diagnostics only for correctness runs.
