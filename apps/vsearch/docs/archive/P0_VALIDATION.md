# P0 baseline validation

Use existing scored fixtures with matching FAISS index, query, ground-truth, and packed-vector files. The packed file uses 4096-byte pages with whole FP32 records in ID order and padding at the end of each page, including the last page. The index IDs must address those rows. The query count must be a positive multiple of the batch size and ground truth must contain at least ten neighbors per query.

## Configuration

| Variable | Value and effect |
| --- | --- |
| `VSEARCH_RESULT_DUMP` | New path to a TSV file for a scored run. An empty or unset value disables output. Use a directory on a filesystem that supports hard links. The writer publishes the file only after successful verification and close. An interrupted run can leave a sibling directory ending in `.partial`. |
| `VSEARCH_VERIFY` | `sampled` checks up to eight positions in the final batch. `exhaustive` checks every position in every batch, including warm-up. An empty or unset value uses the original final-batch check and summary behavior. |

Treat enabled diagnostics as correctness runs. The byte verifier reads the original packed record by candidate ID using buffered `pread`, then compares it against bytes at the actual device offset sent to rerank. It checks each valid occurrence, including duplicate IDs, so an incorrect association for one occurrence can be detected. Missing candidates are attempted positions with no valid vector. Separate counters cover valid IDs, compared vectors, failed reads, short reads, byte mismatches and out-of-bounds device offsets. Skipped verification and zero comparisons both produce a nonzero exit status in explicit verification mode. Exhaustive mode is intended for small fixtures.

## Result format

`vsearch-results-v1` is ASCII TSV with LF line endings. Fields have no quoting or escaping. The first line contains the literal version followed by these six decimal integers in order.

| Position after version | Meaning |
| --- | --- |
| 1 | Number of warm-up batches |
| 2 | Number of measured batches |
| 3 | Queries per batch |
| 4 | Number of distinct query blocks in the query file |
| 5 | Candidates per query |
| 6 | Final Top-K slots per query |

Each subsequent query line has eleven fields.

| Field | Encoding |
| --- | --- |
| Logical batch ID | Zero-based decimal across warm-up and measured batches |
| Query block | Zero-based decimal, logical batch ID modulo query-block count |
| Query index | Zero-based absolute row in the input query file |
| Phase | `W` for warm-up, `M` for measured |
| Candidates | Comma-separated ordered decimal signed 64-bit IDs, including repeats and `-1` |
| Top-K | Comma-separated ordered decimal signed 64-bit IDs, including repeats and `-1` |
| Squared L2 | Comma-separated eight-digit hexadecimal IEEE-754 binary32 words in Top-K order |
| Missing candidates | Comma-separated zero-based candidate positions whose ID is `-1`, or an empty field |
| Missing results | Comma-separated zero-based Top-K positions whose ID is `-1`, or an empty field |
| ID recall | Decimal binary64 round-trip representation |
| Tie-aware recall | Decimal binary64 round-trip representation |

For example, distance words `3f800000`, `7f800000`, `ff800000` and `7fc00001` encode 1, positive infinity, negative infinity and a NaN with its payload preserved. The ID marks missing slots independently of the distance word. The last line is the literal `end`; its LF is required. A reader can derive the expected number and order of query records from the header and reject a partial run. The batch ID disambiguates repeated query blocks.

Compare two dumps with Python 3 and no additional packages.

```sh
python3 apps/vsearch/compare_results.py left.tsv right.tsv
python3 apps/vsearch/compare_results.py left.tsv right.tsv --atol 1e-6 --rtol 1e-6
```

The default compares ordered IDs and distance words exactly. Specifying either tolerance uses Python `math.isclose` on finite pairs, with the other tolerance defaulting to zero. Nonfinite pairs always require identical bits, including the infinity sign and NaN payload. Recall remains exact and aggregate recall uses measured queries only. Mismatch counts are per unequal position for ordered IDs, distances and missing masks, and per unequal query for query-level recall. A file-structure error can stop the comparison early. Successful comparisons return 0, failed comparisons return 1, and command-line usage errors return 2.

## Manual Linux build and validation

Run from the repository root on the GPU machine after it is available. Use an existing CCCL source tree and installed GPU-enabled FAISS and liburing. Supply an empty prefix if that dependency is on the compiler's default paths. Use regular packed files for these commands.

```bash
set -euo pipefail
CCCL_DIR=/path/to/existing/cccl
FAISS_PREFIX=/path/to/installed/gpu-faiss
URING_PREFIX=/path/to/installed/liburing
make CCCL="$CCCL_DIR" FAISS_DIR="$FAISS_PREFIX" URING_DIR="$URING_PREFIX" \
    vsearch build/apps/vsearch/test_scatter
build/apps/vsearch/vsearch_host --selftest
build/apps/vsearch/test_scatter

export VSEARCH_FILE=/path/to/small/packed.bin
export VSEARCH_INDEX=/path/to/small/index.faiss
export VSEARCH_QUERIES=/path/to/small/queries.fbin
export VSEARCH_GT=/path/to/small/ground-truth.bin
# Set BATCH and NPROBE to values supported by the fixture and keep them identical across all three runs.
export VSEARCH_BATCH=1 VSEARCH_NPROBE=1 VSEARCH_R=10 VSEARCH_WARM=1 VSEARCH_BATCHES=3
export VSEARCH_SYNTH=0 VSEARCH_QPS=0 VSEARCH_FIXED=1 VSEARCH_RINGS=1 VSEARCH_IOPOLL=0 VSEARCH_SQPOLL=0
export VSEARCH_VERIFY=exhaustive
small_len=$(stat -c %s -- "$VSEARCH_FILE")
out=$(mktemp -d)
app=build/apps/vsearch/vsearch

VSEARCH_RESULT_DUMP="$out/vram.tsv" "$app" vram 0 "$small_len"
VSEARCH_COPY=pages VSEARCH_RESULT_DUMP="$out/pages.tsv" "$app" uring 0 "$small_len"
VSEARCH_COPY=records VSEARCH_RESULT_DUMP="$out/records.tsv" "$app" uring 0 "$small_len"
python3 apps/vsearch/compare_results.py "$out/vram.tsv" "$out/pages.tsv"
python3 apps/vsearch/compare_results.py "$out/vram.tsv" "$out/records.tsv"
python3 apps/vsearch/compare_results.py "$out/pages.tsv" "$out/records.tsv"

# Run both arms with the same larger scored fixture. Choose batch/search settings supported by it.
unset VSEARCH_VERIFY VSEARCH_RESULT_DUMP
export VSEARCH_FILE=/path/to/large/packed.bin
export VSEARCH_INDEX=/path/to/large/index.faiss
export VSEARCH_QUERIES=/path/to/large/queries.fbin
export VSEARCH_GT=/path/to/large/ground-truth.bin
large_len=$(stat -c %s -- "$VSEARCH_FILE")
if "$app" vram 0 "$large_len" >"$out/large-vram.stdout" 2>"$out/large-vram.stderr"; then
    echo "Expected full-vector VRAM allocation to fail" >&2
    exit 1
fi
cat "$out/large-vram.stderr"
grep -F 'vram_reader::all_ full-vector database allocation' "$out/large-vram.stderr"
VSEARCH_COPY=pages "$app" uring 0 "$large_len" >"$out/large-pages.stdout" 2>"$out/large-pages.stderr"
VSEARCH_COPY=records "$app" uring 0 "$large_len" >"$out/large-records.stdout" 2>"$out/large-records.stderr"
printf 'Logs and dumps: %s\n' "$out"
```

Confirm the original CUDA error on the `vram_reader::all_` line is an out-of-memory error. The allocation request uses the index row count rounded up to packed pages. Check both larger `uring` summaries and stderr for the effective fixed-buffer fallback, if any. The large fixture must leave room for the GPU index, FAISS workspace, query and batch buffers and staged reader memory. Result ties and FAISS search nondeterminism can produce reported ordered differences even when aggregate recall agrees.

### Illustrative allocation errors

```text
vsearch: vram_reader::all_ full-vector database allocation requested_bytes=25769803776 vram_available_bytes=17179869184 vram_total_bytes=25769803776: cudaMalloc: out of memory
vsearch: FAISS GPU index cloning: <original FAISS exception>
vsearch: FAISS search (including GPU workspace): <original FAISS or CUDA exception>
vsearch: io_uring buffer registration requested_bytes=245760000 fixed_effective=off: Cannot allocate memory; using plain reads
```

GPU memory figures are queried once on failures where relevant and appear only when CUDA supplies them. FAISS's internal request size is unknown. The io_uring buffer line illustrates the existing ENOMEM fallback.

### Profiling coordination

The existing stage clocks, synchronizations and benchmark TSV retain their V0 definitions. Dump writes and exhaustive byte checks happen after the stage clocks for each batch, so diagnosis can still perturb wall time and query arrival behavior. Before future pipelining, coordinate stage-clock ownership and the interpretation of latency under overlapping work with the profiling teammate.
