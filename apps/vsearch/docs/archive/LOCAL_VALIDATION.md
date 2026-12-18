# Local validation

Windows local tests used Python 3.13 with NumPy, MinGW GCC 6.3 and the installed Visual Studio 18 x64 compiler. Temporary smoke-test sources, binaries and fixture files were kept outside the repository.

| Command | Result |
| --- | --- |
| `python -m unittest discover -s apps/vsearch -p test_compare_results.py -v` | 11 P0 tests passed |
| `python -B -m unittest discover -s apps/vsearch -p test_prepare_dataset.py -v` | 10 P1 tests passed |
| `python -B -m unittest discover -s apps/vsearch -p 'test_*.py' -v` | 21 tests passed |
| `g++ -std=c++14 -I apps/vsearch "$testDir/serialize.cpp" -o "$testDir/serialize.exe"` and `& "$testDir/serialize.exe" "$testDir/dump.tsv"` | C++ serialization smoke passed twice. The four FP32 words were negative zero, negative infinity, positive infinity and NaN payload 0x69 |
| `python -B apps/vsearch/compare_results.py "$testDir/dump.tsv" "$testDir/dump.tsv"` | Exact comparison passed |
| `g++ -std=c++14 -I apps/vsearch "$testDir/repack.cpp" -o "$testDir/repack.exe"` and `& "$testDir/repack.exe" "$testDir/base.raw" "$testDir/cpp.bin"` | Packed 25 vectors of dimension 96 using the actual C++ repack function. Python compared every byte against its own packer, including the partial final page |
| `g++ -std=c++14 -Wall -Wextra -pedantic -I apps/vsearch "$testDir/pipeline-smoke.cpp" -o "$testDir/pipeline-smoke.exe"` and `& "$testDir/pipeline-smoke.exe"` | Three-batch scheduler smoke passed |
| `cl /nologo /std:c++17 /EHsc /W4 /Fo"$testDir/test_pipeline.obj" /Fe"$testDir/test_pipeline.exe" apps/vsearch/test_pipeline.cpp` and `& "$testDir/test_pipeline.exe"` | 108 scheduler matrix cases, both overlap opportunities, backpressure, ordered retirement, stale completions, 42 injected failures plus a warm-up boundary fault, and real worker thread publication and shutdown passed |
| `python -B apps/vsearch/prepare_dataset.py fixture "$testDir/fixture-data-only" --without-index` and `python -B apps/vsearch/prepare_dataset.py validate "$testDir/fixture-data-only"` | CLI fixture and validation passed. No FAISS index was requested |
| `python -B apps/vsearch/prepare_dataset.py fixture "$testDir/fixture-needs-faiss"` | Expected failure because FAISS Python was absent. No output directory was created |
| `cl /nologo /std:c++17 /EHsc /Iinclude /Fo"$testDir/vsearch_host.obj" /Fe"$testDir/vsearch_host.exe" apps/vsearch/vsearch_host.cpp` | Build blocked by Linux dependency `dirent.h`. Host Self-test executable did not run |
| `git diff --check` | Passed |

The initial PowerShell invocations of the MSVC environment batch failed because of command quoting. The compiler commands above ran successfully through temporary command files, with the stated Host Self-test compilation blocker.

The scheduler suite uses the production scheduler and worker. Its mock advances virtual time through distinct search, candidate transfer, plan, metadata, SSD read, H2D, rerank and result transfer dependencies. It checks per-slot result association, generation changes and final verification ownership. A separate test runs actual host worker threads with deterministic release and checks busy requests, publication, failure propagation and join. Virtual time has no performance interpretation.

CUDA and Scatter Test compilation, GPU FAISS search, real reader and ring worker behavior, device event ordering, real OOM attribution, and end-to-end V0/V1 comparisons remain pending. Real FAISS Python training and serialization are also pending. The mock FAISS test exercises configuration validation, incremental sequential adds, chunk splitting at checkpoints and unexpected `ntotal`. The full Host Self-test also needs Linux file descriptor semantics.

## Final integration-review regression run

| Command | Result |
| --- | --- |
| `python -B -m unittest discover -s apps/vsearch -p 'test_*.py' -v` | 23 cases, 22 passed and one skipped for missing FAISS |
| `cl /nologo /std:c++17 /EHsc /W4 /utf-8 /Fo"$testDir/test_formats.obj" /Fe"$testDir/test_formats.exe" apps/vsearch/test_formats.cpp` and `& "$testDir/test_formats.exe" "$testDir/formats"` | Passed binary reader bounds, FP32 serialization and atomic dump publication. MSVC warned about the existing portable C I/O and character-fill code |
| `python -B apps/vsearch/compare_results.py "$testDir/formats/complete.tsv" "$testDir/formats/complete.tsv"` | Exact comparator passed on the finalized dump |
| `g++ -std=c++14 -Wall -Wextra -I apps/vsearch "$testDir/repack.cpp" -o "$testDir/repack.exe"` and `& "$testDir/repack.exe" "$testDir/base.raw" "$testDir/cpp.bin"` | Repack smoke passed again. Python confirmed all output bytes matched |
| `cl /nologo /std:c++17 /EHsc /W4 /Fo"$testDir/test_pipeline.obj" /Fe"$testDir/test_pipeline.exe" apps/vsearch/test_pipeline.cpp` and `& "$testDir/test_pipeline.exe"` | Pipeline matrix, ownership and real worker tests passed after the final worker changes |
| `bash -n "$testDir/deployment-gates.bash"` | Syntax check passed on the seven extracted manual deployment blocks |
| `g++ -std=c++14 "$testDir/worker-traits.cpp" -o "$testDir/worker-traits.exe"` | A focused compatibility probe reproduced an enclosing-class type-trait compilation failure in MinGW. The probe compiled and ran after the nested worker result was made a plain aggregate |
| `git diff --check bb1880141775e4cce390abf9bc87fed4471a0cde` | Aggregate check passed |

The C++ publication regression used NTFS hard links. GPU FAISS, CUDA and io_uring remain uncompiled and untested in this Windows environment.

## DEEP scalability preparation

Windows validation on 2026-12-14 used Python 3.13.2, NumPy 2.1.3 and CPU FAISS 1.16.1 installed in a temporary workspace directory. The HTTP tests served deterministic tiny fbin fixtures over loopback. The user-deployed Linux machine and the large production data were outside this validation.

| Command or check | Result |
| --- | --- |
| `python -B -m unittest discover -s apps/vsearch -p 'test_*.py' -v` | 38 passed, including 15 DEEP tests and both real CPU FAISS fixtures |
| `python -B -m unittest discover -s apps/vsearch/experiments -p 'test_*.py' -v` | 9 passed. The Linux process-group timeout and cleanup test was skipped on Windows |
| `python -B apps/vsearch/prepare_deep.py exact --dry-run` | Reported the 89,796,955,216-byte default peak disk estimate and 63,488,004-byte CUDA allocation estimate without acquiring the lock or starting a worker. The sandbox withheld filesystem capacity for the production path |
| MSVC 18 Community developer environment, `cl /std:c++17 /EHsc /W4 /utf-8` for `test_formats.cpp` | Binary reader bounds, dump encoding and atomic publication passed. Existing C library and conversion warnings appeared |
| MSVC `cl /std:c++17 /EHsc /W4` for `test_pipeline.cpp` | 108 scheduling cases, overlap and backpressure, ownership, 42 injected failures and worker lifecycle checks passed |

The DEEP tests exercised exact HTTP ranges, rejection of HTTP 200 and inconsistent range or length headers, invalid fbin headers, interrupted-range resume, Last-Modified, validator changes, partial corruption, existing destinations, symlinks, atomic publication and disk refusal. They also checked shared packed pages, official-format truth distance conversion and identity checks, saved exact-prefix state and top-k ties against the scalar FP64 oracle, CPU IVF-PQ resume with exact codebook and ID checks, the real experiment entry point in dry-run mode, and lock exclusion and staging cleanup with local fixtures.

Linux remains responsible for the process-group supervisor, directory publication and Linux FAISS mmap path at production scale. The CUDA worker has source and a target-side oracle check. Its compilation, GPU correctness, resource use and production runtime remain unverified here. The published dataset and ground-truth formats were checked against provider documentation and benchmark source. The live server responses and retrieved truth distances will be checked on the Linux host. Available storage and RAM, CPU FAISS throughput, GPU FAISS cloning, direct I/O and actual VRAM fit or OOM also require the target run. Follow the [manual deployment and execution guide](DEEP_SCALABILITY.md).

### DEEP final review follow-up

The final review reused Windows Python 3.13.2, NumPy 2.1.3 and a temporary workspace installation of CPU FAISS 1.16.1.

| Local check | Result |
| --- | --- |
| Windows `python -B -m unittest discover -s apps/vsearch -p 'test_*.py' -q` | 43 passed, including real FAISS serialization and rolling recovery |
| Windows `python -B -m unittest discover -s apps/vsearch/experiments -p 'test_*.py' -q` | Nine passed and three Linux-only tests skipped |
| Local Ubuntu WSL Python 3.14.4 with `python3 -B -m unittest discover -s apps/vsearch/experiments -p test_experiments.py -v` | All 12 passed, including all three tests skipped on Windows |
| Local Ubuntu WSL no-replace publication smoke check | An existing file survived the attempted rename, and atomic bundle publication and checksum verification passed |
| MSVC `test_formats.cpp` and `test_pipeline.cpp` | Both suites passed. The format build reported the existing portable C I/O and narrowing warnings |
| `python -B apps/vsearch/prepare_deep.py cuda-benchmark --dry-run` | Reported 63,488,004 explicit GPU allocation bytes and 256 MiB post-context headroom. The dry-run used no CUDA worker |
| `python -B apps/vsearch/prepare_deep.py plan --index-checkpoint-millions 10` | Reported 3,633,554,432 extra rolling-index bytes and a peak of 93,430,509,648 bytes |

The tests checked canonical read-only query paths and strict writable symlink rejection, download recovery around initial journal and partial publication, and the 96-dimensional fixture's FP64 comparison using CPU-generated scores. Benchmark accounting and timing fields were exercised with a mock worker. Real FAISS printed coarse and PQ iteration progress. A real small IVF-PQ index resumed after two overlapping rolling checkpoints, validated its IDs and retired the temporary bundles. The experiment dry-run accepted the same scalability configuration and produced E11–E13 commands.

The Linux-only tests covered INT, TERM and HUP through the preparation supervisor, a TERM-resistant descendant, lock retention while the group exits, an unrelated process and cleanup after a normal leader exit. The tests used private temporary locks in local WSL. The target's shared-lock integration and production runs remain unverified. No local CUDA toolkit was available, so CUDA compilation, the device-oracle check, CUDA event timings, GPU throughput and actual resource peaks still require target-side validation. The [deployment guide](DEEP_SCALABILITY.md) includes the exact fixture commands and Linux test procedure.
