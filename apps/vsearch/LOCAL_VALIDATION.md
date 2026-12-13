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
