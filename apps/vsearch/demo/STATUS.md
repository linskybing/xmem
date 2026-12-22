# Implementation status

Audit base `xmem-opt` / `0792c54a2d5614a6c184b44448d2da8780964b79`. Local Windows validation only.

| Task | Status | Result / evidence |
|---|---|---|
| M01 | IMPLEMENTED | IMPLEMENTATION_PLAN.md includes source, document and remote verification findings; handoff cross-checked against v21/v22 |
| M02 | IMPLEMENTED / PENDING REMOTE VALIDATION | Hardware procfs and NVML collector; delta/reset tests passed. Actual readings, GPU permissions and sampling overhead pending |
| M03 | LOCAL TEST PASSED | Incremental batch/summary parser, partial lines, missing metrics, failures |
| M04 | IMPLEMENTED / PENDING REMOTE VALIDATION | Logical SSD/staging/H2D/direct payload, xcache final counters; real log validation pending |
| M05 | LOCAL TEST PASSED / PENDING REMOTE VALIDATION | Mock HTTP/API and stop command passed; JS render and mode selection with DOM stub passed. Edge and Chrome headless failed to start GPU process in local environment; actual browser visual verification pending |
| M06 | IMPLEMENTED / PENDING REMOTE VALIDATION | Config validation, query prefix support, dry run and common supervisor integration; Linux workload pending |
| M07 | IMPLEMENTED / PENDING REMOTE VALIDATION | Session-scoped comparison, final JSON, batch CSV and comparison CSV; actual matched results pending |
| M08 | LOCAL TEST PASSED / PENDING REMOTE VALIDATION | Lock exclusion/cleanup tested on Windows. Raw identity, root-disk/mount/health checks, Ctrl+C, timeout and child group drain require Linux |
| M09 | LOCAL TEST PASSED | New demo 8 tests passed; existing regression 55 total, 49 passed and 6 skipped (FAISS or Linux-specific) |
| M10 | IMPLEMENTED / PENDING REMOTE VALIDATION | REMOTE_USAGE.md, editable DEEP30M JSON |
| M11 | IMPLEMENTED | DEMO_SCRIPT.md timeline, command examples and claim/evidence matrix |
| M12 | LOCAL TEST PASSED / PENDING REMOTE VALIDATION | Continuous idle hardware collection, running sampler reuse, same-boot monotonic counter handoff, independent completed live timeline, exact device selection, fallback and cleanup |
| M13 | LOCAL TEST PASSED / PENDING REMOTE VALIDATION | Strict default GPU compute check, opt-in verified browser C+G subprocess handling, per-PID audit including refusals, per-arm metadata and preserved lock/capacity/raw checks |
| M14 | LOCAL TEST PASSED / PENDING REMOTE VALIDATION | xcache L2 (VSEARCH_L2_PAGES) option, final L2 counters, old-binary and pinned-memory checks, dashboard L1/L2 panels; see M14_L2_CACHE.md |

## M14 validation

Audit base `xmem-opt` / `1ef478d17cea76b69cb4a9619bf32cb65ddd18af`. Changed: `metrics.py`, `runner.py`, `monitor.py` (mock only), `index.html`, `test_demo.py` and the documents. Defaults (4 GiB L1, no L2) are unchanged; `config.json` has a new `l2_pages` field, so a session started before M14 cannot be continued by the new runner.

- `test_demo.py`: 31 passed (24 existing + 7 M14). apps/vsearch: 43 (40 passed, 3 FAISS skips). experiments: 12 (9 passed, 3 Linux-only skips).
- On Windows, two API tests fail when `%TEMP%\vsearch-demo-<user>` cannot be written (its ACL refused access on this machine). They pass with TEMP set to another directory.

## M13 change list and validation

Four modified files for an SCP-only update from M12: `runner.py`, `test_demo.py`, `REMOTE_USAGE.md`, and `STATUS.md`.

- Strict default and `--allow-desktop-gpu` verified using NVIDIA CSV/XML and procfs fixtures. Chrome C+G (144 MiB) is allowed with the flag, while unknown executables, spoofed/conflicting process arguments, pure CUDA contexts, VSearch, mixed processes and inspection failures are refused. Mixed outcomes retain every PID's decision. Query failure, missing type, newly appearing compute context, process identity replacement, and no-process cases were tested.
- Each GPU process check writes a unique `<output>/.preflight/gpu-*.json`, including rejected checks. Each launched arm retains `gpu_preflight.json` and its state.json config metadata. Tests verified compare's per-arm metadata and continued session compatibility.
- Mocked full preflight with the opt-in confirmed that the shared lock is held when querying GPU, a low available VRAM value still rejects, the raw safety check still executes, and preflight launches no workload.
- `python -B apps/vsearch/demo/test_demo.py -v`: 24 passed (15 existing + 9 M13 tests).
- Existing regressions: 43 tests under apps/vsearch (40 passed, 3 FAISS skips), 12 under experiments (9 passed, 3 Linux-only skips).
- Pending remote: rerun strict and opt-in preflight with the actual NVIDIA Chrome C+G classification and /proc/PID identity; verify the real driver's selected-GPU XML type field, check the printed report and remaining VRAM/raw checks. The previous M12 idle monitoring was verified remotely by the operator.

## M12 change list

Nine modified files in `apps/vsearch/demo/`, sufficient for an SCP-only update of the deployed suite:

| File | M12 change |
|---|---|
| hardware.py | Per-device diskstats, source-specific missing reasons, NVML fallback, raw monotonic counter baselines and resume |
| monitor.py | Continuous background thread, session-independent API and state transitions, source/timestamp metadata, shutdown |
| runner.py | Retain latest counter baseline for handoff and full JSONL; compact historical state rows keep selected-device metrics |
| index.html | Live cards, per-device charts, status and timestamps, separate recorded hardware view, idle N/A |
| test_demo.py | New M12 initialization, delta, fallback, lifecycle, real HTTP, cleanup and DOM logic tests |
| README.md | Architecture, options, metrics and state behavior |
| IMPLEMENTATION_PLAN.md | M12 plan and implementation rationale |
| STATUS.md | Current result and remaining validation |
| REMOTE_USAGE.md | SCP-only update and continuous monitor commands |

`metrics.py` was reviewed and its TSV/application accounting is reused. The shell scripts forward the new monitor arguments unchanged.

## M12 validation ledger

- `python -B apps/vsearch/demo/test_demo.py -v`: 15 passed (8 existing + 7 M12 tests). Verified fixture-based procfs deltas and same-boot resume, independent NVMe selection, reset handling, missing NVML and five-second fallback, no-session initialization, collector error recovery, thread cleanup, Ctrl+C code path using KeyboardInterrupt injection, actual local HTTP API with IDLE → RUNNING → COMPLETED transitions, retained historical state and DOM/canvas-stub rendering.
- Existing regressions: 43 tests in apps/vsearch (40 passed, 3 FAISS skips), 12 tests in experiments (9 passed, 3 Linux-only skips). All executable regressions passed.
- All three existing shell entry points passed Git Bash syntax checks. `git diff --check` and individual whitespace checks for all nine untracked M12 files passed.
- Local real HTTP monitor was started with no result directory and verified to publish successive hardware sample timestamps without creating an experiment. Linux-specific readings and the actual GPU/SSD driver are not validated by this Windows test.
- Actual browser visual verification was previously completed on the remote deployment by the operator. M12 dashboard logic was verified locally using the embedded JavaScript and Node DOM/canvas test doubles; visual verification of the updated page on the remote machine remains pending.

### M12 pending remote validation

Confirm the normal monitor user can read Linux /proc/stat, /proc/meminfo and /proc/diskstats and access NVML or nvidia-smi; compare per-device CPU/GPU/SSD values and verify first-sample/delta handling. During a real run, verify source switches to runner, then back to monitor after completion while the live timeline advances and recorded experiment results persist. Exercise actual terminal Ctrl+C on Linux, verify sampling overhead and inspect the updated page through the already working SSH tunnel. All hardware access remains procfs/NVIDIA telemetry only.

## Validation ledger

- `python -B apps/vsearch/demo/test_demo.py -v`: 8 passed (API including owned monitor shutdown, config, deltas, parser, mock, partial lines, session/lock, mocked supervisor comparison CSV and timeout failure stopping the next arm).
- `python -B -m unittest discover -s apps/vsearch -p 'test_*.py' -v`: 43 tests, 40 passed, 3 skipped (FAISS).
- `python -B -m unittest discover -s apps/vsearch/experiments -p 'test_*.py' -v`: 12 tests, 9 passed, 3 skipped (Linux process supervision).
- Git Bash syntax checks for three shell scripts passed.
- Mock server started locally; response validated from /api/state and home page, controlled shutdown tested. Node executed actual dashboard JS with simulated final state and DOM/canvas stubs; five cards/charts, final tables, SIMULATED DATA and both mode selections checked. Headless Chromium-based browsers failed in local GPU process startup. No rendered screenshot claim.
- Git diff check passed for tracked state. New untracked files also checked individually via git diff --no-index --check.

## Remaining remote validation

Confirm actual DEEP30M manifest/index/query/truth, registered raw partition and byte content, controller state/permissions, current binary, GPU UUID and available VRAM. Execute preflight and short matched rehearsal, verify final recall and byte check, then time the fixed batch workload. Verify NVML, CPU, RAM, and SSD counters against known tools, check process sampling coverage, run an overhead A/B, inspect real UI at 1920×1080, and exercise interruption/timeout cleanup on Linux when safe. Direct DMA and DRAM bandwidth are unsupported; cache hit rate, requested logical pages, eviction, migration, and queue internals are unavailable with current VSearch output. No remote hardware numbers have been generated here.

No tracked search, kernel, driver, or benchmark source files changed. New tools only. The pre-existing untracked lch-handoff.md remains present.
