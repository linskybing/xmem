# Remote Linux operation

For the L1 256 MiB / L2 4 GiB configuration in a separate checkout, follow [M14_L2_CACHE.md](M14_L2_CACHE.md).

All paths below refer to your own checkout and the documented remote environment. Confirm remote paths with the team. This workflow uses a single registered raw partition and does not prepare or write datasets, modify drivers, or load kernel modules.

## 1. Deploy and build

Transfer the new `apps/vsearch/demo/` directory from the local checkout into your own existing xmem-opt checkout at the same relative path, e.g. via SCP from Windows. Check its commit and verify the compile guard and mode support.

```bash
cd "$HOME/lch-xmem-opt"
git branch --show-current
git rev-parse HEAD
grep -c __threadfence_system include/xmem/nvme.cuh
export CUDA_HOME=/usr/local/cuda-13.4
export PATH="$CUDA_HOME/bin:$PATH"
export FAISS_DIR="$HOME/deps/faiss-1.16.1"
export URING_DIR="$HOME/deps/liburing-2.15"
export CCCL="$HOME/xmem/build/_deps/cccl-3.5.0"
export LD_LIBRARY_PATH="$FAISS_DIR/lib:$URING_DIR/lib:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=2
make -j"$(nproc)" vsearch
test -x build/apps/vsearch/vsearch
python3 -m venv "$HOME/venvs/vsearch-demo"
source "$HOME/venvs/vsearch-demo/bin/activate"
python -m pip install nvidia-ml-py
```

Use the installed CUDA/FAISS/uring/CCCL locations if different. You can also supply an existing verified xmem-opt binary such as the handoff's `$HOME/apple/xmem-opt/build/apps/vsearch/vsearch` if its version and permissions are confirmed. The older baseline binary under `$HOME/vsearch-baseline/final/build/apps/vsearch/vsearch` is documented for earlier baseline experiments. Use one verified common xmem-opt binary for the primary comparison. NVML is optional. M12 uses a low-frequency nvidia-smi fallback when NVML is unavailable, with N/A and an explanation for missing readings. Install the wheel from an existing local package cache if internet access is unavailable.

### Updating an already deployed demo to M12 with SCP

Finish any active demo run and stop its monitor before replacing the Python/HTML files. From Windows PowerShell in the local xmem repository, transfer only the nine modified files. Replace USER, HOST, and the remote directory with your existing deployment's SSH user, endpoint and checkout.

```powershell
$remote = "USER@HOST"
$remoteDemo = "/home/USER/lch-xmem-opt/apps/vsearch/demo/"
$demo = Join-Path (Get-Location) "apps/vsearch/demo"
$files = @("hardware.py", "monitor.py", "runner.py", "index.html", "test_demo.py",
           "README.md", "IMPLEMENTATION_PLAN.md", "STATUS.md", "REMOTE_USAGE.md") |
           ForEach-Object { Join-Path $demo $_ }
scp @files "${remote}:$remoteDemo"
```

Existing result directories, binaries, dataset, bundle and experiment files are preserved. The change requires no rebuild or new Git bundle. Start the updated monitor with the command in section 4. If a runner was already running with the previous Python files, wait for it to finish before starting the updated runner so its new per-device and counter-baseline fields are present.

### M13 update for an existing M12 deployment

After any active runner finishes, transfer only these four changed files from the local repository. The running M12 dashboard can stay open. Replace the remote endpoint and directory with those of your existing deployment.

```powershell
$remote = "USER@HOST"
$remoteDemo = "/home/USER/lch-xmem-opt/apps/vsearch/demo/"
$files = @("runner.py", "test_demo.py", "REMOTE_USAGE.md", "STATUS.md") |
    ForEach-Object { Join-Path "apps/vsearch/demo" $_ }
scp @files "${remote}:$remoteDemo"
```

No VSearch rebuild or new Git bundle is required.

## 2. Dataset and raw range

```bash
cd apps/vsearch/demo
export DEMO_DIR="$PWD"
export DATA="$HOME/vsearch-baseline/datasets/deep-scalability-v1"
export APP="$HOME/lch-xmem-opt/build/apps/vsearch/vsearch"
export OUT="$HOME/vsearch-demo-results"
export PY="$HOME/venvs/vsearch-demo/bin/python"
mkdir -p "$OUT"
cp deep30m.example.json "$OUT/deep30m.json"
ls -lh "$DATA/packed/data" "$DATA/index-30000000/data" "$DATA/queries/data" "$DATA/truth-30000000/data"
find "$DATA" -maxdepth 2 -name '*manifest*'
```

Edit your copied JSON's four path fields to absolute paths before using sudo (HOME may change). Verify against the actual dataset manifest that the index contains 30M rows at dimension 96, packed prefix is FP32 10/page, and the query and truth files correspond to that exact prefix. If Python FAISS is available in the preparation environment, use `faiss.read_index` to inspect ntotal and d there. The runner checks files, range length and query/truth headers. It trusts the manifest's index association; the binary checks the index dimension and capacity.

From handoff and newer opt/twossd.sh, 30M is the first 12,288,000,000 B of the existing 100M copy starting at 8 GiB on xmem-sn850x. This is a documented candidate range. Ask the owner to confirm its current registration and content, the remote README lock procedure, and permissions before setting the following variables. If any identity differs, stop and resolve with the owner.

```bash
export DEV=/dev/disk/by-partlabel/xmem-sn850x
export FIRST=8589934592
export LENGTH=12288000000
readlink -f "$DEV"
lsblk -o NAME,PKNAME,TYPE,SIZE,MOUNTPOINTS,PARTLABEL
findmnt /
ls -l /dev/xmem "$DEV"
cat /sys/class/nvme/nvme*/state
ls -ld /tmp/sky-box-lock 2>/dev/null || true
```

The handoff and opt/twossd.sh use read-only `cmp` for content verification. Have the operator/team verify the exact range against the packed prefix using the team's established read-only verification procedure under the shared lock. No raw-device probing beyond metadata checks is automated by this suite. Only pass `--confirm-raw` after the actual content and range are confirmed. If /dev/xmem is unavailable, request the machine owner's assistance. Never use bench/ssd fill/check/rand, ncu replay on NVMe kernels, raw write commands, or the system SSD partition.

## 3. Dry run and locked preflight

Use bash in the demo directory. The example runs Python directly under sudo only when required by device permissions. Preserve only the library-path environment needed by the known executable, use the explicit venv interpreter, and keep output in your own directory. Ensure your sudo policy permits the command. Without elevated permissions, use the same command with sudo removed. The runner acquires /tmp/sky-box-lock once around the workload(s), checks GPU availability, device label, non-root/unmounted parent, controller state, byte bounds and permissions. Preflight acquires/releases the same lock and launches no workload.

```bash
COMMON=(--manifest "$OUT/deep30m.json" --binary "$APP" --output "$OUT" \
  --raw-device "$DEV" --raw-first "$FIRST" --raw-length "$LENGTH" \
  --batch-size 100 --batches 4800 --warm 5 --interval 1 --timeout 300)
"$PY" runner.py --mode compare "${COMMON[@]}" --dry-run
sudo env LD_LIBRARY_PATH="$LD_LIBRARY_PATH" "$PY" runner.py --mode compare \
  "${COMMON[@]}" --confirm-raw --preflight
```

If the preflight sees an existing lock, coordinate with its owner and retry later. If the controller reports anything except live or the partition differs from the registered label, stop. For a short rehearsal, repeat the command with `--batches 100 --session rehearsal` (new session name each time), inspect final recall and measured QPS, then choose one fixed measured count for both arms. 4800 batches is a starting estimate. For 512-query batches, use `--batch-size 512 --batches 940` as an initial equal-query estimate; the runner writes new matching small query/truth prefix files within the session only.

### M13: verified desktop GPU processes

The default preflight refuses every active compute context reported by NVIDIA. Some browsers use combined compute/graphics (C+G) contexts for desktop acceleration, including Google Chrome's `/opt/google/chrome/chrome --type=gpu-process`. With the operator's explicit `--allow-desktop-gpu`, the runner permits only verified C+G browser GPU subprocesses. It reads NVIDIA's selected-GPU XML process types and checks the live Linux /proc/PID executable, start time and NUL-separated command-line arguments. The recognized system-installed executable paths are:

- /opt/google/chrome/chrome
- /usr/lib/chromium/chromium
- /usr/lib/chromium-browser/chromium-browser
- /opt/microsoft/msedge/msedge

The executable and argv[0] must agree, and the role argument must uniquely be `--type=gpu-process`. Unknown executables, other roles, compute-only processes, VSearch, conflicting identity evidence, unavailable process type information or failed procfs inspection cause rejection. A small VRAM allocation or low GPU utilization does not qualify a process. Ordinary graphics-only contexts outside the compute list remain outside the compute check. The operator should confirm that any permitted browser GPU subprocess is being used for desktop activity. The lock, free-VRAM capacity and raw-device checks continue to run under the shared lock. When both arms run in one invocation, the runner checks GPU processes and VRAM again before the second arm.

To validate without launching a benchmark, use the same `COMMON` array from section 3. First inspect the GPU process table for the selected GPU:

```bash
nvidia-smi --id=0
nvidia-smi --id=0 --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader,nounits
```

Replace GPU index 0 if the runner uses a different `--gpu`. With Chrome running as described, the first command below should report REJECT and exit nonzero. The second should report ALLOW for the verified browser GPU subprocess, then perform the same remaining preflight checks.

```bash
sudo env LD_LIBRARY_PATH="$LD_LIBRARY_PATH" "$PY" runner.py --mode compare \
  "${COMMON[@]}" --confirm-raw --preflight

sudo env LD_LIBRARY_PATH="$LD_LIBRARY_PATH" "$PY" runner.py --mode compare \
  "${COMMON[@]}" --confirm-raw --preflight --allow-desktop-gpu
```

For an explicitly authorized desktop-GPU experiment, append `--allow-desktop-gpu` to the actual run command for each arm as well. The flag applies to that invocation only. Each GPU check prints ALLOW/REJECT, PID, NVIDIA process name, memory in MiB (or N/A), process type and decision reason. Accepted and rejected checks both write separate JSON files under `$OUT/.preflight/`, with the filename printed on the terminal. Each launched arm copies its GPU check into `$OUT/$SESSION/<mode>/gpu_preflight.json` and includes it in state.json's config metadata. Per-arm process metadata is kept apart from the shared workload configuration so changing desktop PIDs between runs is recorded without changing dataset/session compatibility.

```bash
ls -lt "$OUT/.preflight/"
# After the actual experiment, inspect its per-arm audit:
python -m json.tool "$OUT/$SESSION/baseline/gpu_preflight.json"
```

If the XML type query or process inspection is unavailable, the opt-in preflight refuses the context and records its reason. The checks are snapshots made while the shared lock is held; actual benchmark contention should still be assessed using the dashboard and recorded process allocations.

## 4. Start the monitor and forward the port

Terminal A on remote, as your normal user:

```bash
cd "$DEMO_DIR"
source "$HOME/venvs/vsearch-demo/bin/activate"
bash start_monitor.sh --output "$OUT" --port 8765 --interval 1
```

Windows PowerShell (replace USER and HOST, use the team's actual SSH endpoint):

```powershell
ssh -N -L 8765:127.0.0.1:8765 USER@HOST
```

Open http://127.0.0.1:8765. Before any runner starts, CPU, Host RAM, GPU and the per-NVMe hardware timeline should update in IDLE; CPU/SSD rates require two samples. QPS, latency and process-specific metrics remain N/A. Existing completed sessions stay visible as COMPLETED, with fresh live hardware beside their recorded results. The monitor does not execute workload commands. You may use browser fullscreen (F11) at 1920×1080.

To select one SSD, first inspect names using read-only kernel metadata:

```bash
awk '$3 ~ /^nvme[0-9]+n[0-9]+$/ {print $3}' /proc/diskstats
# Replace nvme1n1 below with the intended SSD's actual namespace name.
bash start_monitor.sh --output "$OUT" --port 8765 --interval 1 --disk nvme1n1 --gpu 0
```

Use one monitor instance on this port. The default lists each NVMe namespace individually. Monitoring neither opens the raw partition nor uses the benchmark lock. The GPU index controls idle collection; while running, hardware source and GPU index identify the runner's samples. The same `$OUT` is required in Terminal A and Terminal B (for both default and explicit disk selections).

## 5. Run both arms

Terminal B remote, after setting the variables and COMMON array above:

```bash
SESSION="demo-$(date +%Y%m%d-%H%M%S)"
sudo env LD_LIBRARY_PATH="$LD_LIBRARY_PATH" "$PY" runner.py --mode baseline \
  "${COMMON[@]}" --confirm-raw --session "$SESSION"
sudo env LD_LIBRARY_PATH="$LD_LIBRARY_PATH" "$PY" runner.py --mode xmem \
  "${COMMON[@]}" --confirm-raw --session "$SESSION"
```

Alternatively, run both sequentially under one lock with `--mode compare` and the same arguments. If using unprivileged device access, the script wrapper is `bash run_demo.sh` with identical arguments and an activated venv. A new session name starts a fresh comparison. The follow-live button selects the newest running mode, and the io_uring/xmem buttons select retained timelines.

Controlled options: `--copy pages`, `--pipeline 1`, `--xmem-arm gpu` (uncached direct reads), `--chain gpu` (current source default), `--cache-pages N` and `--l2-pages N` (4 KiB pages). Create a new session when changing parameters. Keep both arms at the same batch/warm/query/SSD parameters. The host-chain default is selected for stability over longer runs; record that choice in the demo. File-backed baseline alone: remove all raw arguments and use `--mode baseline --disk <actual-namespace>` with the confirmed backing disk. It cannot be combined with raw xmem in a matched session.

## 6. Export and cleanup

```bash
ls -l "$OUT/$SESSION"
ls -l "$OUT/$SESSION"/{baseline,xmem}/
python -m json.tool "$OUT/$SESSION/baseline/state.json"
python -m json.tool "$OUT/$SESSION/xmem/state.json"
tar -czf "$OUT/$SESSION.tar.gz" -C "$OUT" "$SESSION"
```

Copy the archive to Windows with SCP. It contains only run metadata, raw logs, application batch CSV, sampled JSONL and small query prefixes if created. To replay, extract to your own results directory and run `python monitor.py --output PATH --session SESSION`.

Ctrl+C in Terminal B requests supervised cleanup. On timeout/failure the supervisor drains its own child process group before releasing its lock. Wait for runner exit. Ctrl+C in Terminal A stops the foreground server, or from another terminal of the same user run `bash stop_monitor.sh --port 8765`. Close the Windows SSH forwarding terminal. Verify `ls -ld /tmp/sky-box-lock` and `nvidia-smi` after the runner finishes. A lock can legitimately belong to another job; do not delete it. If a kernel I/O hangs or reports controller errors, stop the recording and inform the machine owner.

## Troubleshooting

- GPU already has active compute processes: inspect the printed PID/type/executable verdict and `$OUT/.preflight/` report. For the verified Chrome C+G desktop GPU subprocess, follow the M13 opt-in preflight above. Any other compute workload or unverified identity remains a rejection.
- GPU cards N/A: inspect Hardware Monitoring Status and the GPU sample timestamp. Confirm NVML Python package in both the monitor and runner interpreters or check nvidia-smi availability; the fallback runs at most every five seconds. GPU index explicitly binds CUDA to the UUID sampled by NVML.
- IDLE with hardware N/A: wait one sampling interval for deltas, then inspect Collector Error text and /proc/stat, /proc/meminfo and /proc/diskstats availability. Confirm the chosen `--disk` exactly matches a device name. A missing NVML package alone no longer prevents CPU/RAM/SSD updates.
- Monitor source still says monitor while runner executes: confirm both processes use the same absolute output directory, updated M12 files, and that the runner's state.json is readable by the normal monitor user. The first runner rate sample or a stale runner may temporarily leave monitor collection active.
- COMPLETED continues to update live hardware. Expand Recorded experiment hardware timeline for historical samples rather than treating the current cards as the completed run's measurements.
- Linux SSD reads near zero on xcache: expected possibility for GPU-issued queues. Inspect logical SSD payload instead.
- Invalid recall or failed byte check: verify matched manifest, raw content and range. Do not present failed results as completed.
- Slow or short demo: use a rehearsal's measured QPS to set matched fixed batches; the timeout is only a failure boundary.
- Session conflict: select another name, or continue the other mode using byte-identical common configuration.
- Monitoring overhead: perform matched remote runs with monitoring on/off (same binary, workload and placement), compare distributions, adjust interval to 1–2 s if required.
