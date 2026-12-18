# Baseline Usage Guide

**Implementation revision:** `a0a3871` (search implementation validated at `a43a14e`, experiment framework introduced at `5bf5eea`)

**Tasks:** P0–P4, V01–V13, G01–G11, E01–E13, E17; E14–E16 pending team integration.

本文件提供 Conventional Baselines 的編譯、執行、驗證與實驗重現方式。架構與程式碼見 [IMPLEMENTATION.md](IMPLEMENTATION.md)，資料建置見 [DATASET.md](DATASET.md)，實驗結果見 [EXPERIMENTS.md](EXPERIMENTS.md)。所有命令均由操作者在已獲授權的 Linux 環境手動執行。

## 1. Shared Machine & Environment

**Tasks:** V01–V03, G01–G03

### 1.1 Machine and ownership

已驗證環境為共享 Linux GPU Machine：RTX 4070 SUPER（nvidia-smi 回報 12,282 MiB）、Ryzen 7 9850X3D、約 30 GiB RAM、NVMe SSD、kernel `7.3.1-xmem`、CUDA 13.4.92、GCC 15.2。以下是當時的部署路徑，而非所有機器的固定要求。

| Component | Existing path |
|---|---|
| Baseline workspace | `$HOME/vsearch-baseline` |
| Core source / executable | `$HOME/vsearch-baseline/final` |
| Updated DEEP preparation and suite | `$HOME/vsearch-baseline/datasets/deep-prep-tools` |
| Original DEEP10M | `$HOME/deps/data` |
| New DEEP prefixes | `$HOME/vsearch-baseline/datasets/deep-scalability-v1` |
| Python environment | `$HOME/vsearch-baseline/.venv` |
| Experiment outputs | `$HOME/vsearch-baseline/experiments` |

`~/xmem` 僅供讀取既有依賴；不要修改 `~/sky`、kernel、driver、raw partitions 或全域設定。其他組員應使用自己的可寫工作目錄，並協調共用資料的唯讀使用。不要在共享 checkout 上任意 checkout、pull 或覆寫已驗證 executable。

### 1.2 Environment setup

```bash
export CUDA_HOME=/usr/local/cuda-13.4
export PATH="$CUDA_HOME/bin:$PATH"
export FAISS_DIR="$HOME/deps/faiss-1.16.1"
export URING_DIR="$HOME/deps/liburing-2.15"
export CCCL="$HOME/xmem/build/_deps/cccl-3.5.0"
export LD_LIBRARY_PATH="$FAISS_DIR/lib:$URING_DIR/lib:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export EXPERIMENT_PYTHON="$HOME/vsearch-baseline/.venv/bin/python"
export OMP_NUM_THREADS=2
core="$HOME/vsearch-baseline/final"
prep_src="$HOME/vsearch-baseline/datasets/deep-prep-tools"
app="$core/build/apps/vsearch/vsearch"
x="$core/apps/vsearch/experiments"
suite="$prep_src/apps/vsearch/experiments/run_all.sh"
scale="$HOME/vsearch-baseline/datasets/deep-scalability-v1/scalability.json"
```

```bash
uname -r
nvcc --version
nvidia-smi
"$EXPERIMENT_PYTHON" -c 'import sys,numpy,faiss; print(sys.version); print(numpy.__version__,faiss.__version__)'
git -C "$core" rev-parse HEAD
git -C "$prep_src" rev-parse HEAD
```

Python 3.11+、NumPy、CPU FAISS 用於資料建置與測試；實際搜尋需 C++ GPU FAISS、CUDA、liburing 與 CCCL。已驗證 Python environment 使用 Python 3.14.4、NumPy 2.3.5、CPU FAISS 1.16.1。CPU index serialization 必須與 GPU FAISS 相容。

### 1.3 Machine reservation

執行前先與組員確認使用時段，再檢查：

```bash
ls -ld /tmp/sky-box-lock 2>/dev/null || true
nvidia-smi
ps -eo pid,user,pcpu,pmem,etime,args --sort=-pcpu | head -n 20
iostat -dx 1 3
```

沒有 lock 不代表無人使用。所有 GPU/SSD benchmark 與大型資料建置都遵守 `/tmp/sky-box-lock`。Experiment Suite 和 DEEP Preparation 的 real stages 自行取得 lock，不可在外層再取得同一 lock。

手動執行 GPU/SSD 命令時使用下列 Bash wrapper；它只在 mkdir 成功後設定清理 trap，並僅移除自己建立且仍具有相同 device/inode 的空目錄。使用前確認所有參與者遵守同一協議。

```bash
with_box_lock() (
    set -euo pipefail
    lock=/tmp/sky-box-lock
    mkdir -m 700 -- "$lock" || { echo 'Machine lock unavailable' >&2; exit 1; }
    identity=$(stat -c '%d:%i' -- "$lock")
    cleanup() {
        if [ "$(stat -c '%d:%i' -- "$lock" 2>/dev/null || true)" = "$identity" ]; then
            rmdir -- "$lock"
        fi
    }
    trap cleanup EXIT
    # Run foreground only; do not detach or launch background jobs.
    "$@"
)
```

手動 wrapper 適用於正常前景命令，並非完整 process-group supervisor。中斷時確認所有 child processes 已結束才允許他人使用；若遇殘留 lock，不可自行刪除其他持有者的 lock。長時間實驗優先使用 suite 的 supervision。

## 2. Build & Unit Tests

**Tasks:** V01–V08; P0–P4

若已有驗證過的 executable，可跳過重新編譯。若要修改或重建，請在自己的 checkout 執行；以下 `core` 指向操作者有權修改的 source tree。

```bash
cd "$core"
make vsearch NVCC="$CUDA_HOME/bin/nvcc" \
    FAISS_DIR="$FAISS_DIR" URING_DIR="$URING_DIR" CCCL="$CCCL"
make build/apps/vsearch/test_scatter build/apps/vsearch/test_pipeline \
    build/apps/vsearch/test_formats NVCC="$CUDA_HOME/bin/nvcc" \
    FAISS_DIR="$FAISS_DIR" URING_DIR="$URING_DIR" CCCL="$CCCL"
ldd "$app"
```

確認 `ldd` 無 `not found`；保留 build log、Git commit、dirty status 與 executable SHA-256。原始 baseline revision 為 `bb1880141775e4cce390abf9bc87fed4471a0cde`，若需要 V01 original build，使用獨立 source tree，不要將 final checkout 切回舊版。

```bash
# V02, V04–V08: host-side checks
"$core/build/apps/vsearch/vsearch_host" --selftest
"$core/build/apps/vsearch/test_pipeline"
out=$(mktemp -d "$HOME/vsearch-baseline/formats.XXXXXXXX")
"$core/build/apps/vsearch/test_formats" "$out/formats"
"$EXPERIMENT_PYTHON" -B -m unittest discover -s "$core/apps/vsearch" -p 'test_*.py' -v
# V03: GPU test requires machine reservation
with_box_lock "$core/build/apps/vsearch/test_scatter"
```

若 host-side tests 涉及共享 SSD 負載，也應取得 lock。Core P0–P4 的 Python suite 為 23 cases；更新後的 source 可能另含 DEEP tests，不應將測試總數混為一談。

## 3. Select Dataset

**Tasks:** P1, G11, E01–E13, E16

### 3.1 Original DEEP10M (E01–E10)

```bash
export VSEARCH_FILE="$HOME/deps/data/deep10M.packed"
export VSEARCH_INDEX="$HOME/deps/data/deep10M.ivf65536_pq32.faissindex"
export VSEARCH_QUERIES="$HOME/deps/data/query.public.10K.fbin"
export VSEARCH_GT="$HOME/deps/data/gt10M-top100.bin"
first=0
len=4096000000
```

### 3.2 Shared DEEP prefixes (E11–E13, E16)

```bash
root="$HOME/vsearch-baseline/datasets/deep-scalability-v1"
rows=100000000  # 10000000, 20000000, 30000000, 40000000, 50000000, 100000000
export VSEARCH_FILE="$root/packed/data"
export VSEARCH_INDEX="$root/index-$rows/data"
export VSEARCH_QUERIES="$root/queries/data"
export VSEARCH_GT="$root/truth-$rows/data"
first=0
len=$((rows / 10 * 4096))
```

上述公式只適用於這六個 page-aligned、d=96 prefixes。`LEN` 是 logical range，不是共用 packed file 的完整大小。Scalability DEEP10M 使用重新訓練的 index，不能替代 E01–E10 的原始 workload。每個 prefix 必須配對自己的 index/truth；不要將 100M index 搭配 10M range。

```bash
for f in "$VSEARCH_FILE" "$VSEARCH_INDEX" "$VSEARCH_QUERIES" "$VSEARCH_GT"; do
    test -f "$f" || { echo "Missing $f" >&2; break; }
    stat -Lc '%s %n' "$f"
done
```

若任何檔案缺少或尺寸不符，停止執行。輸入須為支援 O_DIRECT 的 regular file，query count 必須為 batch size 的正整數倍，truth K 至少為 10。對完整 artifacts 的驗證與重建請參考 DATASET.md。

## 4. Run Conventional Baselines

**Tasks:** P2, V09–V11, E01–E02, E13

CLI：`vsearch ARM FIRST LEN`，FIRST/LEN 使用 bytes 且對齊 4096。以下使用 Section 3 已選定的資料。

### 4.1 Common parameters

```bash
export VSEARCH_BATCH=100 VSEARCH_R=60 VSEARCH_NPROBE=128
export VSEARCH_WARM=5 VSEARCH_BATCHES=100 VSEARCH_QPS=0
export VSEARCH_SYNTH=0 VSEARCH_DEPTH=256 VSEARCH_RINGS=1
export VSEARCH_CHUNK=1024 VSEARCH_FIXED=0
export VSEARCH_IOPOLL=0 VSEARCH_SQPOLL=0 VSEARCH_TOL=1e-5
unset VSEARCH_VERIFY VSEARCH_RESULT_DUMP XMEM_LAT_DUMP
```

### 4.2 Five modes

以下為五個獨立執行範例，不代表應全部在 100M 執行。每次先確認 machine availability；正式比較使用 Section 6 suite。

```bash
# Full VRAM (only when expected to fit)
with_box_lock env VSEARCH_PIPELINE=1 VSEARCH_COPY=pages "$app" vram "$first" "$len"
# V0 Pages / Records
with_box_lock env VSEARCH_PIPELINE=1 VSEARCH_COPY=pages "$app" uring "$first" "$len"
with_box_lock env VSEARCH_PIPELINE=1 VSEARCH_COPY=records "$app" uring "$first" "$len"
# V1 Pages / Records
with_box_lock env VSEARCH_PIPELINE=2 VSEARCH_COPY=pages "$app" uring "$first" "$len"
with_box_lock env VSEARCH_PIPELINE=2 VSEARCH_COPY=records "$app" uring "$first" "$len"
```

Full VRAM 實際 placement 為 packed，即使 `VSEARCH_COPY=pages`。V1 僅支援 scored uring，不能搭配 vram、skip、synthetic 或其他 backends。DEEP30M–100M 在已驗證硬體上觀察到 full-vector OOM；不要在正式 throughput comparison 重複測試已知 OOM，capacity probe 另由 E11 管理。

### 4.3 Runtime parameters

| Variable | App default | Formal benchmark | Meaning |
|---|---:|---:|---|
| `VSEARCH_BATCH` | 1000 | 100 | Queries per batch |
| `VSEARCH_R` | 60 | 60 | Candidates/query, 10–1024 |
| `VSEARCH_NPROBE` | 128 | 128 | IVF probes |
| `VSEARCH_WARM` | 2 | 5 | Warm-up batches |
| `VSEARCH_BATCHES` | 10 | 100 | Measured batches |
| `VSEARCH_QPS` | 0 | 0 | 0 closed-loop; positive offered QPS |
| `VSEARCH_PIPELINE` | 1 | mode-specific | 1 sequential; 2 double-buffered |
| `VSEARCH_COPY` | pages | mode-specific | pages / records |
| `VSEARCH_DEPTH` | 256 | 256 | Entries per ring |
| `VSEARCH_RINGS` | 1 | 1 | Ring count |
| `VSEARCH_CHUNK` | 1024 | 1024 | Pages per staged copy |
| `VSEARCH_FIXED` | 1 | 0 | Request fixed buffer registration |
| `VSEARCH_IOPOLL` | 0 | 0 | I/O polling |
| `VSEARCH_SQPOLL` | 0 | 0 | Submission queue polling |
| `VSEARCH_TOL` | 1e-5 | 1e-5 | Recall tie tolerance |
| `VSEARCH_SYNTH` | 0 | 0 | Positive: read-only synthetic count, not scored |
| `VSEARCH_DIM` | 96 | not used | Synthetic dimension only |

`B × R × 4096` 不得超過 1 GiB。Fixed buffer request 不保證註冊成功，需查看 stderr；正式實驗固定 `VSEARCH_FIXED=0`。不要為了註冊而擅自修改系統 memlock limit。

## 5. Correctness Validation

**Tasks:** P0, V10–V13, E12

建議使用 automated correctness group（見 Section 6）。手動檢查可使用 `VSEARCH_VERIFY=sampled` 與獨立結果 dump：

```bash
out=$(mktemp -d "$HOME/vsearch-baseline/check.XXXXXXXX")
with_box_lock env VSEARCH_PIPELINE=1 VSEARCH_COPY=pages \
    VSEARCH_VERIFY=sampled VSEARCH_RESULT_DUMP="$out/v0.tsv" \
    "$app" uring "$first" "$len" >"$out/v0.stdout" 2>"$out/v0.stderr"
with_box_lock env VSEARCH_PIPELINE=2 VSEARCH_COPY=pages \
    VSEARCH_VERIFY=sampled VSEARCH_RESULT_DUMP="$out/v1.tsv" \
    "$app" uring "$first" "$len" >"$out/v1.stdout" 2>"$out/v1.stderr"
grep -E 'verify mode=sampled status=pass ' "$out/v0.stderr" "$out/v1.stderr"
"$EXPERIMENT_PYTHON" "$core/apps/vsearch/compare_results.py" "$out/v0.tsv" "$out/v1.tsv"
```

確認每個命令 exit 0 才繼續。Dump path 必須尚未存在；不得重用已發布的 TSV。Exact comparator 比較 ordered candidates、Top-K、FP32 bits 與 recalls。`exhaustive` 用於小型 fixture，包含 warm-up 的所有有效 candidate occurrences；不要用於正式效能測量。未設定 verification 仍保留 legacy final-batch check。

10M/20M 可使用 VRAM reference；較大 prefixes 使用 V0 Pages reference 並搭配 byte check 與 Ground Truth Recall。詳細結果見 EXPERIMENTS.md。

## 6. Automated Experiment Reproduction

**Tasks:** V12–V13, E01–E13, E17

所有 suite 命令自行取得 lock，無需 `with_box_lock`。以下為已執行的正式配置及重現指令；先確認機器使用權與足夠時間，不要一次無條件執行全部 groups。

```bash
cd "$core"
bash "$x/run_all.sh" --dry-run --profile quick --all
bash "$x/run_all.sh" --profile quick --max-runtime 1800 correctness
bash "$x/run_all.sh" --profile quick --max-runtime 1800 benchmark
```

| IDs | Group | Formal configuration |
|---|---|---|
| E01–E02 | benchmark | 5 modes × 5 repetitions |
| E03 | batch-sweep | 7 batch sizes × 5 modes × 5 reps; 10 query cycles |
| E04–E06 | io-sweep | 36 configurations × 5 reps |
| E07 | qps-sweep | 5 rates × 5 modes × 5 reps; 1801 measured batches/run |
| E08–E10 | memory | 5 separate invocations × 5 modes; 500 measured batches/run, 200 ms requested sampling |
| E11–E13 | scalability | 6 capacity probes, 26 correctness searches, 20 comparisons, 130 timing runs |

### 6.1 Original DEEP10M experiments

```bash
# E01–E02
bash "$x/run_all.sh" --profile full --max-runtime 1800 benchmark
# E03
bash "$x/run_all.sh" --profile full --max-runtime 7200 \
    --sweep-cycles 10 --sweep-queries 10000 --warm-batches 5 --repetitions 5 batch-sweep
# E04–E06
bash "$x/run_all.sh" --profile full --max-runtime 3600 io-sweep
# E07 (rates: 4000,9000,12000,18000,36000)
bash "$x/run_all.sh" --profile full --qps-min-batches 1800 --qps-seconds 5 \
    --repetitions 5 --max-runtime 3600 qps-sweep
# E08–E10: one invocation; repeat independently for five rounds
bash "$x/run_all.sh" --profile full --sample-ms 200 memory
```

Suite 預設使用原始 DEEP10M；不要假設手動 export 的 dataset path 會自動切換 suite。單一資料可使用 `--dataset path.json`。DEEP100M 的額外 E03–E07 sweep 仍需先確認 planner 能排除 VRAM mode，未列入已完成實驗。

### 6.2 Scalability (E11–E13)

使用後續 DEEP preparation checkout 的 suite 與已驗證 core executable：

```bash
bash "$suite" scalability --dry-run --profile full --app "$app" --scale-datasets "$scale"
bash "$suite" scalability --profile quick --app "$app" --scale-datasets "$scale"
bash "$suite" scalability --profile full --max-runtime 7200 --app "$app" --scale-datasets "$scale"
```

E11 expected OOM 必須同時有 full-vector allocation role 與 CUDA OOM；不是任何 nonzero exit 都算通過。E12 開啟 correctness diagnostics；E13 關閉 explicit verification/dump。完整 JSON 由 DATASET.md 的 G11 export 產生。

### 6.3 Resume and output collection

```bash
# Replace the session name and keep original configuration/group options.
bash "$x/run_all.sh" --profile full --resume vsearch-XXXXXXXX --max-runtime 3600 io-sweep
# Reparse a session into a new collected output directory.
"$EXPERIMENT_PYTHON" "$x/collect_results.py" "$HOME/vsearch-baseline/experiments/vsearch-XXXXXXXX"
```

`--run-timeout` 限制單一 workload；`--max-runtime` 限制 invocation 排程與 active commands，cleanup/collection 可能使總 wall time 超過指定值。預設 fail-fast；`--continue-on-error` 只繼續獨立工作。Resume 依 source/executable、dataset identity、configuration/environment 重用成功結果，失敗或變更設定會建立新 attempt。

輸出包含 `runs.csv`、`batch_metrics.csv`、`summary.csv`、`correctness.csv`、`speedup.csv`、`failed_runs.csv`，以及各 run 的 raw stdout/stderr、command、metadata。正式完成紀錄未獨立產生 `capacity.json`；capacity 資訊以 runs/logs 為準。不要只看 CSV 中的 QPS 而忽略失敗狀態、completed query count 或 correctness。

### 6.4 E17 — DEEP100M large-batch benchmark

在同一 Bash session 完成 §1.2 環境設定並定義 §1.3 的 `with_box_lock`。建立專用目錄，只寫入新的 query/truth prefix 與設定檔，packed dataset 與 index 直接引用原路徑。

```bash
set -euo pipefail
src="$HOME/vsearch-baseline/datasets/deep-prep-tools"
out="$HOME/vsearch-baseline/datasets/deep-scalability-v1"
app="$HOME/vsearch-baseline/final/build/apps/vsearch/vsearch"
suite="$src/apps/vsearch/experiments/run_all.sh"

export OMP_NUM_THREADS=2

e17=$(mktemp -d "$HOME/vsearch-baseline/experiments/e17-XXXXXXXX")
```

```bash
with_box_lock python "$src/apps/vsearch/experiments/prepare_queries.py" \
    "$out/queries/data" \
    "$out/truth-100000000/data" \
    9728 "$e17"

with_box_lock python - "$out" "$e17" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
dest = Path(sys.argv[2]).resolve()

entries = json.loads(
    (root / "scalability.json").read_text()
)

entry = next(
    dict(x) for x in entries
    if x["rows"] == 100_000_000
)

for key in ("packed", "index", "queries", "truth"):
    entry[key] = str((root / entry[key]).resolve())

entry["queries"] = str(dest / "prefix.fbin")
entry["truth"] = str(dest / "prefix.truth")
entry["query_count"] = 9728
entry["vram"] = "oom"

path = dest / "deep100m-e17.json"
path.write_text(json.dumps(entry, indent=2))
print(path)
PY
```

兩組共用下列參數，僅調整 queue depth 與 chunk pages。

```bash
common_args=(
    scalability
    --profile full
    --app "$app"
    --scale-datasets "$e17/deep100m-e17.json"
    --batch-size 512
    --candidates 60
    --nprobe 128
    --rings 1
    --fixed-requested 0
    --iopoll 0
    --sqpoll 0
    --offered-qps 0
    --warm-batches 5
    --measured-batches 190
    --scale-check-batches 12
    --repetitions 5
    --seed 2026
    --max-runtime 1800
    --run-timeout 300
)

control_args=(
    --queue-depth 256
    --chunk-pages 1024
)

tuned_args=(
    --queue-depth 512
    --chunk-pages 128
)
```

```bash
bash "$suite" "${common_args[@]}" \
    "${control_args[@]}" --dry-run \
    > "$e17/control-plan.log" 2>&1

bash "$suite" "${common_args[@]}" \
    "${tuned_args[@]}" --dry-run \
    > "$e17/tuned-plan.log" 2>&1
```

確認兩份 plan 各有 28 jobs。正式執行由 suite 自行取得 lock，Control 成功結束後才啟動 Tuned。各組預期 27 pass、1 次 expected full-vector OOM。

```bash
(
    set -o pipefail
    bash "$suite" "${common_args[@]}" "${control_args[@]}" 2>&1 | tee "$e17/control-run.log"
) && (
    set -o pipefail
    bash "$suite" "${common_args[@]}" "${tuned_args[@]}" 2>&1 | tee "$e17/tuned-run.log"
)
```

從兩次執行各自印出的 `Parsed results` 目錄讀取 CSV。下列範例只取正式 throughput case，stage 與 latency 的單位為 ms。

```bash
for config in control tuned; do
    collected=$(sed -n 's/^Parsed results: //p' "$e17/$config-run.log")
    python - "$config" "$collected" <<'PY'
import csv
import sys
from pathlib import Path

config, directory = sys.argv[1:]
def rows(name):
    with (Path(directory) / name).open(newline="") as stream:
        yield from (r for r in csv.DictReader(stream) if r["case"] == "E13-throughput")

metrics = set("""p50_ms p99_ms p999_ms search_p50_ms pages_p50_ms read_p50_ms
                 rerank_p50_ms pages_per_batch drive_bytes_per_query host_bytes_per_query
                 recall_id recall_tie""".split())
for r in rows("summary.csv"):
    metric = r["metric"]
    if metric == "achieved_qps":
        relative = 100 * float(r["stdev"]) / float(r["median"])
        print(config, r["mode"], "QPS median/SD/min/max", r["median"], r["stdev"],
              r["min"], r["max"], f"SD/Median={relative:.4f}%")
    elif metric in metrics:
        print(config, r["mode"], metric, r["median"])
for r in rows("speedup.csv"):
    if r["mode"].startswith("v1-") and r["baseline"] == r["mode"].replace("v1-", "v0-", 1):
        print(config, r["mode"], "/", r["baseline"], r["speedup"])
PY
done
```

## 7. Metrics & Troubleshooting

**Tasks:** P0, P4, E01–E17

| Symptom / field | Interpretation / action |
|---|---|
| `not found` in ldd | 檢查 library prefixes 與 LD_LIBRARY_PATH；不要擅自安裝全域套件 |
| Full-vector OOM | 確認 stderr 包含 `vram_reader::all_ full-vector database allocation` 與 CUDA OOM；改用 uring 作正常搜尋 |
| Fixed registration fallback | 檢查實際 stderr；正式對照統一 fixed=0 |
| Short read / invalid range | 檢查 logical FIRST/LEN、regular-file size、index cardinality 與 alignment |
| Comparator failure | 保留兩份 dumps，先查 candidate order、offset、result bits；不要直接放寬 tolerance |
| Existing lock | 停止，聯絡持有者；不可移除未知 lock |
| QPS below offered rate | Open-loop 可能 overload，檢查 arrival delay 與 drain；非必然表示掉 request |
| P99/P999 | Batch latency percentiles；樣本少時尾端估計粗糙 |
| `read_ms` | 包含 SSD I/O、host staging/gather 與 H2D completion，非純 SSD latency |
| `host_bytes` / `drive_bytes` | Logical payload counters，非實測 DRAM/PCIe/NVMe traffic |
| Launch-to-window | Initialization + warm-up，非獨立 initialization timer |

Performance QPS 排除初始化與 warm-up，包含測量區間內的 startup/drain；V1 stage intervals 可能重疊。`XMEM_LAT_DUMP` 可輸出 float32 microsecond batch latency samples；`window_start_epoch` 用於 trace 對齊，result dump 則使用包含 warm-up 的 logical batch IDs。

E14–E16 尚待團隊整合。比較 xmem 時使用相同 index/query/truth、vector bytes、search parameters、arrival pattern，並確認同一 SSD 或明確揭露 storage placement 差異。Raw device access 需另行協調；本文件不提供 raw-device 寫入指令。

## 8. Deployment & Version Notes

若需將本機 branch 部署至另一台機器，可使用 Git bundle 或經授權的 repository fetch，在自己的 checkout 進行；不要覆寫現有共享樹。

```bash
# On source checkout
 git bundle create xmem-baseline.bundle baseline
 git bundle verify xmem-baseline.bundle
# Transfer the bundle using the approved method, then clone to a new path.
 git clone -b baseline /path/to/xmem-baseline.bundle /path/to/new-checkout
```

本文件整合歷史 `DEPLOYMENT.md`、`P0_VALIDATION.md` 與 `experiments/README.md` 的操作規格，更新為實際完成的 E01–E13 參數及 DEEP artifacts。舊文件先保留為 provenance。各命令為既有部署紀錄或依其整理的重現範例，並非此次重新執行。個別機器路徑、可用 GPU/SSD 與版本需由操作者確認。
