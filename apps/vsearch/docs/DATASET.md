# Dataset Preparation & Provenance

**Implementation Tasks:** P1, D01–D08, R01–R05  
**Deployment / Validation:** G01–G11, V08, V12–V13  
**Related Experiments:** E01–E13, E16 (team comparison pending)  
**Source checkpoints:** `e717442`, `a7016d0`–`a0a3871`

本文件記錄資料來源、格式、建置、驗證及重現方式。Pipeline 實作見 [IMPLEMENTATION.md](IMPLEMENTATION.md)，效能結果見 `EXPERIMENTS.md`。D、R 採 Task Group Mapping，不推定未核對的個別 Task / Commit 對應。

## 1. Dataset Overview & Provenance

**Tasks:** P1, D01–D08；E01–E13, E16

| Workload | Purpose | Source / Index |
|---|---|---|
| Tiny fixture | V12–V13 | Deterministic generated data, independent small IVF-PQ |
| Original DEEP10M | E01–E10 | Existing artifacts in `$HOME/deps/data` |
| DEEP10M–100M prefixes | E11–E13, planned E16 | Public DEEP1B nested prefixes, newly trained shared IVF-PQ model |

原始 DEEP10M Index 與 Scalability DEEP10M Index 不同；不可將兩者的效能差異完全歸因於 Dataset Size。原始 Index 的完整訓練 provenance 未取得。

### 1.1 Original DEEP10M

現有資料位於 `$HOME/deps/data/`，使用 `deep10M.packed`、`deep10M.ivf65536_pq32.faissindex`、`query.public.10K.fbin`、`gt10M-top100.bin`。既有 Index 為 trained CPU IndexIVFPQ，d=96、ntotal=10M、nlist=65536、M=32、nbits=8、L2、residual PQ。資料與 Index 不應被覆寫。

### 1.2 Public DEEP Source

Yandex DEEP1B 提供十億個 96-dimensional FP32 image embeddings 及 10,000 個 public queries。本專案只下載最前 100M rows，不下載整份 1B。

- [Yandex dataset announcement](https://research.yandex.com/blog/benchmarks-for-billion-scale-similarity-search)
- [Benchmark dataset loader](https://raw.githubusercontent.com/harsha-simhadri/big-ann-benchmarks/main/benchmark/datasets.py)
- [Benchmark binary I/O](https://raw.githubusercontent.com/harsha-simhadri/big-ann-benchmarks/main/benchmark/dataset_io.py)
- Base: `https://storage.yandexcloud.net/yandex-research/ann-datasets/DEEP/base.1B.fbin`
- Queries: 同一 DEEP 目錄下的 `query.public.10K.fbin`。
- Official truth: `https://dl.fbaipublicfiles.com/billion-scale-ann-benchmarks/GT_{N}M/deep-{N}M`，N=10 或 100。

## 2. Data Formats & Layout

**Tasks:** P1, D01–D08；V08, G07, G11

所有 FP32 與整數欄位採 little endian。Vector ID 等於原始 row index（zero-based）。

| Artifact | Format | Size |
|---|---|---|
| Raw | Headerless row-major FP32 | 4Nd |
| fbin | uint32 count, uint32 dimension, FP32 rows | 8 + 4Nd |
| Packed | Headerless 4096-byte pages | 4096 × ceil(N / per_page) |
| Queries | fbin | 8 + 4nq d |
| Ground Truth | uint32 nq, uint32 k, 32-bit IDs[nq,k], FP32 distances[nq,k] | 8 + 8nq k |
| FAISS Index | Serialized CPU IndexIVFPQ | Approximately N × (PQ code bytes + 8) + model overhead |

`record=4*d`、`per_page=floor(4096/record)`。DEEP 每個 record 為 384 B，每頁十個 vectors 加 256 B zero padding；vector 不跨頁。距離採 Squared L2。詳見 [`data.h`](../data.h)、[`pages.h`](../pages.h)。

### 2.1 Shared Prefixes

六個規模共用一份 Packed File 及 Queries，各自使用符合 cardinality 的 Index 與 Ground Truth。所有 `FIRST=0`，`LEN` 如下。

| Dataset | LEN (bytes) | Packed GiB | Ground Truth | E11 VRAM observed |
|---|---:|---:|---|---|
| 10M | 4,096,000,000 | 3.815 | Official | Fit |
| 20M | 8,192,000,000 | 7.629 | CUDA | Fit |
| 30M | 12,288,000,000 | 11.444 | CUDA | OOM |
| 40M | 16,384,000,000 | 15.259 | CUDA | OOM |
| 50M | 20,480,000,000 | 19.073 | CUDA | OOM |
| 100M | 40,960,000,000 | 38.147 | Official | OOM |

容量結果限於實驗機器及設定，並非普遍的 GPU 上限。Export 的 `vram` 預期值與 E11 實際結果需分開：30M 的原始預期為 `auto`。

## 3. Generic Dataset Preparation

**Tasks:** P1 (`e717442`), V08, V12–V13

[`prepare_dataset.py`](../prepare_dataset.py) 支援 raw、fbin、generated input。需要 Python 3.11+；Exact Truth 使用 NumPy，Index Training/Serialization 使用 CPU FAISS，其序列化須與應用程式的 GPU FAISS 相容。

### 3.1 Correctness Fixture

```bash
python3 apps/vsearch/prepare_dataset.py fixture ./fixture
python3 apps/vsearch/prepare_dataset.py validate ./fixture --require-index
```

256 clustered base rows、d=16、4 queries、nlist=1、M=4、nbits=8、Squared L2，packed LEN=16384。Scored search 使用 `VSEARCH_NPROBE=1`、`VSEARCH_BATCH=1` 或 `2`、`VSEARCH_R=60`。FAISS 小樣本警告符合 fixture 設計；`--without-index` 僅供資料格式測試，不能直接 scored search。

### 3.2 Custom Prefixes

以下變數由資料擁有者提供，不是本次 DEEP100M 正式建置指令：

```bash
python3 apps/vsearch/prepare_dataset.py prepare ./dataset-prefixes \
  --base-format fbin --base "$BASE" --query-format fbin --queries "$QUERIES" \
  --dim "$DIM" --prefix 1000000 --prefix 10000000 --prefix 40000000 \
  --metric l2 --nlist "$NLIST" --m "$M" --nbits "$NBITS" \
  --train-size "$TRAIN_SIZE" --train-seed "$TRAIN_SEED" --k "$K" \
  --chunk 8192 --base-tile 8192 --query-tile 16
python3 apps/vsearch/prepare_dataset.py validate ./dataset-prefixes --require-index
```

`--share-packed` 要求較小 prefixes 結束於完整 page；`--shared-training` 於最大 prefix 訓練，再以 incremental add 建立獨立 checkpoints。預設各 prefix 獨立訓練。`--trained PATH` 可載入相容的空 trained index。Generated inputs 支援 uniform、Gaussian、clustered distributions，base/query seeds 獨立。

輸出目錄必須是新的；manifest 最後發布，包含 provenance、layout、training settings、sizes、SHA-256 與 prefix associations。CPU exact truth 以 FP64 直接累積 squared distances、依 distance/id 排序，選取後存 FP32。其工作量為 O(nq × N × d)，大型資料優先使用下一節的專用流程。

**Tests:** [`test_prepare_dataset.py`](../test_prepare_dataset.py)；Python/C++ packer byte equivalence 與 partial final page regression。

## 4. DEEP Scalability Preparation

**Tasks:** D01–D08, R01–R05；G06–G11

| Source | Responsibility |
|---|---|
| [`prepare_deep.py`](../prepare_deep.py) | Stage orchestration, budgets, packing, training, indexes, export |
| [`deep_io.py`](../deep_io.py) | Range download, integrity, atomic publication |
| [`deep_truth.py`](../deep_truth.py) | Official truth import, exact prefix state, validation |
| [`deep_exact.cu`](../deep_exact.cu) | CUDA exhaustive top-k |
| [`test_prepare_deep.py`](../test_prepare_deep.py) | Unit / integration fixtures |

### 4.1 Download & Packing

原始 fbin object 須為 384,000,000,008 B。先驗證 bytes 0–7 的 HTTP 206、Content-Range、總長度與 header，再取得 offsets 8–38,400,000,007，寫入新的 100M header，產出 38,400,000,008 B fbin。每個 range 驗證長度與 source validator。Packing 後逐一檢查 FP32 words 與 zero padding，發布 40,960,000,000 B packed file。

### 4.2 Queries & Official Ground Truth

共用 10,000 個 official public queries（3,840,008 B）。`--existing-queries` 以唯讀方式比對既有 query file 與官方 artifact 的長度及 SHA-256。

10M、100M 使用 official top-100 truth；驗證每個 query 的 IDs 唯一、合法、距離有限且有序，並對每份 truth 的 1M 個已提供 query/ID pairs 重新計算 FP64 squared L2。若原始距離採 Euclidean 表示，則平方轉換。比對容許值 rtol=2e-4、atol=2e-6。此檢查不證明未列入的 vectors 距離一定較遠，排名仍來自官方資料。

### 4.3 CUDA Exhaustive Ground Truth

20M、30M、40M、50M 透過單次循序掃描至 50M 產生四份 top-100 checkpoints，共計 500 billion query-vector distances，而非分別從頭掃描四次。

DB tile 預設 65,536 rows、query tile 128。每個 DB tile 載入 GPU 後處理所有 query tiles；CUDA block 將 1024 個距離以 `(FP32 distance bits, global ID)` 排序，GPU pairwise merge 取得 tile top-k，CPU 再與累積 top-k 合併。相同 FP32 距離以較小 ID 優先，非有限距離拒絕處理。

距離以 FP32 subtraction 與 round-to-nearest FMA 逐維累積。Exact 指完整搜尋範圍，不代表與 FP64 排名逐位相同，極接近的距離可能產生 cutoff substitutions。CUDA oracle fixture 必須先通過。

### 4.4 Shared IVF-PQ Model

| Parameter | Value |
|---|---:|
| Dimension | 96 |
| Coarse lists | 65,536 |
| PQ M / nbits | 32 / 8 |
| Metric / encoding | Squared L2 / residual |
| Training sample | 2,560,000 distinct rows from all 100M |
| Seed | 12345 |
| CPU threads | 8 |
| Sample payload | 983,040,000 B |

使用 CPU FAISS 與 flat coarse quantizer 訓練一次，依 ID 順序 incremental add，保存六份永久 index。Serialized indexes 不包含 runtime precomputed table。Validation 重開 CPU index，檢查 cardinality、IDs、coarse/PQ codebooks 與 trained model 的一致性。GPU-assisted training 未實作或量測。

## 5. Resource Budget & Recovery

**Tasks:** R01–R05；G02, G06–G10

以下為正式執行使用 10M rolling checkpoint interval 的規劃值（不是實測 peak）。舊版文件的 83.63 GiB disk / 9.51 GiB index host budget 為早期配置，不宜直接套用。

| Resource | Budget |
|---|---:|
| Additional disk peak | 87.01 GiB |
| Disk reserve | 12 GiB |
| Peak host stage | 13.27 GiB |
| Host reserve | 4 GiB |
| Training host budget | 8.49 GiB |
| CUDA explicit buffers | 60.55 MiB |
| CUDA allocation cap / headroom | 512 / 256 MiB |

`plan`、`preflight`、`--dry-run` 為唯讀規劃；實際 stage 在取得 lock 後再次檢查資源。預留空間不能視為已配置。所有 real stages 使用 `/tmp/sky-box-lock`，不得手動移除他人 lock；不寫 raw devices、不修改 kernel 或系統設定。

| Stage | Recovery behavior |
|---|---|
| Download | 64 MiB range journal，flush 後記錄 committed bytes；resume 重算 hash、確認 validator，截去未提交尾端。validator 改變則停止 |
| Pack / official import | 完成後 atomic publication，`data` + `receipt.json`；重跑驗證已完成 artifact；未完成 packing 從 fbin 重建 |
| Exact truth | `exact.npz` 保存 cursor 與每個 query 的 top-k keys，預設每 1M rows 及 prefix 邊界 checkpoint |
| Training | 完成的 empty trained model 為 checkpoint；訓練中斷且尚未發布 model 時須重訓 |
| Indexes | 從最近已驗證的 populated checkpoint 繼續；正式建置另使用 60/70/80/90M rolling checkpoints，完成 100M 後移除 rolling copies |

Supervisor 管理自身 process group，在可捕捉的 INT/TERM/HUP 後先清理 child 再釋放 lock；不可捕捉的終止仍可能殘留 lock 或 staging directory。保留已完成 receipts、journal 與 checkpoint，勿任意刪除或改寫。

## 6. Deployment & Validation

**Tasks:** G01–G11；source `a0a3871`

以下為已使用的 Linux workflow，供重建而非要求組員再次下載。需先與組員確認機器可用，且使用自己的工作目錄。CPU FAISS 1.16.1、NumPy 2.3.5、CUDA 13.4 為正式環境使用版本。

```bash
source "$HOME/vsearch-baseline/.venv/bin/activate"
export CUDA_HOME=/usr/local/cuda-13.4
export PATH="$CUDA_HOME/bin:$PATH"
src="$HOME/vsearch-baseline/datasets/deep-prep-tools"
prep="$src/apps/vsearch/prepare_deep.py"
worker="$src/deep_exact"
out="$HOME/vsearch-baseline/datasets/deep-scalability-v1"
queries="$(realpath "$HOME/deps/data/query.public.10K.fbin")"
```

| Gate | Stage | Result |
|---|---|---|
| G01 | Source / environment deployment | PASS |
| G02 | Plan & preflight | PASS after workspace permission correction |
| G03 | CUDA worker build | PASS |
| G04 | CUDA oracle fixture | PASS (tie-aware) |
| G05 | CUDA microbenchmark | PASS |
| G06 | 100M range download | PASS, resumed after interruption |
| G07 | Pack + official queries/truth | PASS |
| G08 | Intermediate exact truth | PASS |
| G09 | Shared model training | PASS |
| G10 | Six index snapshots | PASS |
| G11 | Validate + export | PASS |

### 6.1 Preflight and CUDA Gates (G02–G05)

```bash
python "$prep" plan --index-checkpoint-millions 10
python "$prep" preflight --index-checkpoint-millions 10
mkdir -p "$src/build-tmp"
TMPDIR="$src/build-tmp" nvcc -O3 -std=c++17 -arch=native --ftz=false \
  "$src/apps/vsearch/deep_exact.cu" -o "$worker"
python "$prep" cuda-check --cuda-worker "$worker"
python "$prep" cuda-benchmark --cuda-worker "$worker"
python "$prep" cuda-benchmark --cuda-worker "$worker" --cuda-profile
```

G04 測試 3572 rows、13 queries、d=96、k=100，最大 absolute distance difference 約 5.65e-5，包含 cutoff ties；非 FP64 exact-order equivalence。G05 microbenchmark 約 515M pairs/s，外推 500B pairs 約 16.18 min，非正式 G08 wall time。

### 6.2 Production Stages (G06–G11)

```bash
python "$prep" download --index-checkpoint-millions 10
python "$prep" pack --index-checkpoint-millions 10
python "$prep" official --existing-queries "$queries" --index-checkpoint-millions 10
python "$prep" exact --cuda-worker "$worker" --existing-queries "$queries" --index-checkpoint-millions 10
python "$prep" train --train-verbose --index-checkpoint-millions 10
python "$prep" indexes --through 10 --index-checkpoint-millions 10
python "$prep" indexes --index-checkpoint-millions 10
python "$prep" validate --existing-queries "$queries" --index-checkpoint-millions 10
python "$prep" export --index-checkpoint-millions 10
```

每個 stage 順序完成並確認成功才進到下一步；安全中斷後以相同參數重新執行。G09 記錄的 model publication 約 678.9 s；G10 cumulative encoding 約 57.68 min（非整段 wall time）。正式 G08 wall time 未保留，不以 G05 外推值冒充實測。

## 7. Dataset Usage & Team Handover

**Tasks:** G11, E11–E13；E16 pending team integration

已完成資料位於：

```text
/home/user/vsearch-baseline/datasets/deep-scalability-v1/
    base.fbin
    packed/data
    queries/data
    index-10000000/data
    ... index-{rows}/data
    truth-10000000/data
    ... truth-{rows}/data
    scalability.json
```

此為主要使用檔案示意，非完整目錄清單；各 published artifact 另有 receipts。所有 truth files 為 8,000,008 B；六份 index 大小分別為 425,788,596、825,788,596、1,225,788,596、1,625,788,596、2,025,788,596、4,025,788,596 B。整個資料工作區實際約 84 GiB（`du -h`）。

### 7.1 Use the Export

`scalability.json` 內各檔案使用相對於 JSON 所在目錄的路徑。以 DEEP100M entry 為例：

```json
{
  "name": "DEEP100M",
  "rows": 100000000,
  "dimension": 96,
  "packed": "packed/data",
  "index": "index-100000000/data",
  "queries": "queries/data",
  "truth": "truth-100000000/data",
  "first": 0,
  "length": 40960000000,
  "query_count": 10000,
  "vram": "oom"
}
```

完整 export 為六個 entries 的 JSON array。範例見 [`experiments/deep_scalability.example.json`](../experiments/deep_scalability.example.json)。

```bash
app="$HOME/vsearch-baseline/final/build/apps/vsearch/vsearch"
suite="$src/apps/vsearch/experiments/run_all.sh"
# Preview only; real runs require machine availability.
bash "$suite" scalability --dry-run --profile full --app "$app" --scale-datasets "$out/scalability.json"
OMP_NUM_THREADS=2 bash "$suite" scalability --profile quick --app "$app" --scale-datasets "$out/scalability.json"
OMP_NUM_THREADS=2 bash "$suite" scalability --profile full --max-runtime 7200 --app "$app" --scale-datasets "$out/scalability.json"
```

### 7.2 E16 Comparison Contract

組員應直接唯讀使用已完成資料，不需重訓或再次下載。DEEP100M 的 conventional reference 使用同一 index、queries、truth、FIRST=0、LEN=40960000000；正式 E13 參數 B=100、R=60、nprobe=128、depth=256、rings=1、chunk=1024、fixed=0、closed-loop。跨架構比較需另確認 SSD device、placement 與 I/O conditions。現有資料為 regular files，本階段未向 raw partitions 寫入任何資料；xmem 若需 raw placement，須由團隊協調與驗證相同 bytes。

G01–G11 與 E11–E13 已完成；E16 尚未完成團隊整合。DEEP100M 尚未做完整 Batch/I/O/QPS sweeps。保留原始 fbin 以供重建，勿刪除已發布 artifacts 或 receipts。

## References & Version Notes

本文件整合 `DATASET_PREPARATION.md`、`DEEP_SCALABILITY.md` 的建置規格，並納入後續 R/G 階段及 E11–E13 的執行紀錄。舊文件保留作為歷史 provenance，實際部署以 `a0a3871` checkout 與 validated export 為準。D01–D08、R01–R05 的逐項 commit mapping 尚未核對；G gates 為既有執行紀錄，不是此次重新執行的結果。
