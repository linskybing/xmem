# Baseline Implementation

## Task Traceability

本文件沿用原始開發與實驗計畫的 Task IDs，方便對照 Implementation、Validation、Experiments 與 Git Commits。章節重組不改變原有 Task 編號。詳見 `/apps/vsearch/docs/archive` 內之文件。

| Prefix | Task IDs | Scope |
|---|---|---|
| P | P0–P4 | Core Implementation Phases |
| V | V01–V13 | Implementation Validation |
| E | E01–E17 | Performance & Comparison Experiments |
| D | D01–D08 | Large-scale Dataset Preparation Development |
| R | R01–R05 | Dataset Preparation Review & Hardening |
| G | G01–G11 | Dataset Preparation Deployment & Validation |

以下對照依功能關聯整理；Related Tasks 不代表該章首次實作或獨立完成該任務。V01–V13、E01–E13、E17 與 G01–G11 已完成；E14–E16 為待團隊整合的 Profiling / Comparison Tasks。Automation 為開發階段名稱，非另行新增的 Task ID。

| Section | Implementation Tasks | Validation / Deployment Tasks | Related Experiments |
|---|---|---|---|
| 1 | Original baseline | V01–V03, V09 | E01 |
| 2 | P0；related P2, P4 | V07–V08, V10–V13 | E11–E12 |
| 3 | P1, D01–D08, R01–R05 | V08, V12–V13, G01–G11 | E11–E13 |
| 4 | P2；related P0, P3, P4 | V04–V06, V10–V13 | E01–E09, E12–E13；E14–E15 pending |
| 5 | P3；related P0, P1, P4 | V01–V13 | E12 |
| 6 | P4；related P0–P3 | V04–V08, V10–V13 | E08–E11 |
| 7 | Automation (`5bf5eea`) | V12–V13 | E01–E13、E17；E14–E16 pending |
| 8 | P0–P4, D01–D08, R01–R05 | V01–V13, G01–G11 | E01–E13、E17；E14–E16 pending |
| 9 | All implementation phases | V01–V13, G01–G11 | E01–E17 (see status above) |

詳細驗證與效能數據見 `EXPERIMENTS.md`，Dataset Tasks 與部署紀錄見 `DATASET.md`。D / R Tasks 與個別 Commit 的精確對應尚待核對原始 Checklist，因此本文件僅標註其 Commit Group，不推定單一 Task 的 Commit 歸屬。

## 1. Original Architecture

**Implementation:** Original baseline (pre-P0)  
**Validation Tasks:** V01–V03, V09  
**Related Experiments:** E01

**Reference commit:** `bb1880141775e4cce390abf9bc87fed4471a0cde`

本專案以既有的 Vector Search Application（`apps/vsearch/`）為基礎，評估 Full-VRAM 與 CPU-mediated SSD Baselines，並新增跨 Batch Pipeline、Correctness Diagnostics 與實驗工具。本章說明原始設計，後續章節再區分新增功能。

### 1.1 Vector Search Overview

原始程式採用 FAISS GPU IVF-PQ ANN Search 與 FP32 Exact Reranking 的兩階段架構。各 Reader Backends 共用搜尋、Page Planning、Reranking 與 Recall 流程，主要差異為原始 Vector Payload 的存取方式。

```text
FAISS Search (GPU) → Candidate IDs (D2H)
    → Page Planning (CPU) → Reader → Vector Payload (VRAM)
    → Exact Reranking (GPU) → Top-10 Results (D2H) → Recall (CPU)
```

FAISS 為每個 Query 產生 R 個 Candidates；Reranking 重新計算這些 Candidates 的 Squared L2 Distance，而非對完整 Dataset 進行 Exhaustive Search。原始版本逐 Batch 執行，沒有跨 Batch Pipeline。

**Source:** [`vsearch.cu`](../vsearch.cu) — `run()`, `rerank()`, `make_reader()`；[`reader.h`](../reader.h) — `reader`。

### 1.2 Program Initialization

`main()` 透過 `xmem::guarded()` 呼叫 `run()`。一般 Scored Search 的初始化順序如下：

1. 解析 `ARM FIRST LEN` 與 Environment Variables。使用 `VSEARCH_FILE` 或 `XMEM_PART` 指定 Storage，檢查 Byte Range 與 4 KiB Alignment。
2. 初始化 GPU 0 Primary CUDA Context，讀取 CPU FAISS Index，取得 `d` 與 `ntotal`。
3. 載入 Queries 與 Ground Truth，驗證 Dimension、Query Count、Batch Divisibility 與 Top-K 數量。
4. 將 Index Clone 至 GPU、設定 `nprobe`、釋放 CPU Index，並將 Queries 複製至 VRAM。
5. 配置 Working Buffers，最後由 `make_reader()` 建立 Reader。

令 B 為 Batch Size、R 為每個 Query 的 Candidate Count、K = 10。最大 Candidate Capacity 為 `B × R`，且 `B × R × 4096 ≤ 1 GiB`。此限制針對 Batch Capacity，而非 Dataset Size。

| Device Buffer | Elements | Purpose |
|---|---:|---|
| `d_q` | Query Count × d | FP32 Queries |
| `d_cand`, `d_dist` | B × R（各自） | Candidate IDs、Approximate Distances |
| `d_page`, `d_off` | B × R（各自） | Page IDs、Vector Byte Offsets |
| `d_top`, `d_top_d` | B × K（各自） | Top-K IDs、Exact Distances |

Reader 在上述 GPU Allocations 完成後才建立，因此 Full-VRAM Dataset 可用容量並不等於 GPU 實體記憶體容量。

**Source:** [`vsearch.cu`](../vsearch.cu) — `main()`, `run()`, `make_reader()`。

### 1.3 FAISS Search & Candidate Generation

主迴圈使用 `qb = k % (queries.n / b)` 循環選取 Query Block，其中 `k` 包含 Warm-up，`b` 為 Batch Size。正式測量不會重設 Query Block Index。

`VSEARCH_QPS=0` 為 Closed-loop；大於零則以固定 Arrival Timestamp 模擬 Open-loop。相鄰 Batch 的預定間隔為 `1000 × B / QPS` ms，沒有獨立的 Request Producer 或 Queue。

```cpp
const double arrival = k >= warm && qps > 0
    ? t0 + double(k - warm) * b * 1e3 / qps : now_ms();
while (now_ms() < arrival) std::this_thread::yield();
const double t_start = now_ms();

index->search(int64_t(b), d_q.ptr + qb * b * l.dim,
              int64_t(r), d_dist.ptr, d_cand.ptr);
check_rt(cudaDeviceSynchronize(), "search");
```

例如 B=100、R=60 時，FAISS 輸出 6,000 個 INT64 Candidate IDs（48,000 B）與 6,000 個 FP32 Distances（24,000 B）。後續只將 Candidate IDs 傳回 CPU，Approximate Distances 不參與 Exact Reranking。

`cudaDeviceSynchronize()` 確保 FAISS 完成並建立 Search 計時邊界；此 Device-wide Barrier 也是後續 Pipeline 的同步限制。

**Source:** [`vsearch.cu`](../vsearch.cu) — `run()`。

### 1.4 Page Planning & Data Layout

#### Packed Dataset Layout

原始 FP32 Vectors 依 ID 順序儲存在 4096-byte Pages 中，每個 Vector 不跨 Page Boundary。`layout` 定義以下計算：

```text
record   = 4 × d
per_page = floor(4096 / record)
page_of(id) = floor(id / per_page)
offset(id)  = page_of(id) × 4096 + (id % per_page) × record
packed_size = ceil(N / per_page) × 4096
```

DEEP 的 d=96，因此每個 Vector 為 384 B，每個完整 Page 包含 10 個 Vectors 與 256 B Padding（占 Page 的 6.25%）。此設計簡化 Direct I/O 與 Vector Addressing，也允許 Page-aligned Prefix 共用 Packed File。

#### Page Plan and Deduplication

Candidate IDs 由 GPU 複製至 Host 後，`make_plan()` 略過 `-1`、拒絕其他非法 ID，並對整個 Batch 的 Vector IDs 與 Page IDs 排序、去重。原始 Candidate Array 的順序與長度維持不變。

| Field | Purpose |
|---|---|
| `p.order` | 排序後的 (Candidate ID, Original Position) |
| `p.id` | Distinct Vector IDs |
| `p.page` | Distinct Page IDs |
| `p.slot` | 每個 Distinct Vector 對應的 Page Slot |
| `p.rank` | 原始 Candidate Position 對應的 Distinct Vector Index |

例如：

```text
Candidates = [23, 12, 21, 23, 38, 12]
p.id       = [12, 21, 23, 38]
p.page     = [1, 2, 3]
p.slot     = [0, 1, 1, 2]
p.rank     = [2, 0, 1, 2, 3, 0]
```

六個 Candidate Positions 只需四個 Distinct Vectors、三次 Page Reads。去重只限目前 Batch，原始 SSD Reader 沒有跨 Batch Vector Cache。

#### Reader-specific Offsets

`offsets()` 依 Reader Placement 計算每個 Candidate 的 Device Byte Offset：

| Placement | Offset Formula | ID 23 in Example |
|---|---|---:|
| `packed` | `page_of(id) × PAGE + within_page` | 9,344 B |
| `pages` | `page_slot × PAGE + within_page` | 5,248 B |
| `records` | `distinct_vector_index × record` | 768 B |

其中 `within_page = (id % per_page) × record`。三種 Offset 均指向相同原始 Vector，但位於不同 GPU Memory Layout。

`run()` 呼叫 `offsets(p, l, rd->where(), off)`，將 `p.page` 與 `off` 複製至 `d_page`、`d_off`，再執行 Device-wide Synchronization，確保 Reader 與 Reranking 可以使用 Metadata。

**Source:** [`data.h`](../data.h) — `layout`, `page_of()`, `offset()`, `pages()`, `repack()`；[`pages.h`](../pages.h) — `plan`, `make_plan()`, `place`, `in_slots()`, `offsets()`；[`vsearch.cu`](../vsearch.cu) — `run()`。

### 1.5 Reader Interface

原始 Reader Interface 將 Storage-specific Data Movement 與 Search Algorithm 分離。

```cpp
struct reader {
    virtual ~reader() = default;
    virtual place where() const { return place::pages; }
    virtual void read(const plan& p, const uint64_t* dev_page) = 0;
    virtual const char* base() const = 0;
    uint64_t drive_bytes = 0, host_bytes = 0;
};
```

`where()` 回報 Placement，`base()` 提供 Device Base Address，`read()` 必須在返回前使所需 Vector Payload 對後續 Kernels 可見。兩個 Byte Counters 記錄最近一次 Read 的 Logical Payload。

| ARM | Reader | Data Path |
|---|---|---|
| `vram` | `vram_reader` | Full Dataset in VRAM |
| `uring` | `uring_reader` | io_uring → Host → GPU |
| `cpuq` | `cpuq_reader` | CPU-issued NVMe → Host → GPU |
| `gpu` | `gpu_reader` | GPU-issued NVMe P2P |
| `arb` | `arb_reader` | Host Requests → Arbiter P2P |
| `arbz` | `arb_reader` | GPU Requests → Zero-SM Channel |
| `skip` | `skip_reader` | 跳過 Read，僅供診斷，不計 Recall |

主程式透過 `make_reader()` 選擇 Backend。本專案主要使用 `vram` 與 `uring`。Reranking 統一以 `base + off[at]` 定位 Vector，不需要了解其資料來源。

原始 `read()` 對 Caller 為同步操作，且 SSD Reader 使用單一組 Staging 與 Device Destination；跨 Batch 執行必須避免上一個 Batch 尚未完成時覆寫資料。

**Source:** [`reader.h`](../reader.h) — `reader`；[`vsearch.cu`](../vsearch.cu) — `make_reader()`, `run()`, `rerank()`。

### 1.6 Full-VRAM Baseline

`make_reader()` 以 `l.pages(ntotal) * PAGE` 建立 `vram_reader`，在 Constructor 的 `all_(bytes)` 中配置完整 Packed Dataset，包含 Padding，但不包含 `LEN` 中超出 Index Cardinality 的資料。

```text
SSD → pread(O_DIRECT) → 64 MiB Aligned Host Buffer
    → cudaMemcpy(H2D) → Full Packed Dataset in VRAM
```

Preloading 以唯讀方式逐 Chunk 讀取第一個 Storage Source。Host Buffer 使用 `aligned_alloc()`，未明確註冊為 CUDA Pinned Memory；原始版本沒有 Asynchronous Preloading Pipeline。

```cpp
place where() const override { return place::packed; }
void read(const plan&, const uint64_t*) override {}
const char* base() const override { return all_.ptr; }
```

正式搜尋期間不需再讀取 SSD Payload，但仍保留 CPU Page Planning、Metadata Transfer 與 Result Collection。Preloading 不計入正式 Throughput Window。

GPU Memory Requirement 包含 FAISS Index、Queries、Working Buffers、完整 Packed Dataset 與 Runtime Overhead。完整資料配置失敗時直接回報錯誤，不會自動切換 SSD Mode。

| Dataset | Packed Size (GiB) |
|---|---:|
| DEEP10M | 3.815 |
| DEEP20M | 7.629 |
| DEEP30M | 11.444 |
| DEEP40M | 15.259 |
| DEEP50M | 19.073 |
| DEEP100M | 38.147 |

**Source:** [`read_vram.h`](../read_vram.h) — `vram_reader`, `all_`；[`vsearch.cu`](../vsearch.cu) — `make_reader()`, `run()`；[`arbiter/cuda_raii.h`](../../../arbiter/cuda_raii.h) — `RtDeviceMem`, `FdGuard`。

### 1.7 CPU-mediated SSD Baseline

`uring_reader` 根據每個 Batch 的 Page Plan，使用 Linux io_uring Direct I/O 取得 Vector Payload：

```text
NVMe SSD → Pinned Host Page Buffer → CUDA H2D → Batch VRAM
```

CPU 負責 Submission、Completion Handling 與必要的 Record Gathering。與 Full-VRAM 不同，Reader 不需配置完整 Dataset，但 FAISS GPU Index 仍須駐留 VRAM。

#### Reader Initialization

`uring_reader` 建立 `host_staging`，以 `O_RDONLY | O_DIRECT` 開啟資料來源（Block Device 額外使用 `O_EXCL`），並將 File Descriptors 註冊至各 Ring。原始參數如下：

| Environment Variable | Default | Purpose |
|---|---:|---|
| `VSEARCH_DEPTH` | 256 | Outstanding Reads per Ring |
| `VSEARCH_RINGS` | 1 | Ring Count |
| `VSEARCH_CHUNK` | 1024 | Pages per Staged Copy |
| `VSEARCH_IOPOLL` | 0 | I/O Polling |
| `VSEARCH_SQPOLL` | 0 | Submission Queue Polling |
| `VSEARCH_FIXED` | 1 | Request Fixed Buffer Registration |
| `VSEARCH_COPY` | pages | Pages / Records Placement |

Ring 透過 `io_uring_queue_init_params()` 與 `io_uring_register_files()` 初始化。若要求 Fixed Buffer，則嘗試 `io_uring_register_buffers()`；遇到 `-ENOMEM` 時回退至 Plain Reads。此 Fallback 不會取消 `O_DIRECT` 或 CUDA Host Registration，Fixed File Registration 亦仍然使用。

#### Submission and Completion

`read()` 呼叫 `st_.begin(p)`，再由 `slice()` 依 Queue Depth 提交 4 KiB Reads。

```cpp
// Plain-read path (fixed mode uses io_uring_prep_read_fixed); first_[d]: drive d's
// offset (FIRST on every drive, or VSEARCH_FIRSTS when the copies sit at different offsets)
io_uring_prep_read(e, int(d), st_.host() + next * PAGE,
                   PAGE, first_[d] + p.page[next] * PAGE);
e->flags |= IOSQE_FIXED_FILE;
io_uring_sqe_set_data64(e, next);
```

`next` 為 Compact Page Slot，`p.page[next]` 為原始 Storage Page ID。若使用多個完整 Dataset Replicas，`drive_of()` 以 `page_id % drive_count` 選擇來源。

`io_uring_submit_and_wait()` 提交並等待 Completion，`io_uring_peek_batch_cqe()` 批次取出 CQEs。每個 Completion 必須回傳完整 `PAGE` Bytes，並透過保存的 Slot Index 呼叫 `st_.landed()`；Read Failure 或 Short Read 會拋出 Exception。

#### Multiple Rings and Completion Boundary

多 Ring 模式使用 Persistent `worker_pool`，以 `share()` 將同一 Batch 分割成不重疊的 Page Slot Ranges。`gen_`、`pending_`、Condition Variables 管理 Dispatch 與 Completion，Worker Exceptions 由 Caller 重新拋出。

```cpp
host_bytes = st_.finish();
drive_bytes = n * PAGE;
```

`finish()` 等待 Staged H2D Copies 完成，所以即使內部有 Asynchronous I/O 與 Multi-ring Concurrency，`read()` 對主程式仍為同步 Completion Boundary。

**Source:** [`read_uring.h`](../read_uring.h) — `uring_reader`, `ring`, `read()`, `slice()`, `worker_pool`；[`host_staging.h`](../host_staging.h) — `host_staging`；[`pages.h`](../pages.h) — `share()`, `drive_of()`。

### 1.8 Pages vs. Records Copy

原始 `uring` 已支援兩種 Copy Modes，皆讀取完整 4 KiB Pages，差異在於 H2D Payload：

| Mode | Data Path | Trade-off |
|---|---|---|
| Pages | Host Pages → GPU Page Slots | CPU 處理較少，但傳輸完整 Pages |
| Records | Host Pages → CPU Gather → Host Records → GPU Records | 減少 H2D 與 Device Buffer，但增加 Host Buffer 與 CPU Copy |

`host_staging::begin()` 初始化 Chunk Completion State，`landed()` 在某 Chunk 的所有 Pages 到達時觸發 Pages Copy 或 Records Gathering and Copy，`finish()` 等待所有 Copies 完成。因此原始版本已具備 **Intra-batch I/O–H2D Overlap** 的機制。

令 P 為 Distinct Pages、U 為 Distinct Vectors、S = 4d 為 Record Bytes：

| Logical Payload | Pages | Records |
|---|---:|---:|
| SSD Reads | P × 4096 | P × 4096 |
| H2D | P × 4096 | U × S |
| Reported Host Bytes | 2 × P × 4096 | P × 4096 + 3 × U × S |

Records 的三倍 Record Bytes 分別為 CPU Gather Read、Gather Write、H2D Read。這些是程式的 Logical Payload Accounting，不是硬體量測的 DRAM 或 PCIe Traffic。

沿用 Section 1.4 的範例（P=3、U=4、S=384），兩種 Mode 皆讀取 12,288 B；Records 將 H2D 從 12,288 B 降至 1,536 B（−87.5%），Host Bytes 從 24,576 B 降至 16,896 B（−31.25%）。實際 Throughput 仍受 SSD、Gathering 與其他 Stages 影響。

Pages / Records 與 Chunk-based Staging 均非本專案新增功能；本專案在其基礎上新增 Inter-batch Pipeline，形成 V0 Pages、V0 Records、V1 Pages、V1 Records 四種 SSD Configurations。

**Source:** [`host_staging.h`](../host_staging.h) — `begin()`, `landed()`, `finish()`；[`pages.h`](../pages.h) — `in_slots()`, `offsets()`, `chunk_firsts()`；[`read_uring.h`](../read_uring.h) — `read()`, `slice()`。

### 1.9 Exact Reranking

`rerank()` 使用一個 CUDA Block 處理一個 Query。Block Size 為 `min(256, ceil(R / 32) × 32)`，Dynamic Shared Memory 為 `13 × R` B（每個 Candidate 的 INT64 ID、FP32 Distance、UINT8 Selection Flag）。B=100、R=60 時為 100 Blocks、64 Threads/Block、780 B Shared Memory/Block。

Threads 以 Strided Loop 處理 Candidates，透過 Reader Base 與 Offset 取得原始 Vector：

```cpp
const float* v = reinterpret_cast<const float*>(base + off[at]);
// For a valid candidate:
float s = 0;
for (unsigned k = 0; k < dim; k++) {
    const float t = v[k] - x[k];
    s += t * t;
}
```

Missing Candidates 的距離設為 Infinity，且不存取 Vector Payload。`__syncthreads()` 後，Thread 0 重複掃描尚未選取的 Candidate Positions，依 `(distance, id)` 選出 Top-10。每個 Query 的計算量為 O(R × d) 加上 O(K × R) Selection Work；不額外去除重複 Result IDs。

Top-K IDs 與 Distances 透過 Blocking D2H Copy 傳回 CPU，由 `recall_at()` 計算 ID Recall 與 Tie-aware Recall（預設 `VSEARCH_TOL=1e-5`）。前者以 Ground Truth Top-K ID Membership 評估，後者亦考慮接近 Ground Truth 第 K 名距離的結果。

後續 Pipeline 保留原始 Reranking Algorithm 與 Recall Definition，使 Data Access Architecture 成為主要比較變因。

**Source:** [`vsearch.cu`](../vsearch.cu) — `rerank()`, `run()`；[`recall.h`](../recall.h) — `recall_at()`。

### 1.10 Sequential Execution & Original Bottlenecks

原始 Batch Loop 的各 Stage 依序完成：

```text
Batch 0: [Search][Plan][Read][Rerank]
Batch 1:                             [Search][Plan][Read][Rerank]
```

| Stage | Completion Boundary | Timing Field |
|---|---|---|
| Search | FAISS + `cudaDeviceSynchronize()` | `search_ms` |
| Planning | Candidate D2H、CPU Plan、Metadata H2D + Device Sync | `pages_ms` |
| Read | `read()` 返回，Payload 可見 | `read_ms` |
| Rerank | Kernel + Top-K D2H | `rerank_ms` |

`now_ms()` 使用 Host Steady Clock。V0 的 `total_ms = t4 - t_start` 為 Batch Service Time；`latency_ms = t4 - arrival` 包含 Start Delay。正式 QPS 為 `B × measured_batches / measurement_seconds`，排除初始化、Preloading、Warm-up 與最後的 Byte Check，但包含測量區間內的 Arrival Waiting、Recall 與 Logging Overheads。個別 Batch Stage Timings 與 Latency 不含其後的 Recall Evaluation。

原始 `check()` 於測量結束後最多檢查最後一個 Batch 的八個有效 Candidate Positions，使用 GPU D2H、`pread(O_DIRECT)` 與 `memcmp()` 比對資料。`check_bad=0` 不代表全量驗證或不同 Modes 的結果完全一致。

**Pipeline Motivation.** 原始 Reader 已具有 Outstanding I/O、Multi-ring Workers 與 Chunk-based Staging，但主迴圈仍需等待目前 Batch 完成後才能開始下一個 Batch。新增 Pipeline 的目標是讓下一個 Batch 的 Search / Planning 與目前 Batch 的 Read 重疊，而非重新實作原有 Intra-batch Optimization。

簡化的 Steady-state Model（忽略 Scheduling Overheads）：

```text
T_compute = T_search + T_plan + T_rerank
T_io = T_read
T_sequential ≈ T_compute + T_io
T_pipeline_ideal ≈ max(T_compute, T_io)
Speedup_ideal ≈ (T_compute + T_io) / max(T_compute, T_io)
```

此模型僅說明潛在效益，不代表實測 Overlap 或保證達到的 Speedup。實際結果受 FAISS Synchronization、Resource Contention、Slot Availability 與 Startup/Drain 影響；增加 Concurrency 也可能提高 Low-load Latency。

**Source:** [`vsearch.cu`](../vsearch.cu) — `run()`, `now_ms()`, `check()`, `rerank()`；[`reader.h`](../reader.h) — Reader Contract；[`read_uring.h`](../read_uring.h) — `read()`；[`host_staging.h`](../host_staging.h) — Chunk Staging。

## 2. Diagnostics & Correctness Infrastructure

**Implementation Tasks:** P0 (related P2, P4)  
**Validation Tasks:** V07–V08, V10–V13  
**Related Experiments:** E11–E12

**Implementation checkpoint:** `b6986e6` (P0) — `vsearch: add opt-in correctness and allocation diagnostics`

### 2.1 Motivation & Original Limitations

原始 Aggregate Recall 無法確認不同 Modes 的完整搜尋結果相同，且 Legacy Byte Check 僅抽查最後一個 Batch。P0 在保留原始搜尋與排程的前提下，補充三類驗證與診斷：

- Data Integrity：驗證 GPU Vector Payload 與原始 Dataset 一致。
- Execution Equivalence：比較完整 Candidate、Top-K 與 Distance Results；Search Quality 仍由既有 Recall 衡量。
- Allocation Diagnostics：辨識完整 Dataset OOM 與其他 Allocation Failures。

這些機制提供後續 Pipeline Buffer Ownership、Synchronization 與 Result Ordering 的驗證基礎。

### 2.2 Full-vector Allocation Diagnostics

**Task References:** E11

新增 `allocation_diagnostics.h`，在不同配置階段補充 Allocation Role、已知的 `requested_bytes`、可取得的 `vram_available_bytes` / `vram_total_bytes` 與原始 Exception。FAISS Internal Request Size 未知時不推測；GPU Memory Figures 僅於查詢成功時提供。

E11 的 Expected Full-vector OOM 必須同時具有非零 Exit Status、以下 Allocation Role，以及原始 CUDA OOM Error：

```text
vram_reader::all_ full-vector database allocation
```

例如 DEEP100M 的 Requested Bytes 為 40,960,000,000，失敗時 CUDA 回報 Available Bytes 為 6,513,950,720、Total Bytes 為 12,533,956,608。此診斷確認失敗來自完整 Packed Dataset Allocation，而不是 Index Loading 或其他 Working Buffers。診斷不改變容量要求，也不提供自動 Fallback。

**Source:** [`allocation_diagnostics.h`](../allocation_diagnostics.h)；[`read_vram.h`](../read_vram.h) — `vram_reader::all_`；[`vsearch.cu`](../vsearch.cu) — FAISS / Working Buffer Diagnostics；[`read_uring.h`](../read_uring.h) — Buffer Registration Diagnostics。

### 2.3 Sampled & Exhaustive Byte Verification

**Task References:** P0, P2, P4; V10, V12–V13, E12

`VSEARCH_VERIFY` 控制 Verification Scope：

| Setting | Behavior |
|---|---|
| Unset / Empty | 原始 Legacy Final-batch Check |
| `sampled` | 最後一個 Batch，最多八個有效 Candidate Comparisons，提供明確統計 |
| `exhaustive` | 所有 Batches（含 Warm-up）的所有有效 Candidate Occurrences |

Actual Address 使用真正的 Reader Device Base 與 Rerank Offset；Expected Address 依原始 Candidate ID 獨立計算：

```text
Actual:   Device Base + Candidate Offset → D2H
Expected: FIRST + layout.offset(Vector ID) → Direct Page Read
Compare:  memcmp(record_size bytes)
```

Packed Placement 從第一個來源讀取 Reference；Pages / Records 遵循 `drive_of()`。Missing ID `-1` 不執行 Payload Comparison；Exhaustive Mode 會檢查重複出現的有效 Candidate Positions，而非只檢查 Distinct IDs。

Explicit Diagnostics 分別回報 Attempted、Valid、Compared、Failed/Short Reads、Mismatches 與 Invalid；沒有成功比較、Skipped 或 Failed 不視為通過。P2 延伸至 Slot-specific Destination，P4 再強化 Verification Bounds。

**Source:** [`vsearch.cu`](../vsearch.cu) — `check()` 與 Verification Integration；[`diagnostics.h`](../diagnostics.h)；[`data.h`](../data.h) — `layout`；[`pages.h`](../pages.h) — `drive_of()`。

### 2.4 Structured Result Dump

**Task References:** P0, P4; V07

透過 `VSEARCH_RESULT_DUMP=/path/to/results.tsv` 啟用獨立的 `vsearch-results-v1` TSV，不改變原本 Benchmark TSV。內容包括 Format Metadata、Logical Batch / Query IDs、Warm-up / Measured Phase、Ordered Candidate IDs、Top-K IDs、FP32 Distance Bit Patterns、Per-query Recall 與 Completion Marker。

以原始 FP32 Bits 保存 Distance，避免 Decimal Formatting 遺失資訊，也保留 Signed Zero、Infinity Sign 與 NaN Payload。

P4（`a43a14e`）新增 Atomic Publication：目的路徑必須尚未存在，成功完成寫入及相關檢查後才以 Hard Link 發布；失敗不發布最終 TSV，程序中斷可能留下 `.partial` Directory。此強化並非 P0 初始行為。

**Source:** [`diagnostics.h`](../diagnostics.h) — Result Writer；[`vsearch.cu`](../vsearch.cu) — Batch Result Capture；[`compare_results.py`](../compare_results.py) — Format Parser。

### 2.5 Cross-mode Result Comparison

**Task References:** P0; V08, V11–V13, E12

`compare_results.py` 先驗證 Format Version、Result Shape、完整 Batch/Query Sequence、Completion Marker 與是否有重複、缺漏或多餘 Records，再比較 Ordered Candidate IDs、Top-K IDs、Missing Positions、FP32 Distance Words 與 Recall。

```bash
python3 apps/vsearch/compare_results.py reference.tsv target.tsv
```

預設採 Exact Comparison。可選的 `--atol` / `--rtol` 使用 `math.isclose()` 比較有限 Distance Values，未指定的另一項為零；非有限值仍要求相同 Bits，ID、Missing Mask 與 Recall 不放寬。Exit Codes：0 = Pass，1 = Comparison Failure，2 = CLI Usage Error。

可容納完整 Dataset 時，以 Full-VRAM 為 Reference；否則使用 V0 Pages。後者只能驗證 Execution Equivalence，仍需 Byte Verification 與 Ground Truth Recall 作為互補證據。

**Source:** [`compare_results.py`](../compare_results.py)；[`diagnostics.h`](../diagnostics.h)。

### 2.6 Backward Compatibility

P0 保留 V0 Search Order、Reader Interface、Reranking、Recall Definition、原始 Stage Timing 與 Benchmark TSV Schema。Explicit Verification 與 Result Dump 均為 Opt-in，正式 Performance Runs 不啟用：

```bash
unset VSEARCH_VERIFY VSEARCH_RESULT_DUMP
```

Legacy Final-batch Check 仍在測量結束後執行。Dump 與 Exhaustive Verification 即使位於個別 Stage Timing 之外，仍可能影響 Wall-clock Throughput 與 Arrival Scheduling，因此 Correctness Runs 與 Performance Runs 分開執行。

### 2.7 Validation Results

**Task References:** V07–V08, V10–V13, E12

| Test | Result |
|---|---|
| P0 Comparator Unit Tests | `test_compare_results.py`：11 Tests Passed |
| C++ Serialization Smoke Test | Signed Zero、Infinity、NaN Payload 保存通過；測試程式為 Repository 外的暫存檔 |
| V10–V11 DEEP10M Five-mode Validation | 每個 Mode 8 次 Sampled Comparisons，四種 SSD Modes 對 Full-VRAM Exact Comparison 全部通過（每次 1,200 Query Executions，含 Warm-up） |
| V12–V13 Fixture / Pipeline Stress | 77 Jobs 全部符合 Acceptance Criteria，包含 Preparation、Search、Exact Comparison 與 Expected Rejections |
| E12 DEEP10M–100M | 26 Sampled Search Runs、208 Candidate Comparisons、20 Cross-mode Exact Comparisons 全部通過；無 Byte Mismatch、Failed/Short Read；Maximum Finite Distance Difference = 0 |

P0 的 Unit Test 指令：

```bash
python -m unittest discover -s apps/vsearch -p test_compare_results.py -v
```

E12 在 10M、20M 使用 Full-VRAM Reference，30M 以上使用 V0 Pages。以上結果支持已測試 Workloads 的正確性，不代表所有輸入與硬體環境都不存在錯誤。詳細測試程式與 Failure Handling 於 Section 5 說明，完整實驗紀錄另見 `EXPERIMENTS.md`。

### 2.8 Implementation Summary

| Source File | Contribution |
|---|---|
| [`allocation_diagnostics.h`](../allocation_diagnostics.h) | Allocation Context 與 Memory Diagnostics |
| [`diagnostics.h`](../diagnostics.h) | Verification Diagnostics 與 Result Dump |
| [`compare_results.py`](../compare_results.py) | Cross-mode Comparator |
| [`test_compare_results.py`](../test_compare_results.py) | Comparator Unit Tests |
| [`vsearch.cu`](../vsearch.cu), [`read_vram.h`](../read_vram.h), [`read_uring.h`](../read_uring.h) | Runtime Integration |

P0（`b6986e6`）建立診斷基礎；P2（`530f18f`）整合 Pipeline；P3（`d0584fd`）擴充測試；P4（`a43a14e`）強化 Bounds 與 Atomic Publication。P0 的目標是可驗證性，而非直接提高 Throughput。

## 3. Dataset Preparation Infrastructure

**Implementation Tasks:** P1, D01–D08, R01–R05  
**Validation / Deployment Tasks:** V08, V12–V13, G01–G11  
**Related Experiments:** E11–E13

**Implementation checkpoints:** `e717442`, `a7016d0` – `a0a3871`

原始 Vector Search Application 需要外部提供 Packed Dataset、FAISS Index、Queries 與 Ground Truth，但未提供完整且可重現的 Dataset Preparation Workflow。

因此，本專案先建立通用 Dataset Preparation Tool，再針對大規模 DEEP Dataset 擴充下載、Ground Truth Generation、Index Construction 與 Checkpoint Recovery。

### 3.1 Generic Dataset Preparation (P1)

**Task References:** P1; V08

**Commit:** `e717442`

P1 新增 `prepare_dataset.py`，提供符合原始 Vector Search Application 資料格式的通用 Dataset Preparation Tool。

主要功能包括：

- 支援 Headerless FP32、fbin 與 Generated Dataset。
- 以 Chunk-based Processing 將原始 Vectors 轉換為 4 KiB Packed Format。
- 建立 Queries 與 CPU-based Exact Squared L2 Ground Truth。
- 訓練或載入相容的 CPU FAISS IVF-PQ Index。
- 建立多種 Dataset Prefixes。
- 產生包含資料來源、參數、檔案大小與 SHA-256 的 Manifest。
- 驗證 Dataset Layout、Index Metadata、Ground Truth 與 Artifact Consistency。

所有 Index 與 Ground Truth 均以準備完成的 Packed Dataset Snapshot 為資料來源，以降低不同 Artifact 使用不一致資料的風險。

**Source Files**

- [`prepare_dataset.py`](../prepare_dataset.py)
- [`test_prepare_dataset.py`](../test_prepare_dataset.py)

### 3.2 Shared Dataset Prefixes

**Task References:** P1, D01–D08 (group)

為了避免不同 Dataset Sizes 重複儲存相同的 Vector Payload，P1 支援 `--share-packed`，讓不同規模的 Dataset 共用最大規模的 Packed File。

另外，`--shared-training` 使用最大 Prefix 的資料進行 FAISS Training，並透過 Incremental Index Construction 建立各個 Prefix 對應的 Index Checkpoints。

```text
Shared Packed Dataset
    |
    +-- Prefix A --> Index A + Ground Truth A
    +-- Prefix B --> Index B + Ground Truth B
    +-- Prefix C --> Index C + Ground Truth C
```

Shared Packed File 並不代表共用完整 FAISS Index。每個 Dataset Size 仍需具有對應 Cardinality 的 Index 與 Ground Truth。

此設計延伸至後續 DEEP Scalability Dataset，使不同規模的實驗可以使用一致的資料來源、Vector Ordering 與 IVF-PQ Training Configuration。

### 3.3 Correctness Test Fixture

**Task References:** P1; V12–V13

P1 提供可重現的小型 Scored Fixture，供後續 Pipeline Correctness Tests 使用。

| Parameter | Value |
|---|---:|
| Base Vectors | 256 |
| Dimension | 16 |
| Queries | 4 |
| Packed Size | 16,384 bytes |
| IVF nlist | 1 |
| PQ M | 4 |
| PQ nbits | 8 |
| Metric | Squared L2 |

Fixture 可透過以下指令建立及驗證：

```bash
python3 apps/vsearch/prepare_dataset.py fixture ./fixture
python3 apps/vsearch/prepare_dataset.py validate ./fixture --require-index
```

此 Fixture 主要用於 V12、V13 的 Exhaustive Verification、Cross-mode Result Comparison 與 Pipeline Stress Tests，而非正式 Performance Benchmark。

### 3.4 Large-scale DEEP Dataset Preparation

**Task References:** D01–D08, R01–R05 (group); G01–G11

**Commits:** `a7016d0` – `a0a3871`

通用 Dataset Preparation Tool 雖然已支援多種 Prefixes，但對於 100M Vectors 的正式實驗，仍需要處理大型資料下載、Ground Truth Computation、Index Construction 與中斷恢復等問題。

因此，本專案另外建立 DEEP-specific Preparation Workflow，延伸既有 Packing、Prefix Sharing、Sequential Vector IDs 與 Artifact Validation 設計。

| Source File | Responsibility |
|---|---|
| [`prepare_deep.py`](../prepare_deep.py) | Dataset Preparation Orchestration |
| [`deep_io.py`](../deep_io.py) | Range Download、Checkpoint 與 Artifact Publication |
| [`deep_truth.py`](../deep_truth.py) | Ground Truth Import、Validation 與 Generation |
| [`deep_exact.cu`](../deep_exact.cu) | CUDA Exact Nearest Neighbor Search |
| [`test_prepare_deep.py`](../test_prepare_deep.py) | DEEP Preparation Unit Tests |

整體 Workflow 如下：

```text
Public DEEP1B Dataset
        |
        v
Resumable 100M Prefix Download
        |
        v
Shared Packed Dataset
        |
        +--> Query Preparation
        |
        +--> Ground Truth Preparation
        |
        +--> Shared IVF-PQ Training
                    |
                    v
             Index Checkpoints
                    |
                    v
           Validation & Export
```

各階段獨立管理 Artifacts，並透過 Checkpoints 與 Validation 避免在發生中斷後重新執行所有已完成工作。

### 3.5 CUDA-based Ground Truth Generation

**Task References:** D01–D08, R01–R05 (group); G04–G05, G07–G08

對於大型 Dataset，直接使用 P1 的 CPU Exact Search 會產生大量計算成本。

因此，後續新增 `deep_exact.cu`，透過 Tiled GPU Computation 重新計算原始 FP32 Vectors 與 Queries 之間的 Squared L2 Distances，並維護 Top-100 Results。

| Dataset Size | Ground Truth Method |
|---|---|
| 10M | Official Benchmark Ground Truth |
| 20M | CUDA Exact Search |
| 30M | CUDA Exact Search |
| 40M | CUDA Exact Search |
| 50M | CUDA Exact Search |
| 100M | Official Benchmark Ground Truth |

中間四種 Prefixes 共用一次循序掃描至 50M 的 Ground Truth Generation Process，在對應 Prefix Boundary 保存 Top-100 Checkpoints。

Official Ground Truth 則透過重新計算已提供的 Query–Vector Pairs 驗證其 Distance Representation 與資料一致性。

CUDA Exact Search 的 Exactness 指完整搜尋範圍，而非保證 FP32 Distance 與 FP64 Reference 在所有數值邊界上完全一致。相關 Floating-point Ties 透過專用 CUDA Fixture 進行驗證。

### 3.6 Shared IVF-PQ Training and Index Checkpoints

**Task References:** D01–D08, R01–R05 (group); G09–G10

為控制不同 Dataset Sizes 之間的 Index Configuration，本專案使用同一個 Trained IVF-PQ Model 建立六種 Dataset Prefixes。

| Parameter | Value |
|---|---:|
| Dimension | 96 |
| IVF nlist | 65,536 |
| PQ M | 32 |
| PQ nbits | 8 |
| Training Samples | 2,560,000 |
| Training Seed | 12345 |
| Metric | Squared L2 |

Training 完成後，透過 Incremental Add 依照原始 Vector ID 順序建立 Index，並在指定的 Dataset Cardinalities 保存 Checkpoints。

此方式避免每種 Dataset Size 重新訓練不同模型，並減少重複的 Index Encoding 工作。

對於較大型的 Index Construction，額外使用 Rolling Checkpoints 降低中斷後需要重新執行的 Encoding 範圍。

### 3.7 Dataset Validation and Publication

**Task References:** G11; E11–E13

DEEP Preparation Workflow 在 Artifact Publication 前後執行以下驗證：

- Download Range、Header 與 Source Object Size。
- Packed Vector Payload 與 Page Padding。
- Query Count、Dimension 與 File Size。
- Ground Truth ID Range、Distance Ordering 與格式。
- FAISS Index Cardinality 與 IVF-PQ Configuration。
- Artifact Checksums 與 Prefix Association。

最終輸出 `scalability.json`，提供 Experiment Suite 所需的 Packed File、Query File、Index、Ground Truth、Offset 與 Length。

六種 Dataset Sizes 均已完成準備、驗證及實際 Baseline Search Tests。

完整資料來源、建置指令、檔案位置、資源需求與使用方式另見 `DATASET.md`。

### 3.8 Implementation History

| Commit | Task ID / Group | Contribution |
|---|---|---|
| `e717442` | P1 | Generic Dataset Preparation、Manifest、Fixture 與 Validation |
| `a7016d0` | D01–D08 (group) | Resumable Range Download 與 Artifact Publication |
| `3845b7c` | D01–D08 (group) | Shared DEEP Prefixes 與 Index Checkpoints |
| `4e430ea` | D01–D08 (group) | Resource Budget 與 Validation Documentation |
| `e827470` | R01–R05 (group) | CUDA Ground Truth Checks 與 Profiling |
| `df63b33` | R01–R05 (group) | Recovery Hardening 與 IVF-PQ Progress Tracking |
| `a0a3871` | R01–R05 (group) | Final Review 與 Deployment Documentation |

Generic Preparation Tool 與 DEEP-specific Workflow 共同提供後續 Correctness、Capacity、Scalability 與 Cross-architecture Comparison 所需的可重現資料基礎。

## 4. Double-buffered Pipeline

**Implementation Tasks:** P2 (related P0, P3, P4)  
**Validation Tasks:** V04–V06, V10–V13  
**Related Experiments:** E01–E09, E12–E13; E14–E15 (pending)

**Implementation checkpoint:** `530f18f` (P2)

**Related commits:** `d0584fd` (P3), `a43a14e` (P4)

**Commit message:** `vsearch: add opt-in double-buffered uring pipeline`

### 4.1 Design Motivation & Scope

原始 CPU-mediated SSD Baseline 已具備 Multiple Outstanding I/O Requests、Multi-ring Execution 與 Chunk-based H2D Copy，但仍採用 Sequential Batch Scheduling。

P2 在保留原始 FAISS Search、Page Planning、Pages / Records Copy 與 Exact Reranking Algorithm 的前提下，新增 Double-buffered Pipeline，允許不同 Batches 的 Compute 與 Data Movement Operations 重疊執行。

Pipeline 透過 `VSEARCH_PIPELINE` 控制：

| Setting | Behavior |
|---|---|
| Unset / `1` | V0：原始 Sequential Execution |
| `2` | V1：Double-buffered Pipeline |
| Other values | Unsupported configuration |

V1 僅支援正常搜尋模式下的 `uring/pages` 與 `uring/records`，不支援 Full-VRAM、Synthetic Read-only Workload 或其他 Reader Backends。

因此，五種 Conventional Baseline Configurations 為：

| Configuration | ARM | Copy Mode | Pipeline Depth |
|---|---|---|---:|
| Full VRAM | vram | packed | 1 |
| V0 Pages | uring | pages | 1 |
| V0 Records | uring | records | 1 |
| V1 Pages | uring | pages | 2 |
| V1 Records | uring | records | 2 |

**Source References:** [`vsearch.cu`](../vsearch.cu), [`pipeline_cuda.cuh`](../pipeline_cuda.cuh)。

### 4.2 Pipeline Architecture

V1 將原始 Sequential Batch Loop 拆分為三個主要執行角色：

| Component | Responsibility |
|---|---|
| Main Thread | FAISS Search、Page Planning、Batch Scheduling、Result Retirement |
| I/O Coordinator | 執行 SSD Reads、Host Staging 與 H2D Copies |
| Slot CUDA Stream | 執行 Reranking 與 Result Transfer |

概念上的 Execution Flow 如下：

```text
Main Thread
    Admit Batch
        |
        v
    FAISS Search
        |
    Candidate D2H
        |
    Page Planning
        |
    Metadata H2D
        |
        v
I/O Coordinator
    io_uring Reads
        |
    Host Staging
        |
    Payload H2D
        |
        v
Slot CUDA Stream
    Exact Reranking
        |
    Result D2H
        |
    Completion Event
        |
        v
Main Thread
    Verify / Score / Retire
```

原始版本必須完成上述所有操作才能開始下一個 Batch；V1 則允許 Main Thread 在 I/O Coordinator 處理目前 Batch 時，準備另一個 Batch。

V1 仍然只有一個 FAISS Owner 與一個 active Reader Operation。此設計避免同時操作 FAISS GPU Index 或共用 Host Staging Resources 所造成的競爭問題。

新增及修改的主要檔案如下：

| File | Responsibility |
|---|---|
| [`pipeline_cuda.cuh`](../pipeline_cuda.cuh) | CUDA Integration、Batch Slots、Kernel Execution |
| [`pipeline_schedule.h`](../pipeline_schedule.h) | Pipeline Scheduling 與 Slot Lifecycle |
| [`pipeline_worker.h`](../pipeline_worker.h) | Background Worker 與 Completion Publication |
| [`uring_coordinator.h`](../uring_coordinator.h) | io_uring Read Job Coordination |
| [`read_uring.h`](../read_uring.h) | Reader Integration 與 Slot-specific Destination |
| [`host_staging.h`](../host_staging.h) | Shared Host Staging 與 Device Destination Management |
| [`vsearch.cu`](../vsearch.cu) | Pipeline Selection、Diagnostics 與 Metrics Integration |

### 4.3 Batch Slot & Buffer Ownership

原始版本只有一組 Batch Working Buffers，無法直接支援不同 Batches 同時執行。

V1 使用兩個 Batch Slots，分別保存各自的 Batch Metadata、Candidate Results、Vector Destination 與 Reranking Results。

```text
Shared Resources
    FAISS GPU Index
    Query Vectors
    io_uring Rings
    Host Page Landing Buffer
    Optional Host Record Buffer

Slot 0
    Candidate Storage
    Page Plan / Offsets
    Device Destination
    Top-K Results
    CUDA Stream / Event

Slot 1
    Candidate Storage
    Page Plan / Offsets
    Device Destination
    Top-K Results
    CUDA Stream / Event
```

資源分配遵循以下原則：

| Resource | Ownership |
|---|---|
| FAISS Index & Query Matrix | Shared，FAISS 由 Main Thread 操作 |
| Page Plan & Candidate Metadata | Per-slot |
| Vector Destination Buffer | Per-slot |
| Reranking Result Storage | Per-slot |
| CUDA Reranking Stream / Event | Per-slot |
| Host Page Landing Buffer | Shared |
| Host Record Gathering Buffer | Shared |
| io_uring Rings | Shared，單一 Active Read Operation |

**Double-buffering 的主要對象是 Batch State 與 Device Destination，而不是將所有 Host Staging Resources 複製兩份。**

當 Slot 0 進行 Reranking 時，Slot 1 可以使用不同的 GPU Destination 接收下一個 Batch 的 Vector Payload。

Host Staging Buffer 則必須在前一個 Reader Operation 的 SSD Reads 與 H2D Copies 全部完成後才能重新使用。

此設計在支援 Inter-batch Overlap 的同時，限制額外的 Pinned Host Memory Usage。

**Source References:** [`pipeline_cuda.cuh`](../pipeline_cuda.cuh), [`host_staging.h`](../host_staging.h), [`read_uring.h`](../read_uring.h)。

### 4.4 Pipeline Scheduler

**Task References:** P2; V04–V05, V13

Pipeline Scheduling Logic 主要由 `pipeline_schedule.h` 中的 `run_pipeline_phase()` 負責。

Scheduler 與實際 CUDA / io_uring Operations 分離，使 Batch Lifecycle、Scheduling Policy、Backpressure 與 Completion Ordering 可以在不依賴 GPU 的情況下進行測試。

每個 Batch Slot 的概念生命週期如下：

```text
Free
  |
  v
Search & Planning
  |
  v
Ready for Read
  |
  v
Reading
  |
  v
Ready for Reranking
  |
  v
Reranking
  |
  v
Result Ready
  |
  v
Retirement
  |
  v
Free
```

上述為邏輯狀態示意，不直接對應程式中的 Enum 名稱。

Scheduler 必須維持以下 Execution Constraints：

1. 只有 Free Slot 可以接收新 Batch。
2. Search 與 Planning 完成後，才能提交 Read Operation。
3. Reader Completion 必須先於同一 Batch 的 Reranking。
4. 同一時間最多有一個 Active Reader Operation。
5. Reranking 與 Result Transfer 完成後，Batch 才能 Retirement。
6. Slot 必須完成 Retirement 後才能重新使用。

Scheduler 優先提交已完成讀取的 Batch 之 Reranking，再安排下一個 Ready Read，以建立 Reranking 與後續 Data Movement 的重疊機會。

當兩個 Slots 都被占用時，Scheduler 暫停接收新的 Batch，形成 Backpressure，避免覆寫尚未完成的 Batch Resources。

**Source References:** [`pipeline_schedule.h`](../pipeline_schedule.h)：`run_pipeline_phase()`；[`pipeline_cuda.cuh`](../pipeline_cuda.cuh)：`cuda_pipeline`。

### 4.5 I/O Coordinator & Worker Thread

**Task References:** P2; V06, V13

原始 `uring_reader::read()` 對 Caller 而言是同步操作。因此，若仍由 Main Thread 直接呼叫，Main Thread 將無法在 SSD I/O 期間進行下一個 Batch 的 FAISS Search。

P2 新增 I/O Coordinator 與 Background Worker，使同步 Reader Operation 可以在獨立 Thread 中執行。

其工作流程如下：

```text
Main Thread
    Submit Read Job
        |
        v
I/O Coordinator / Worker
    Execute uring_reader::read_into()
    Wait for SSD and H2D Completion
    Publish Result or Exception
        |
        v
Main Thread
    Observe Completion
    Launch Reranking
```

`pipeline_worker.h` 負責 Worker Job Lifecycle 與 Completion Publication，`uring_coordinator.h` 則將此機制連接至 io_uring Reader。

原始 `uring_reader` 擴充 `read_into()`，使 Caller 可以指定目前 Batch 使用的 Device Destination。

此修改保留既有 `read()` 路徑，同時讓 V1 可以將 Vector Payload 寫入不同 Slot 所擁有的 GPU Buffer。

即使使用多個 io_uring Rings，也仍然是由同一個 Active Reader Operation 分配當前 Batch 的 Pages，而不是讓多個 Batches 同時操作共用 Staging Buffer。

I/O Worker 必須在 Read Operation 完成後才發布 Completion，並將 Exception 傳回 Main Thread，避免失敗的 Read Job 被誤認為可供 Reranking 使用。

**Source References**

- [`pipeline_worker.h`](../pipeline_worker.h)
- [`uring_coordinator.h`](../uring_coordinator.h)
- [`read_uring.h`](../read_uring.h)：`uring_reader::read_into()`。
- [`host_staging.h`](../host_staging.h)

### 4.6 CUDA Streams & Synchronization

#### 4.6.1 CUDA Context Ownership

由於 V1 新增 Background I/O Thread，CUDA Operations 不再全部由原始 Main Thread 執行。

CUDA Context 具有 Thread-specific Current Context，因此 I/O Coordinator 與涉及 CUDA Staging Operations 的 Ring Workers 必須正確綁定原先保留的 Primary CUDA Context。

此設計使 FAISS、CUDA Runtime Operations 與 Background Worker 使用同一個 GPU Context。

FAISS GPU Index 仍由 Main Thread 單獨操作，不引入多執行緒同時呼叫 FAISS Search 的行為。

#### 4.6.2 FAISS Synchronization

V1 保留原始 FAISS Search 後的 `cudaDeviceSynchronize()`。

雖然 Device-wide Synchronization 可能限制部分 GPU Operations 的重疊程度，但在尚未確認 FAISS Internal Stream Contract 的情況下，不能直接以任意 CUDA Event 取代原有 Synchronization。

因此，目前實作優先確保 Candidate Results 的可見性與正確性，而不是假設所有 FAISS Operations 都位於可直接控制的 Stream。

#### 4.6.3 Slot-specific CUDA Execution

每個 Batch Slot 擁有獨立的 CUDA Stream 與 Completion Event。

當 I/O Coordinator 確認 Vector Payload 已可供 GPU 使用後，Main Thread 在對應 Slot 的 Stream 提交 Reranking 與 Result Transfers。

Completion Event 用於確認該 Slot 的 GPU Work 及 Result Transfers 已完成。

主要的 Synchronization Boundaries 如下：

| Boundary | Requirement |
|---|---|
| FAISS → Planning | Candidate IDs 已可供 CPU 使用 |
| Planning → Reader | Page Plan 與必要 Metadata 已完成 |
| Reader → Reranking | SSD Reads 與 Payload H2D 已完成 |
| Reranking → Retirement | GPU Results 已傳回 Host |
| Retirement → Slot Reuse | 舊 Batch 不再使用 Slot Resources |
| Read Completion → Host Reuse | 舊 H2D Operations 不再使用 Shared Host Buffer |

此設計避免將 Thread Completion 誤認為 CUDA Completion，也避免在 Device Destination 或 Host Buffer 仍被使用時重新配置下一個 Batch。

**Source References:** [`pipeline_cuda.cuh`](../pipeline_cuda.cuh), [`uring_coordinator.h`](../uring_coordinator.h), [`read_uring.h`](../read_uring.h), [`host_staging.h`](../host_staging.h)。

### 4.7 Warm-up, Arrival Scheduling & Retirement

**Task References:** P2; V04–V05, V13, E07

V1 保留原始 Query Block Cycling 與 Open-loop / Closed-loop Workload Definitions。

#### Warm-up and Measurement

Warm-up 與正式測量分別執行 Pipeline Phase。Warm-up Phase 結束時，所有已接收的 Batches 必須完成 Drain，才建立新的 Measurement Window。

因此，Warm-up 的 SSD Operations、CUDA Work 與 Results 不應延伸至正式測量區間。

#### Arrival Scheduling

Open-loop Workload 保留固定的 Intended Arrival Time：

```text
arrival(m) = t0 + m × B × 1000 / QPS
```

Scheduler 同時考慮 Intended Arrival Time 與 Free Slot Availability。

若 Batch 已到達但沒有可用 Slot，必須等待既有 Batch Retirement，並將此等待時間反映於 End-to-end Latency。

#### Ordered Retirement

不同 Batches 的 GPU Completion Time 可能不同，但 Result Collection 仍依照 Logical Batch Order 進行 Retirement。

此機制確保：

- Result Dump 的 Batch / Query Sequence 保持一致。
- 不遺漏或重複輸出 Batch。
- Benchmark Output 與 Latency Samples 維持 Logical Batch Order。
- Batch Slot 不會在結果仍需使用時被提前覆寫。

#### Timing Semantics

V1 保留既有 Benchmark TSV Schema，但各 Stage 可以跨 Batch 重疊，因此不應將所有 Stage Durations 加總後直接視為 Throughput 的倒數。

Batch Latency 以 Intended Arrival 至 Host 觀察到 Result Completion 的時間計算，可能包含 Completion Observation Delay。

正式 Throughput 仍使用完整 Measurement Window 的 Completed Queries 除以 Elapsed Time。

**Source References:** [`pipeline_schedule.h`](../pipeline_schedule.h)：`run_pipeline_phase()`；[`pipeline_cuda.cuh`](../pipeline_cuda.cuh)：`cuda_pipeline`、`run_measurements()`。

### 4.8 Resource Requirements

**Task References:** P2, P4; E08–E09

令 C 為最大 Candidate Capacity：

```text
C = B × R
```

V1 相較於 V0 需要額外的 Batch Working Resources 與一組 Device Destination Buffer。

| Copy Mode | Maximum Destination Payload per Slot |
|---|---:|
| Pages | C × 4096 bytes |
| Records | C × 4 × d bytes |

以 `B=100`、`R=60`、`d=96` 為例，C 為 6,000：

| Copy Mode | Additional Vector Destination |
|---|---:|
| Pages | 24,576,000 bytes ≈ 23.44 MiB |
| Records | 2,304,000 bytes ≈ 2.20 MiB |

上述僅包含第二組 Vector Destination，不包含 Candidate Metadata、Pinned Result Storage、CUDA Stream / Event 或 Runtime Allocations。

由於 Host Landing Buffer 與 io_uring Rings 維持共用，Pipeline 不需要額外配置完整 Dataset 或第二套完整的 I/O Infrastructure。

E08 的 GPU Memory Sampling 結果顯示，在原始 DEEP10M、Batch Size 100 的實驗配置下：

| Mode | Peak GPU Process Memory |
|---|---:|
| V0 Pages | 2,198 MiB |
| V1 Pages | 2,222 MiB |
| V0 Records | 2,178 MiB |
| V1 Records | 2,182 MiB |

V1 Pages 的實測 Peak 增加 24 MiB，V1 Records 增加 4 MiB。

實測數值為固定取樣間隔下觀察到的 Peak，而非精確的 Allocation Accounting，可能無法捕捉短暫配置。

### 4.9 Performance & Correctness Summary

**Task References:** V10–V13; E01–E02, E12–E13

#### Correctness

V1 保留原始 FAISS Search、Page Planning、Reranking 與 Recall Semantics，並整合 P0 的 Slot-specific Byte Verification 與 Structured Result Dump。

後續 P3 新增 Scheduler、Worker Ownership 與 Failure Injection Tests；P4 則進一步檢查 Resource Lifetime、Verification Bounds 與 Integration Behavior。

相關驗證包括：

- V10–V11：DEEP10M Five-mode Correctness 與 Exact Result Comparison。
- V12–V13：Exhaustive Fixture Verification 與 Pipeline Stress Tests。
- E12：DEEP10M 至 DEEP100M 的 Cross-mode Correctness。

所有上述正式驗證均通過。詳細測試機制見 Section 5，完整實驗紀錄見 `EXPERIMENTS.md`。

#### Performance

在相同 Dataset、Batch Size、Candidate Count 與 Reader Configuration 下，V1 相較於 V0 具有以下 Throughput Improvement：

| Workload | Pages Pipeline Speedup | Records Pipeline Speedup |
|---|---:|---:|
| Original DEEP10M (E01/E02) | 1.386× | 1.390× |
| DEEP100M (E13) | 1.666× | 1.670× |

DEEP100M 的 V1 Records 達到 13,477.5 QPS，而對應 V0 Records 為 8,070.3 QPS。

上述結果證明 Inter-batch Scheduling 在已測試配置下能夠提升 Throughput，但不代表所有 GPU Compute、SSD Reads 與 H2D Transfers 都已充分重疊。實際硬體重疊程度仍需透過 Stage Profiling 確認。

此外，V1 的 Throughput Improvement 伴隨部分 Batch Latency 與 Memory Usage 的增加，因此後續實驗同時評估 Closed-loop Throughput、Open-loop Latency 與 Resource Footprint。

完整 Benchmark Results 與 Ablation Analysis 另見 `EXPERIMENTS.md`。
## 5. Testing & Failure Handling

**Implementation Tasks:** P3 (related P0, P1, P4)  
**Validation Tasks:** V01–V13  
**Related Experiments:** E12

**Implementation checkpoint:** `d0584fd` (P3)

**Related checkpoints:** P0 (`b6986e6`)、P1 (`e717442`)、P4 (`a43a14e`)

本階段主要驗證 Double-buffered Pipeline 的 Scheduling Correctness、Buffer Ownership、Completion Ordering 與 Failure Handling，並確認既有 Diagnostics 和 Dataset Preparation Infrastructure 能夠支援完整的 End-to-end Validation。

### 5.1 Test Infrastructure

本專案在不同開發階段新增以下測試檔案：

| Test File | Introduced Stage | Responsibility |
|---|---|---|
| [`test_compare_results.py`](../test_compare_results.py) | P0 | Result Dump Parsing、Exact Comparison |
| [`test_prepare_dataset.py`](../test_prepare_dataset.py) | P1 | Dataset Packing、Ground Truth、Manifest Validation |
| [`test_pipeline.cpp`](../test_pipeline.cpp) | P3 | Scheduler、Slot Ownership、Worker、Failure Injection |
| [`test_formats.cpp`](../test_formats.cpp) | P4 | Binary Formats、Bounds Checking、Atomic Publication |
| [`test_experiments.py`](../experiments/test_experiments.py) | Experiment Automation | Experiment Scheduling、Collection、Process Management |
| [`test_prepare_deep.py`](../test_prepare_deep.py) | DEEP Preparation | Download、Recovery、Artifact Validation、Index Checkpoints |

此外，保留並執行原始 Repository 中的 `vsearch_host.cpp` Host Self-test 與 `test_scatter.cu`，確認修改未破壞既有功能。

### 5.2 Production Scheduler Testing

**Task References:** V04

`test_pipeline.cpp` 直接使用 Production Scheduler 與 Worker Implementation，而非另外撰寫一套獨立的 Scheduling Algorithm。

測試透過 Mock Backend 與 Virtual Time 模擬各個 Execution Stages：

```text
Search
  -> Candidate D2H
  -> CPU Planning
  -> Metadata H2D
  -> SSD Read
  -> Payload H2D
  -> Reranking
  -> Result D2H
  -> Retirement
```

此方式可以控制各 Stage 的完成順序，驗證 Scheduler 是否正確處理資料相依性，而不需要實際 GPU 或 SSD。

主要驗證項目包括：

| Test Category | Acceptance Criterion |
|---|---|
| Batch Admission | 只使用可用的 Batch Slot |
| Read Dependency | Planning 完成後才開始讀取 |
| Rerank Dependency | Payload Ready 後才執行 Reranking |
| Read Serialization | 同時最多一個 Active Read |
| Backpressure | Slots 全滿時停止 Admission |
| Ordered Retirement | 依照 Logical Batch Order 收集結果 |
| Pipeline Drain | 所有已接收的 Batches 完成 |
| Final Batch Ownership | 保留最後一批資料供 Sampled Verification |

Scheduler Test Matrix 共包含 108 個 Cases，並驗證 Search–Read 與 Rerank–Read 的兩種跨 Batch Overlap Opportunities。

Virtual Time 僅用於驗證 Logical Execution Ordering，不具有實際效能量測意義。

**Source References:** [`test_pipeline.cpp`](../test_pipeline.cpp)、[`pipeline_schedule.h`](../pipeline_schedule.h)：`run_pipeline_phase()`。

### 5.3 Slot Ownership & Generation Tracking

**Task References:** V04, V06

Double-buffered Pipeline 會重複使用兩個 Batch Slots，因此 Slot Index 本身不足以識別目前的 Batch。

例如：

```text
Slot 0: Batch 0 -> Retire -> Batch 2
Slot 1: Batch 1 -> Retire -> Batch 3
```

若舊 Batch 的 Completion 在 Slot 已重新使用後才被處理，可能將 Batch 0 的 Completion 誤認為 Batch 2 的完成通知。

因此，Scheduler 使用 Generation Tracking 區分同一 Slot 的不同使用週期。

概念上的 Completion Identity 為：

```text
Completion Identity = Slot Index + Slot Generation
```

測試驗證 Stale Completion 不會被當成目前 Batch 的有效通知，以及 Slot 在 Reranking、Result Collection 和 Verification 完成前不會被提前回收。

**Source References:** [`pipeline_schedule.h`](../pipeline_schedule.h)、[`pipeline_worker.h`](../pipeline_worker.h)、[`test_pipeline.cpp`](../test_pipeline.cpp)。

### 5.4 Worker Thread Testing

**Task References:** V06

除 Mock Scheduler Tests 外，`test_pipeline.cpp` 也使用實際 Host Threads 驗證 Background Worker 的行為。

測試範圍包含：

- Job Submission 與 Busy Worker Rejection。
- Completion Publication。
- Result Ownership。
- Exception Propagation。
- Worker Shutdown 與 Thread Join。

透過可控制的工作釋放順序，確認 Main Thread 不會在 Worker 尚未完成時取得未完成的結果，也不會在 Worker 仍存取相關資源時提前釋放它們。

這些測試驗證的是實際 Host Thread Synchronization，但不等同於完整 CUDA 或 io_uring Device Integration Testing。

**Source References:** [`pipeline_worker.h`](../pipeline_worker.h)、[`uring_coordinator.h`](../uring_coordinator.h)、[`test_pipeline.cpp`](../test_pipeline.cpp)。

### 5.5 Failure Injection & Error Propagation

**Task References:** V05

正常執行時，Scheduler 根據各 Stage 的 Completion 推進 Batch State。然而，若某個 Stage 發生錯誤，Pipeline 必須停止接收新工作，並安全處理仍在執行中的 Operations。

P3 包含 42 個 Stage / Drain Failure Injection Cases，以及額外的 Warm-up Boundary Failure Test。

概念上的 Error Handling Flow 如下：

```text
Stage Failure
    |
    v
Stop Scheduling
    |
    v
Propagate Worker / CUDA Error
    |
    v
Join I/O Coordinator
    |
    v
Attempt CUDA / I/O Drain
    |
    v
Release Safe-to-release Resources
    |
    v
Return Failure
```

Failure Tests 主要確認錯誤不會被誤認為正常 Completion，且 Scheduler 不會繼續使用失敗 Batch 的資料。

對於實際 CUDA Context Failure 或 Linux io_uring Fatal Error，資源是否能完整回收仍取決於 Runtime 與 Kernel 狀態。Mock Failure Injection 不代表所有實際硬體故障情境均已驗證。

**Source References:** [`test_pipeline.cpp`](../test_pipeline.cpp)、[`pipeline_schedule.h`](../pipeline_schedule.h)、[`pipeline_worker.h`](../pipeline_worker.h)、[`read_uring.h`](../read_uring.h)。

### 5.6 End-to-end Validation

**Task References:** V01–V13

Local Unit Tests 主要驗證程式邏輯、資料格式及 Host-side Ownership。實際 GPU Search、CUDA Synchronization 與 SSD Data Movement 則透過 Linux GPU Machine 進行驗證。

| Validation | Coverage | Result |
|---|---|---|
| V01 | Original / Final Application Build | PASS |
| V02 | Original Host Self-test | PASS |
| V03 | Scatter Test：192 Cases | PASS |
| V04 | Scheduler：108 Cases | PASS |
| V05 | Failure Injection：42 Cases + Warm-up Fault | PASS |
| V06 | Worker Ownership & Shutdown | PASS |
| V07 | Binary Formats & Result Publication | PASS |
| V08 | Core Python Unit Tests：23 Cases | PASS |
| V09 | Original Baseline Smoke Test | PASS |
| V10 | Five-mode Sampled Verification | PASS |
| V11 | Five-mode Exact Result Comparison | PASS |
| V12 | Fixture Exhaustive Verification | PASS |
| V13 | Pipeline Stress Tests | PASS |

初始 Windows Validation 因缺少 FAISS Python Package 與 Linux-specific Dependencies，部分測試無法執行；後續已在 Linux Deployment Environment 完成對應的正常執行路徑驗證。

上述測試結果適用於已測試的 Workloads 與 Configurations，不代表所有 CUDA、Kernel 或 Storage Failure Scenarios 均已覆蓋。

完整測試設定與實際執行紀錄另見 `EXPERIMENTS.md`。

---

## 6. Integration & Resource Management

**Implementation Tasks:** P4 (related P0–P3)  
**Validation Tasks:** V04–V08, V10–V13  
**Related Experiments:** E08–E11

**Implementation checkpoint:** `a43a14e` (P4)

P4 在完成 Diagnostics、Dataset Preparation、Pipeline 與 Testing Infrastructure 後，針對整體程式進行 Integration Review，改善資料範圍檢查、資源生命週期、I/O Error Handling 與 Result Publication。

本階段不新增另一種搜尋演算法或 Pipeline Mode，而是強化既有實作的可靠性與部署相容性。

### 6.1 Reader Failure Handling

原始與 Pipelined SSD Readers 都需要正確處理 Read Failure、Short Read 與 CUDA Transfer Failure。

當某個 Page Read 失敗時，不能立即釋放 Host Landing Buffer，因為其他已提交的 I/O Requests 或 H2D Copies 仍可能存取該記憶體。

因此，最終 Reader Implementation 採用以下處理原則：

1. 在可行範圍內收集及處理已提交 Requests 的 CQEs。
2. 等待 Ring Workers 停止存取共用資源。
3. 等待已提交的 Staging Copies 完成。
4. 關閉無法繼續安全使用的 io_uring Rings。
5. 將錯誤傳回上層 Pipeline。

若 Fatal Submit / Wait Error 導致部分 CQEs 無法再被觀察，程式採取保守策略，保留相關 Host Landing Memory 至 Process Teardown，避免仍可能被 Kernel 使用的記憶體重新進入 Allocation Pool。

此策略優先避免 Use-after-free，而非保證所有 Fatal Error Paths 都能立即完整回收記憶體。

**Source References:** [`read_uring.h`](../read_uring.h)、[`host_staging.h`](../host_staging.h)。

### 6.2 CUDA Resource Lifetime

V1 的 Resource Lifetime 必須同時考慮 Host Threads、CUDA Streams、Device Destinations 與 Shared Staging Buffers。

主要 Ownership Constraints 如下：

| Resource | Safe Reuse / Release Condition |
|---|---|
| Host Landing Buffer | Reader I/O 與 Payload H2D 完成 |
| Host Record Buffer | 對應 Record Copies 完成 |
| Device Destination | Reranking、Verification 與 Retirement 完成 |
| Candidate / Offset Storage | 所有使用該 Metadata 的 Operations 完成 |
| Result Storage | Result D2H、Recall 與 Dump 完成 |
| Worker Resources | Worker Shutdown 與 Join 完成 |
| CUDA Context | 相關 CUDA Operations 與資源清理完成 |

當 Pipeline 發生錯誤時，Scheduler 停止接收新工作，Join I/O Coordinator，並嘗試 Drain CUDA Context，再釋放仍可安全清理的資源。

此設計避免只根據 CPU Function Return 判斷 GPU Operation 已完成。

**Source References:** [`pipeline_cuda.cuh`](../pipeline_cuda.cuh)、[`pipeline_worker.h`](../pipeline_worker.h)、[`uring_coordinator.h`](../uring_coordinator.h)、[`host_staging.h`](../host_staging.h)。

### 6.3 Input Validation & Bounds Checking

**Task References:** P4; V07–V08

P4 強化原始及新增程式中的 Binary Format、Dataset Range 與 Verification Bounds。

| Component | Hardening |
|---|---|
| `data.h` | Binary Header、資料大小與整數溢位檢查 |
| `data.h::repack()` | 區分正常 EOF 與 File Read Error |
| `vsearch.cu` | Dataset Range、Index Metadata 與 Verification Address Checks |
| `pages.h` | Candidate / Plan 相關資料範圍檢查 |
| `prepare_dataset.py` | Manifest Prefix Association、Index Configuration 與 Metric Validation |

Byte Verification 除了確認 Candidate ID 合法，也需要確認 GPU Byte Offset 與 Record Size 沒有超出目前 Placement 的有效資料範圍。

這些檢查可以避免錯誤資料輸入或不合法 Mapping 造成 Out-of-bounds Memory Access。

P4 保留原始 4 KiB Packed Layout 與正常輸入的既有資料格式。

**Source References:** [`data.h`](../data.h)、[`pages.h`](../pages.h)、[`vsearch.cu`](../vsearch.cu)、[`prepare_dataset.py`](../prepare_dataset.py)。

### 6.4 Atomic Result Publication

**Task References:** P4; V07

P0 已建立 Versioned Result Dump，但不完整輸出仍可能被誤用為正式實驗結果。

P4 將 Result Dump 改為 Atomic Publication：

```text
Requested Result Path
        |
        v
Create Temporary Output
        |
        v
Write Header and Results
        |
        v
Complete Verification
        |
        v
Write Completion Marker
        |
        v
Flush / Close
        |
        v
Publish Final TSV
```

正式 Result Path 必須尚未存在。成功完成所有必要檢查後，才透過 Hard Link 發布最終檔案。

若 Verification、Write、Flush 或 Close 發生錯誤，則不發布正式 Result Dump，也不覆寫其他既有輸出。

程序若遭到強制中斷，仍可能留下暫存 `.partial` Directory，但不完整資料不會以正常 Result TSV 的名稱發布。

此機制需要 Filesystem 支援 Hard Links，並保留 P0 定義的 `vsearch-results-v1` Format。

**Source References:** [`diagnostics.h`](../diagnostics.h)、[`vsearch.cu`](../vsearch.cu)、[`test_formats.cpp`](../test_formats.cpp)。

### 6.5 Allocation Review

**Task References:** P4; E08–E09

P4 重新檢查 V0 與 V1 的 Application-level Memory Allocations，確認 Pipeline 沒有不必要地複製完整 Dataset、FAISS Index 或 Host Staging Resources。

令：

```text
C = B × R
K = 10
S = 4 × d
```

V0 的 Device Working Buffers 包含 Candidate IDs、Approximate Distances、Offsets、Device Page List 與 Top-K Results。

```text
V0 device metadata = 28 × C + 12 × B × K
```

V1 每個 Slot 不需要 Device Page List，因為 Conventional io_uring Reader 直接使用 Host Page Plan。

```text
V1 device metadata per slot = 20 × C + 12 × B × K

V1 total device metadata = 2 × (20 × C + 12 × B × K)
```

以下為 `B=1000`、`R=60`、`d=96` 時的 Application-level Requested Payload Estimates：

| Allocation (MiB) | V0 Pages | V0 Records | V1 Pages | V1 Records |
|---|---:|---:|---:|---:|
| Shared Host Page Landing | 234.375 | 234.375 | 234.375 | 234.375 |
| Shared Host Record Gather | 0 | 21.973 | 0 | 21.973 |
| Pinned Slot Arrays | 0 | 0 | 2.060 | 2.060 |
| Device Vector Destinations | 234.375 | 21.973 | 468.750 | 43.945 |
| Device Metadata | 1.717 | 1.717 | 2.518 | 2.518 |
| Device Subtotal | 236.092 | 23.689 | 471.268 | 46.463 |

相較於 V0，V1 的額外 Device Payload 約為：

- Pages Mode：235.18 MiB。
- Records Mode：22.77 MiB。

額外 Pinned Slot Payload 約為 2.06 MiB。若計入特定 V0 Container Capacity 假設下的 Pageable Host Arrays，額外 Host Payload 估計約為 3.13 MiB。

上述為 Application-level Allocation Estimates，不包含 FAISS、CUDA Runtime、Allocator Rounding、Worker Stacks、Streams、Events 或 io_uring Kernel Resources，也不是實際量測的 Memory High-water Mark。

實測 GPU / Host Memory Usage 見 E08–E09。

**Source References:** [`pipeline_cuda.cuh`](../pipeline_cuda.cuh)、[`vsearch.cu`](../vsearch.cu)、[`host_staging.h`](../host_staging.h)。

### 6.6 Regression Tests

**Task References:** V04–V08

P4 新增 `test_formats.cpp`，並重新執行既有 Python 與 Pipeline Tests。

主要 Regression Coverage 包含：

| Test | Coverage |
|---|---|
| Binary Reader | Valid Formats、Invalid Sizes、Overflow Rejection |
| FP32 Serialization | Signed Zero、Infinity、NaN Payload |
| Atomic Publication | Complete Output、Aborted Output Cleanup、Existing File Protection |
| Dataset Packing | Python / C++ Byte-level Equivalence |
| FAISS Preparation | Compatible Index Configuration 與實際 Training Regression |
| Pipeline Scheduler | 原有 Scheduling Matrix 與 Worker Tests |

P4 同時修正 Worker Result Type 在較舊 MinGW 編譯器下的 Type-trait Compatibility Issue，將相關 Nested Result Type 調整為 Plain Aggregate。

最終 Core Python Regression Suite 共 23 個 Cases，Windows 環境中 22 個通過、1 個因缺少 FAISS 而跳過；後續 Linux Environment 中 23 個全部通過。

### 6.7 Final Integration Status

P4 完成後，原始 V0 仍為預設 Execution Mode，V1 則透過 `VSEARCH_PIPELINE=2` 啟用。

最終實作保留以下核心設計：

- 相同的 FAISS Search 與 Exact Reranking Algorithm。
- 原始 Packed Dataset Format 與 Page Planning Semantics。
- 單一 FAISS Owner 與單一 Active Reader Operation。
- 兩個獨立的 Batch Slots 與 Device Destinations。
- 共用的 Host Staging Resources。
- Opt-in Verification 與 Result Dump。
- 原有 Benchmark Output Schema。

P4 完成後已進一步在 Linux GPU Machine 執行 Build、Unit Tests、End-to-end Correctness 與正式 Performance Experiments。

後續仍需區分正常執行路徑的驗證與真實硬體故障情境的測試覆蓋範圍，尤其是 Fatal CUDA / io_uring Failure 下的完整 Resource Recovery。

## 7. Experiment Automation

**Implementation Stage:** Automation (no separate Task ID)  
**Validation Tasks:** V12–V13  
**Experiment Tasks:** E01–E13, E17; E14–E16 (team integration pending)

**Implementation checkpoint:** `5bf5eea`

為了降低手動執行大量 Benchmark 所造成的參數不一致、實驗遺漏與結果整理成本，本專案建立獨立的 Experiment Automation Framework，位於 `apps/vsearch/experiments/`。

此 Framework 使用既有 `vsearch` Executable，不修改核心 Vector Search Algorithm 或 Pipeline Implementation。

### 7.1 Framework Architecture

Experiment Framework 採用 Bash Entry Points 與 Python Orchestration，將 Workload Definition、Process Management、Result Collection 分離。

| Source File | Responsibility |
|---|---|
| [`run_all.sh`](../experiments/run_all.sh) | 統一實驗執行入口 |
| [`common.sh`](../experiments/common.sh) | Bash Entry Point 與 Python Environment Selection |
| [`suite.py`](../experiments/suite.py) | Experiment Planning、Job Scheduling、Resume |
| [`workloads.py`](../experiments/workloads.py) | Dataset Configuration、Baseline Modes、Environment Variables |
| [`common.py`](../experiments/common.py) | Lock、Process Supervision、Timeout、Logging |
| [`prepare_queries.py`](../experiments/prepare_queries.py) | 建立符合 Batch Size 的 Query / Ground Truth Prefix |
| [`sample_memory.py`](../experiments/sample_memory.py) | GPU 與 Host Memory Sampling |
| [`collect_results.py`](../experiments/collect_results.py) | Result Parsing、Aggregation、Speedup Calculation |
| [`test_experiments.py`](../experiments/test_experiments.py) | Automation Framework Unit Tests |

整體流程如下：

```text id="h7da2l"
Bash Entry Point
        |
        v
Experiment Planner (suite.py)
        |
        +-- Dataset / Workload Configuration
        +-- Mode / Parameter / Repetition Matrix
        |
        v
Process Supervisor (common.py)
        |
        v
vsearch Executable
        |
        v
Raw Logs / Results / Telemetry
        |
        v
Result Collector (collect_results.py)
        |
        v
Structured CSV Reports
```

各 Experiment Group 共用相同的 Execution Infrastructure，避免不同 Scripts 各自實作 Process Management 與 Result Parsing。

### 7.2 Experiment Groups

**Task References:** V12–V13; E01–E13

Framework 支援以下 Experiment Groups：

| Group | Entry Point | Coverage |
|---|---|---|
| Correctness | `run_correctness.sh` | V12–V13 |
| Benchmark | `run_benchmark.sh` | E01–E02 |
| Batch Sweep | `run_batch_sweep.sh` | E03 |
| I/O Sweep | `run_io_sweep.sh` | E04–E06 |
| QPS Sweep | `run_qps_sweep.sh` | E07 |
| Memory | `run_memory.sh` | E08–E10 |
| Scalability | `run_scalability.sh` | E11–E13、E17 |

每個 Group 支援 Quick Profile 與 Full Profile。Quick Profile 用於確認基本執行行為及實驗配置，Full Profile 則用於正式量測。

E17 沿用 scalability group，以 session 與 runtime configuration 區分 Control / Tuned，未新增 source code 或 implementation checkpoint。

E14–E15 Hardware Profiling 與 E16 xmem Comparison 由團隊另外協調，不屬於此 Framework 已完成的獨立 Baseline Experiments。

### 7.3 Controlled Workload Configuration

Framework 透過 `workloads.py` 統一管理五種 Baseline Modes、Dataset Paths 與 Runtime Parameters。

執行前清除可能影響實驗的繼承設定，包括 `VSEARCH_*`、`XMEM_*` 與 `ARB_*`，再根據目前 Experiment Configuration 建立明確的 Environment Variables。

一般 Runtime Dependencies 所需的設定，例如 `LD_LIBRARY_PATH` 與 `CUDA_VISIBLE_DEVICES`，則予以保留。

Performance Experiments 預設關閉 Explicit Verification 與 Result Dump，避免 Correctness Diagnostics 影響正式測量。

Formal Benchmark 透過多次 Repetitions 與受控制的 Mode Execution Order，降低固定執行順序可能造成的系統狀態偏差。

在 Scalability Experiments 中，Framework 使用 `scalability.json` 選擇各 Dataset Prefix 對應的 Packed File、FAISS Index、Queries、Ground Truth 與 Byte Range。

Framework 會檢查基本檔案格式與資料範圍，但不會在每次 Benchmark 前重新計算大型 Dataset 的完整 Hash 或驗證 FAISS Index 的所有內部資料。因此，仍需依賴 Dataset Preparation 階段所建立的 Artifact Provenance。

### 7.4 Experiment Safety & Process Management

由於 GPU Machine 為多人共用環境，Framework 在執行 GPU 或 SSD Workloads 前，必須取得共享 Lock：

```text id="8ys340"
/tmp/sky-box-lock
```

Lock 使用 Atomic Directory Creation，若目標已存在，則停止執行並保留原有 Lock。

Process Supervisor 使用獨立 Process Group 管理自身啟動的 Child Processes，並支援：

- `--run-timeout`：限制單一 Workload Command 的執行時間。
- `--max-runtime`：限制整個 Invocation 的排程與執行時間。
- Signal Handling：處理可捕捉的中斷與終止訊號。
- Child Process Cleanup：清理本次 Invocation 所建立的 Processes。
- Lock Ownership：僅釋放本次 Invocation 所持有的 Lock。

後續 DEEP Preparation 階段亦強化 Process Supervision 與中斷恢復機制。

Framework 不執行 Raw-device Writes、SSH、sudo、Package Installation 或 Global System Tuning，正式 Baseline Experiments 使用 Regular-file Datasets。

若發生無法捕捉的程序終止，Lock 仍可能殘留，必須與原持有者確認後才能進行人工處理。

### 7.5 Dry-run, Failure Classification & Resume

Framework 提供 Dry-run Mode，在不啟動 GPU Benchmark、不取得 Lock 且不建立正式實驗輸出的情況下，預覽 Experiment Plan 與有效參數。

```bash id="dr0qvz"
bash apps/vsearch/experiments/run_all.sh \
    --dry-run --profile full benchmark
```

實際執行時，Framework 區分正常成功、預期失敗及非預期失敗。

Expected Failure 包括不支援的 Pipeline Configuration，以及經 Allocation Diagnostics 確認的 Full-vector VRAM OOM。其他 I/O、CUDA 或 Dataset Errors 不會被視為成功的 Capacity Experiment。

預設使用 Fail-fast Policy，也支援 `--continue-on-error` 繼續執行不依賴失敗工作的其他 Jobs。

對於較長的 Experiment Session，`--resume` 可以重用符合 Source、Executable、Dataset 與 Runtime Configuration Identity 的成功 Attempts。

失敗、中斷或設定已改變的 Jobs 則建立新的 Attempt Directory，避免覆寫先前紀錄。

### 7.6 Result Collection & Provenance

每個 Experiment Session 使用獨立的 Output Directory：

```text id="5ifmz9"
~/vsearch-baseline/experiments/
    vsearch-XXXXXXXX/
        runs/
        invocation-XXXXXXXX/
            collected-XXXXXXXX/
```

每次 Run 保存有效參數、實際 Command、Dataset Metadata、Raw stdout / stderr、時間資訊、Exit Status，以及要求的 Result Dumps 或 Memory Samples。

Invocation 層級則保存 Git Commit、Dirty Status、Tracked Diff、Executable Identity 與系統觀察資訊。

`collect_results.py` 將原始紀錄整理為以下主要 CSV Files：

| Output | Contents |
|---|---|
| `runs.csv` | 各次執行的設定、狀態與 Summary Metrics |
| `batch_metrics.csv` | Batch-level Timing、Recall、Data Movement |
| `summary.csv` | 可比較 Repetitions 的 Median、Sample SD、Min、Max |
| `correctness.csv` | Byte Verification 與 Exact Comparison Results |
| `speedup.csv` | 相對於 Reference Baseline 的 Throughput Ratios |
| `failed_runs.csv` | Failed 或 Incomplete Attempts |

缺少的量測值保留為空白，而不是以零取代。缺少必要 Batch Records、Measurement Window Marker 或 Required Result Dump 的執行也不能被視為成功。

Raw Logs 保持獨立保存，因此後續可以重新執行 Result Collector，而不需要重新執行 GPU Workloads。

### 7.7 Validation & Deployment

Framework 透過 `test_experiments.py` 驗證 Experiment Planning、Configuration Isolation、Result Parsing、Lock Ownership、Resume 與 Process Management。

完成本機 Syntax Checks、Unit Tests 與 Dry-run 後，透過 Git Bundle 部署至 Linux GPU Machine。

目前已完成 V12–V13、E01–E13 與 E17 的正式執行，包含六種 Dataset Sizes 的 Capacity、Correctness 與 Scalability Experiments。

完整操作方式見 [`experiments/README.md`](../experiments/README.md) 與 `USAGE.md`；實驗結果見 `EXPERIMENTS.md`。

---

## 8. Design Trade-offs & Limitations

**Related Implementation Tasks:** P0–P4, D01–D08, R01–R05  
**Related Validation Tasks:** V01–V13, G01–G11  
**Related Experiments:** E01–E13, E17; E14–E16 (pending)

本專案以維持原始搜尋語意、建立可重現的 Conventional Baselines，以及改善 Inter-batch Scheduling 為主要目標。以下整理目前實作的重要設計取捨與限制。

### 8.1 Limited Pipeline Depth

目前 Pipeline 僅支援兩個 Batch Slots，透過 `VSEARCH_PIPELINE=2` 啟用。

Depth 2 足以建立主要的 Search–Read 與 Rerank–Read Overlap Opportunities，同時限制 Device Memory、Pinned Host Memory 與 Scheduler Complexity。

目前未實作 Arbitrary Pipeline Depth，也未評估 Depth 3 以上是否能進一步改善 Throughput。

### 8.2 Single FAISS Owner and Single Active Read

FAISS GPU Index 由 Main Thread 單獨操作，而 io_uring Reader 同時只處理一個 Batch-level Read Operation。

此設計可以安全共用 FAISS Resources、Host Landing Buffer、Record Gathering Buffer 與 io_uring Rings，避免更複雜的 Concurrent Ownership。

其限制是無法同時執行多個 Batch-level Reads，也無法透過多個 FAISS Owners 進一步增加 Search Concurrency。

Multi-ring Support 仍保留，但其平行範圍為同一個 Batch 的 Page Requests。

### 8.3 Conservative CUDA Synchronization

**Task References:** P2; E14–E15 (pending)

V1 保留 FAISS Search 後的 Device-wide Synchronization，避免依賴尚未確認的 FAISS Internal Stream Contract。

此 Barrier 可能同時等待其他 CUDA Streams 的 Operations，限制實際 Compute / Copy Overlap。

若未來能確認 FAISS 使用的 Stream 及其 Completion Semantics，可進一步評估以 Stream-specific Events 取代 Device-wide Barrier 的可行性。

目前 Throughput Improvement 只能證明最終 Scheduling 的整體效益，不能單獨證明所有預期的 Hardware Overlap 均已發生。

### 8.4 Memory and Latency Trade-offs

Double-buffering 需要額外的 Batch Working Resources 與 Device Destination Buffer，但不需要複製完整 Dataset 或所有 Host Staging Resources。

Pages Mode 的額外 Device Memory 高於 Records Mode，因為其 Destination 必須保存完整的 4 KiB Pages。

另一方面，Pipeline 可能增加單一 Batch 的處理延遲，尤其在低負載或 Slot Waiting 的情況下。

因此，Pipeline Optimization 不能只根據 Maximum Throughput 評估，仍需同時考慮：

- Closed-loop Throughput。
- Open-loop P50 / P99 Latency。
- GPU / Host Memory Footprint。
- Dataset Capacity。

相關實驗見 E01–E10、E13。

### 8.5 Dataset Capacity Limitation

**Task References:** E11–E13

CPU-mediated SSD Baseline 避免將完整 FP32 Vector Dataset 載入 VRAM，但仍需將 FAISS GPU Index、Queries 與 Batch Working Buffers 保存在 GPU Memory。

因此，此架構並不代表 Dataset Capacity 完全不受 VRAM 限制。

隨 Dataset Size 增加，IVF-PQ Codes、Vector IDs、FAISS Workspace 與 Index-related Resources 仍可能逐漸成為 Memory Bottleneck。

目前正式驗證範圍為 DEEP10M 至 DEEP100M，不應直接推論相同架構可以支援任意規模的 Dataset。

### 8.6 Data Movement and Measurement Limitations

Pages / Records 的 `drive_bytes` 與 `host_bytes` 屬於 Logical Payload Accounting，並非實際 DRAM、PCIe 或 NVMe Hardware Traffic。

同樣地，Host-side Stage Timings 不等同於 GPU Kernel Execution Time；Pipeline Stage Durations 可以重疊，不能直接相加作為整體 Throughput 的倒數。

GPU / Host Memory Sampling 只能取得取樣時刻觀察到的資源使用量，可能漏掉短暫的 Allocation Peaks。

實際 Hardware Traffic、Compute Utilization 與 Physical Overlap 需透過 E14–E15 Profiling 進一步分析。

### 8.7 Benchmark Comparability

**Task References:** E01–E13; E16 (pending)

Conventional Baseline Experiments 使用 Regular-file Direct I/O，而 xmem Backends 可能使用 Raw Block Devices 或不同的 NVMe Queues。

跨架構比較時，必須控制 Dataset、FAISS Index、Queries、Search Parameters、Storage Device、Logical Data Range 與 Workload Configuration。

另外，E01–E10 使用既有 DEEP10M Index，E11–E13 使用重新建立的 Shared-training DEEP Prefix Indexes。兩組 DEEP10M 雖然具有相同 Cardinality，但不能直接視為相同 Workload。

E13 跨規模使用固定 Batch Size 與 I/O Parameters，DEEP100M 尚未完成與 DEEP10M 相同範圍的 Batch Size、I/O Parameter 與 Open-loop QPS Sweeps。E17 的 B=512 workload 提高吞吐，也增加 batch completion latency。DEEP10M 的調參結果不能直接沿用：DEEP100M 同時提高 depth 並縮小 chunk 後，V1 median 改善有限，四種 SSD modes 的 P99 與相對變異皆增加。因此 throughput-oriented 共同配置採 E17-a（depth=256、chunk=1024），應用程式預設值與 E13 設定維持原樣。

### 8.8 Correctness and Failure Coverage

本專案透過 Unit Tests、Mock Failure Injection、Sampled / Exhaustive Byte Verification 與 Cross-mode Exact Result Comparison 驗證實作。

所有已完成的正式 Correctness Experiments 均符合 Acceptance Criteria，但測試結果只適用於已覆蓋的 Workloads、Configurations 與 Runtime Conditions。

Fatal CUDA Context Errors、無法觀察的 io_uring CQEs、硬體故障與強制程序終止，仍可能使完整 Resource Recovery 無法得到保證。

---

## 9. Implementation History

**Implementation Tasks:** P0–P4, D01–D08, R01–R05, Automation  
**Related Validation / Deployment Tasks:** V01–V13, G01–G11  
**Related Experiments:** E01–E17 (E14–E16 pending)

本專案的 Conventional Baseline Implementation 建立於原始 Revision：

```text id="h7w0zw"
bb1880141775e4cce390abf9bc87fed4471a0cde
```

開發過程採用分階段 Checkpoints，先建立 Correctness Infrastructure，再加入 Dataset Preparation、Pipeline Optimization、Testing 與 Experiment Automation，最後完成大規模 DEEP Dataset Preparation。

### 9.1 Commit History

| Commit | Task ID / Group | Phase | Contribution |
|---|---|---|---|
| `b6986e6` | P0 | P0 | Allocation Diagnostics、Verification、Result Dump、Comparator Tests |
| `e717442` | P1 | P1 | Generic Dataset Preparation、Fixture、Manifest、Unit Tests |
| `530f18f` | P2 | P2 | Double-buffered Pipeline、Slot Ownership、I/O Coordination |
| `d0584fd` | P3 | P3 | Scheduler Matrix、Worker Tests、Failure Injection |
| `a43a14e` | P4 | P4 | Integration Review、Resource Management、Binary Format Hardening |
| `5bf5eea` | Automation (no ID) | Automation | Experiment Framework、Process Supervision、Result Collection |
| `a7016d0` | D01–D08 (group) | DEEP Preparation | 大規模 Dataset Preparation 初期實作 |
| `3845b7c` | D01–D08 (group) | DEEP Preparation | DEEP Preparation Workflow 擴充 |
| `4e430ea` | D01–D08 (group) | DEEP Preparation | DEEP Preparation 整合與驗證 |
| `e827470` | R01–R05 (group) | DEEP Validation | CUDA Fixture、Exact-search Benchmark 與 Profiling |
| `df63b33` | R01–R05 (group) | DEEP Hardening | Download Recovery、Process Supervision、FAISS Progress、Rolling Checkpoints |
| `a0a3871` | R01–R05 (group) | Final Review | Resource Budget、Validation 與 Deployment Documentation |

上述 Contribution 為各 Commit 的功能摘要，而非逐字引用 Git Commit Messages。

完整 Commit History 可透過以下方式查閱：

```bash id="2o2xc0"
git log --reverse --oneline \
    bb1880141775e4cce390abf9bc87fed4471a0cde..a0a3871
```

檢查個別階段的新增及修改檔案：

```bash id="2ffmm4"
git show --stat <commit>
git show <commit> -- apps/vsearch
```

### 9.2 Final Source Code Organization

以下為最終 Baseline Implementation 的主要新增及修改檔案。原始 Repository 中未修改的 Backend Files 不在此重複列出。

```text id="ioztmr"
apps/vsearch/
|
|-- Core Search and Data Access
|   |-- vsearch.cu
|   |-- data.h
|   |-- pages.h
|   |-- read_vram.h
|   |-- read_uring.h
|   `-- host_staging.h
|
|-- Diagnostics
|   |-- allocation_diagnostics.h
|   |-- diagnostics.h
|   `-- compare_results.py
|
|-- Pipeline
|   |-- pipeline_cuda.cuh
|   |-- pipeline_schedule.h
|   |-- pipeline_worker.h
|   `-- uring_coordinator.h
|
|-- Dataset Preparation
|   |-- prepare_dataset.py
|   |-- prepare_deep.py
|   |-- deep_io.py
|   |-- deep_truth.py
|   `-- deep_exact.cu
|
|-- Tests
|   |-- test_compare_results.py
|   |-- test_prepare_dataset.py
|   |-- test_pipeline.cpp
|   |-- test_formats.cpp
|   `-- test_prepare_deep.py
|
`-- experiments/
    |-- suite.py
    |-- common.py
    |-- common.sh
    |-- workloads.py
    |-- collect_results.py
    |-- prepare_queries.py
    |-- sample_memory.py
    |-- test_experiments.py
    |-- deep_scalability.example.json
    |-- run_*.sh
    `-- README.md
```

### 9.3 Documentation Organization

本專案將文件依照功能重新整理，而非完全依照 Commit Timeline 拆分。

| Document | Contents |
|---|---|
| `README.md` | 專案概覽、Baseline Modes 與文件入口 |
| `IMPLEMENTATION.md` | 原始架構、實作修改、設計理由與 Source References |
| `DATASET.md` | Dataset Sources、Preparation、Ground Truth、Index Construction |
| `USAGE.md` | Build、Deployment、Runtime Configuration、操作指令 |
| `EXPERIMENTS.md` | Validation Results、Experiment Methodology、Benchmark Results |

歷史 Commit 與原始實驗紀錄仍作為 Implementation Provenance 保留。

本文件對應的程式實作終點為 `a0a3871`；後續 Documentation-only Commits 不改變上述 Baseline Implementation 的版本定義。