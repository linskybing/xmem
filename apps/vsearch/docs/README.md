# Conventional Vector Search Baselines

本目錄為 xmem Vector Search 專案的 Conventional Baseline 實作與實驗文件。以原有 FAISS GPU IVF-PQ Search、Page Planning 與 FP32 Exact Reranking 為基礎，比較完整 Dataset 駐留 VRAM 與 CPU-mediated SSD Data Access，並新增 Double-buffered Pipeline。

**Implementation revision:** `a0a3871`（核心搜尋驗證版本 `a43a14e`；Experiment Automation `5bf5eea`）。原始參考版本為 `bb18801`。本 README 適用於 `apps/vsearch/`，不取代 Repository 根目錄的 xmem README。

## 1. Baseline Modes (P2)

| Mode | ARM | Placement | `VSEARCH_PIPELINE` |
|---|---|---|---:|
| Full VRAM | `vram` | packed | 1 |
| V0 Pages | `uring` | pages | 1 |
| V0 Records | `uring` | records | 1 |
| V1 Pages | `uring` | pages | 2 |
| V1 Records | `uring` | records | 2 |

V0 保留原始 Sequential Batch Scheduling；V1 使用兩個 Batch Slots、獨立 Device Destinations 與單一 I/O Coordinator，建立跨 Batch Compute–I/O Overlap 的機會。Pages 與 Records 為原始 Reader 已有的 Copy Modes，並非本專案新增。五種 Modes 共用搜尋與 Reranking Algorithm。

## 2. Task Status

| Task IDs | Scope | Status |
|---|---|---|
| P0–P4 | Diagnostics、Dataset Tools、Pipeline、Testing、Integration | Completed |
| D01–D08 | DEEP Dataset Development | Completed |
| R01–R05 | Dataset Review & Hardening | Completed |
| G01–G11 | Dataset Deployment & Validation | PASS |
| V01–V13 | Implementation Validation | PASS |
| E01–E13、E17 | Conventional Baseline Experiments | Completed |
| E14–E16 | Hardware Profiling & xmem Comparison | Pending team integration |

## 3. Key Results (E01–E13, E17)

測試環境：RTX 4070 SUPER、Ryzen 7 9850X3D、約 30 GiB Host RAM、NVMe SSD、CUDA 13.4、FAISS 1.16.1、liburing 2.15。下表為五次正式 Closed-loop Runs 的 Median QPS（B=100、R=60、nprobe=128）。

| Mode | Original DEEP10M (E01) | DEEP100M (E13) |
|---|---:|---:|
| Full VRAM | 32,692.4 | OOM |
| V0 Pages | 9,079.6 | 7,999.4 |
| V0 Records | 9,154.5 | 8,070.3 |
| V1 Pages | 12,583.6 | 13,323.6 |
| V1 Records | 12,721.7 | 13,477.5 |

- **E02:** DEEP10M Records Pipeline 相較 V0 Records 提升 38.97% Throughput。
- **E11:** Full-VRAM 在測試環境可容納 20M，但 30M 起出現 Full-vector Allocation OOM；SSD Modes 成功執行至 100M。
- **E12:** 六種 Dataset Prefixes 共 20 次 Cross-mode Exact Comparisons 全數通過，208 次 Sampled Candidate Comparisons 無 Byte Mismatch。
- **E13:** DEEP100M Records Pipeline 相較 V0 Records 提升約 67.00% Throughput，該組最高 median 為 13477.5 QPS。
- **E17:** DEEP100M large-batch 建議使用 E17-a V1 Records（14514.7 median QPS、ID Recall 97.25%）。E17-b V1 Pages 為本次最高觀察值（14609.3 median QPS），也是 E17 最大 matched pipeline speedup（1.7050×）。

原始 DEEP10M 與 Scalability Dataset 使用不同的 trained index，不應直接將跨欄差異歸因於 Dataset Size。以上不是調參後的全域最高 QPS，也不代表 Hardware Overlap 已經由 Profiling 證實。完整 Latency、Memory、I/O Sweeps 與限制見 [EXPERIMENTS.md](EXPERIMENTS.md)。

## 4. Quick Start (V12–V13, E01–E13)

先依 [USAGE.md](USAGE.md) Section 1 設定 CUDA、FAISS、liburing、CCCL 與 Python Environment，並與組員確認共享機器使用時段。以下使用既有部署路徑及已驗證 executable，無需重新安裝 kernel 或 driver。

```bash
core="$HOME/vsearch-baseline/final"
prep_src="$HOME/vsearch-baseline/datasets/deep-prep-tools"
app="$core/build/apps/vsearch/vsearch"
x="$core/apps/vsearch/experiments"
suite="$prep_src/apps/vsearch/experiments/run_all.sh"
scale="$HOME/vsearch-baseline/datasets/deep-scalability-v1/scalability.json"
export EXPERIMENT_PYTHON="$HOME/vsearch-baseline/.venv/bin/python"
export OMP_NUM_THREADS=2

# Preview only: no GPU benchmark or machine lock.
bash "$x/run_all.sh" --dry-run --profile quick correctness benchmark

# Quick correctness and performance smoke tests.
bash "$x/run_all.sh" --profile quick --max-runtime 1800 correctness benchmark

# Preview the six-prefix scalability experiments.
bash "$suite" scalability --dry-run --profile full \
    --app "$app" --scale-datasets "$scale"
```

Experiment Suite 自行取得 `/tmp/sky-box-lock`；不要在外層再次取得同一 Lock，也不要刪除他人的 Lock。手動 GPU/SSD 操作須遵守 [USAGE.md](USAGE.md) 的 Machine Reservation 規範。現有 Dataset 為唯讀共享資源，禁止任意覆寫或操作 Raw Partitions。

## 5. Shared Datasets (P1, D/R/G, E11–E13)

正式 Scalability Dataset 位於：

```text
/home/user/vsearch-baseline/datasets/deep-scalability-v1/
```

包含 DEEP10M、20M、30M、40M、50M、100M 六種 Nested Prefixes，共用 `packed/data`（40,960,000,000 bytes）、`queries/data` 與同一 Trained IVF-PQ Model。每種 Cardinality 有獨立 Index 與 Ground Truth，使用 `scalability.json` 選擇正確 Byte Range 與 Artifacts。E01–E10 則使用 `$HOME/deps/data` 的原始 DEEP10M。

建置流程、格式與共享方式見 [DATASET.md](DATASET.md)。不需要為重現既有實驗重新下載或訓練資料。

## 6. Documentation

| Document | Content |
|---|---|
| [IMPLEMENTATION.md](IMPLEMENTATION.md) | 原始架構、P0–P4、Pipeline、Tests、Source References 與 Commit History |
| [DATASET.md](DATASET.md) | Dataset Provenance、P1、D/R/G Tasks、Ground Truth、Index 與建置流程 |
| [USAGE.md](USAGE.md) | Environment、Build、Runtime Parameters、Correctness 與重現指令 |
| [EXPERIMENTS.md](EXPERIMENTS.md) | V01–V13、E01–E17、實驗數據、分析與 Raw Data Locations |
| [experiments/README.md](../experiments/README.md) | Experiment Suite 詳細操作與參數 |

正式實驗紀錄保存在 `$HOME/vsearch-baseline/experiments/`，每個 Session 保留 Raw Logs、設定、版本資訊及 CSV Reports。Task IDs 沿用原始計畫；E14–E16 仍待團隊整合，E17 已完成 DEEP100M large-batch 與組合 I/O 參數比較。
