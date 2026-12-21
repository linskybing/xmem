# 指標怎麼量（xmem-opt）

本文列出 `xmem-opt-notes.md` 和各腳本裡的每個數字是怎麼得到的：在哪裡量、用什麼公式、有什麼限制。
程式位置以 `apps/vsearch/` 為根目錄。

## 1. vsearch 本身輸出的指標

每次執行時，vsearch 在 stdout 對每個量測批次印一行，最後印一行 `summary`。欄位定義寫在 `vsearch.cu` 開頭的註解（第 32–43 行），計算在 `run_measurements`（`vsearch.cu` 約第 290–350 行）。

### 量測範圍

- 前 `VSEARCH_WARM` 批是暖身，不計入。從第 `WARM` 批開始計時（`metrics.start()`），量 `VSEARCH_BATCHES` 批。
- `start()` 同時在 stderr 印 `window_start_epoch`（系統時鐘，秒），讓別的程式（例如 membw）的取樣可以對齊這段時間。
- 所有時間都用主機的 steady clock（`now_ms()`），每段結束前都會等 GPU 做完（`cudaDeviceSynchronize` 或等 stream）。

### 每批一行

| 欄位 | 怎麼量 |
|---|---|
| `search_ms` | FAISS search 的時間（查詢已在 VRAM）。uring、gpu 用主機時鐘量（V2 時在 `pipeline_cuda.cuh` 第 119–127 行）；只有 xcache 用 GPU event 量 FAISS 在 GPU 上的時間（`opt/xcache.cuh` 第 250 行），因為它的 search 和讀取在不同 stream 上重疊 |
| `pages_ms` | 候選 id 傳回主機、算出要讀哪些頁（`make_plan`）、頁表和 offset 傳回 VRAM。xcache 不做這步，固定是 0 |
| `read_ms` | 該 arm 的讀取，從開始讀到資料能被 kernel 使用為止（uring：staging 的 H2D 複製完成；gpu：必要時加 GPU write flush；xcache：fetch + flush + rerank 都算在這裡）。**xcache V2 的起點是 fetch 排進佇列的時間**，而 fetch 在 GPU 上要等同一批的 search 結束才開始（`opt/xcache.cuh` 的 `cuStreamWaitEvent`），所以它含等待 search 的時間，可能比每批間隔還長，不能直接跟 uring 的 read 比 |
| `rerank_ms` | 精確 rerank kernel，加上前 10 名傳回主機。xcache V1 只算傳回主機這部分；xcache V2 是 0（rerank 已算進 read） |
| `total_ms` | 這一批從開始到結束 |
| `latency_ms` | 從「到達」到結束。closed loop（`VSEARCH_QPS=0`）時到達時間約等於開始時間；V2 有兩批同時在跑，一批的延遲會包含排在前一批後面等待的時間，所以 V2 的 p50 比 V1 大，QPS 卻比較高 |
| `pages` | 這一批讀的不重複頁數（xcache：真的從 SSD 讀的頁數，命中快取的不算） |
| `drive_bytes`、`host_bytes` | 見下面的 §1.3 |
| `recall_id`、`recall_tie` | 這批的平均 recall@10，見下面的 §1.4 |

### `summary` 那一行

格式：`summary arm place batch R nprobe batches queries seconds qps p50 p99 p999 (每段的 p50 p99 ×4) pages_per_batch drive_B/q host_B/q recall_id recall_tie check_bad`

- **`seconds`**：從 `start()` 到最後一批做完的實際經過時間。它包含計算 recall 和寫 dump 的時間，所以會略大於各段時間的總和。
- **`qps`** = 量測的查詢數（批數 × `VSEARCH_BATCH`）÷ `seconds`。腳本裡說的 QPS 都是這一欄（`$10`）。
- **`p50`、`p99`、`p999`**：每批 `latency_ms` 的百分位數（`bench/latency.h` 的 `summarize`），是**批次**延遲，不是單一查詢的延遲。
- **每段的 p50/p99**：分別是 `search`、`pages`、`read`、`rerank` 這四段時間的百分位數。筆記裡的「read」指 read 段的 p50。
- **`pages_per_batch`** = 總頁數 ÷ 批數。
- **`drive_B/q`、`host_B/q`** = 總 bytes ÷ 查詢數。
- **`check_bad`**：最後一批最多抽 8 個候選，比對它在 VRAM 的向量和直接從 SSD `pread`（O_DIRECT）讀到的 bytes，不同的個數就是 `check_bad`。0 表示一致；-1 表示沒檢查。大於 0 時程式以 exit status 1 結束。

### 1.3 `drive_bytes` 和 `host_bytes`（帳面數字，不是硬體計數器）

由程式自己累加（學長在 commit `845ccae` 加的），**不是**從 SSD 或記憶體控制器讀出來的計數。

- **`drive_bytes`**：從 SSD 讀的 bytes = 讀的頁數 × 4096（`read_gpu.cuh` 第 53 行；uring 在 `read_uring.h` 第 71 行）。xcache 只算真的發給 SSD 的讀取。
- **`host_bytes`**：資料經過主機記憶體的 bytes（`host_staging.h` 開頭的註解）。
  - uring Pages：SSD 寫進主機（1×）＋ H2D 複製時讀出（1×）= **2 × 頁 bytes**
  - uring Records：SSD 寫進主機（1×）＋ 挑出向量時的讀和寫 ＋ 複製時的讀，約 **頁 bytes ＋ 3 × 向量 bytes**
  - gpu、xcache、vram：**0**，資料不經過主機記憶體。

### 1.4 Recall

定義在 `recall.h` 開頭：

- **`recall_id`**：|回傳的前 10 名 ∩ 真正的前 10 名| ÷ 10，用 id 比對。
- **`recall_tie`**：如果回傳的鄰居距離和真正第 10 名的距離差在 `VSEARCH_TOL`（相對誤差 1e-5）以內，也算對。這是為了處理同距離的重複向量。

真值檔是 `gt10M-top100.bin`（10M）或 `truth-100000000/data`（100M）。

### 1.5 xcache 額外印的計數（stderr）

```
vsearch: xcache l1_hits=… l2_hits=… ssd_reads=… ssd_writes=… retries=…
```

- 數值從 xmem cache 內建的計數器（`xmem::counters`）讀出，取「結束時 − 開始時」的差值，**包含暖身批次**（`opt/xcache.cuh` 第 450 行）。
- **`ssd_writes`**：每一批都會檢查這個值。只要它有變動，程式就立刻停止，這是「沒有寫入 SSD」的保證之一。
- **`retries`**：rerank 時 `try_page` 找不到頁（頁被逐出），整批重做的次數。

## 2. 腳本算出來的指標

### 2.1 中位數（E16、twossd、mempressure）

每個設定跑 `REPS` 次（通常 3 或 5 次），**不同設定交錯著跑**（第 1 輪跑完全部設定，再跑第 2 輪），用來降低時間漂移的影響。表格裡的 QPS、p50、p99、read 都是各輪 `summary` 值的**中位數**（Python 的 `statistics.median`；`twossd.sh` 第 148 行以後；`mempressure_report.py` 第 89–103 行）。

### 2.2 逐筆比對（正確性）

- 跑 vsearch 時設 `VSEARCH_RESULT_DUMP=檔案`，把每個查詢的前 10 名 id 和距離寫出來。
- `compare_results.py 參考檔 新檔` 會比對每一批、每個查詢、每個位置的 id 和距離，印出 `PASS` 或 `FAIL`，還有第一個不同的地方。
- 參考檔用 E16 的 `e16-dump-10M-vram-V1-pages.tsv`（10M，資料全部在 VRAM 的版本）或 `e16-dump-100M-uring-V1-pages.tsv`（100M）。

### 2.3 資料沒被改過（A0 和每次實驗結束時）

```sh
sudo cmp -n 4096000000 /dev/<分割區> ~/deps/data/deep10M.packed            # sn850x 那份，從 0 開始
sudo cmp -n 4096000000 -i 8589934592:0 /dev/<xmem 分割區> deep10M.packed   # 學長那份，從 8 GiB 開始
```

整份逐 byte 比對。實驗前後各做一次，兩次都要一致。

### 2.4 SSD 的 IOPS 上限（`bench/ssd io`，只讀）

```sh
XMEM_PART=<分割區> XMEM_QUEUES=8 XMEM_IO_BELL=batch build/bench/ssd io DEPTH SECONDS FIRST LEN
```

- 開 `DEPTH` 條 GPU 執行緒，每條同時只有一個 4 KiB 讀取在飛。讀的頁在 `[FIRST, FIRST+LEN)` 之間均勻隨機選，先暖身 2 秒，再量 `SECONDS` 秒（`bench/ssd.cu` 第 10–21 行）。
- 輸出 CSV：`page,depth,first,len,seconds,reads,iops,p50_us,p99_us,p999_us,errors`。**`iops` = 量測期間完成的讀取數 ÷ 秒數**；延遲是單次讀取從拿到 command id 到完成的時間，用 GPU 的 global timer 量。
- `XMEM_IO_BELL=batch`：每個 warp 一批請求只寫一次 doorbell，跟 xcache 的寫法相同。
- 實測（12/18）：`xmem-sn850x` depth 256 約 709K；`xmem` depth 32 / 256 / 504 = 291K / 622K / 730K。

### 2.5 讀取速率與 uring 的理論上限（推算，不是量測）

- **每秒讀的頁數** = QPS ÷ `VSEARCH_BATCH` × `pages_per_batch`。
  - 例：uring D：22,061 ÷ 100 × 5,979 ≈ 132 萬頁/s。
- **QPS 上限** ≈ 兩顆碟的 IOPS 總和 ÷ 每批頁數 × 每批查詢數。
  - 例：(709K + 730K) ÷ 5,979 × 100 ≈ 24,100。
- 這個上限假設 SSD 完全吃滿、search 完全被重疊掉。上限用的 IOPS 是 GPU 發出讀取時量到的，uring 走主機路徑的上限可能略有不同。

### 2.6 背景記憶體負載與 probe（`opt/membw.c`，mempressure）

membw 的做法（`opt/membw.c` 開頭的註解）：

- 開 `THREADS` 條執行緒，每條有兩塊自己的 `MB` MiB buffer（預設 256 MiB，遠大於 CPU cache），以 4 MiB 為單位來回 memcpy。
- 每複製 n bytes 就把計數加 **2n**（讀 n＋寫 n）。
- 所有執行緒都把 buffer 填好之後才開始計時。
- 每 `INTERVAL_MS`（100 ms）在 stderr 印一筆 `membw t=<系統時鐘> GBps=<這段時間的速率>`；結束時在 stdout 印整段平均 `mean_GBps`。
- **這是邏輯上的 memcpy 吞吐量**，不包含 write-allocate 的額外讀取和 cache 的影響，**不是 DRAM 硬體計數器**。

mempressure.sh 的三個階段：

| 階段 | 做什麼 | 得到 |
|---|---|---|
| B1 天花板 | 只跑 membw，綁在背景核心（`$ST`，vsearch 不用的核心），1/2/4/8/全部執行緒，各 5 秒 | 背景核心能做到的最大 GB/s |
| B2 校準（probe） | 每個背景負載級別下，再開一個 **4 執行緒、3 秒**的 membw 當 probe，綁在 vsearch 的核心（`$VS`）上 | `cal-probe-$T.mean`：在這個負載下，vsearch 的核心還能拿到多少 GB/s |
| C 加壓執行 | 每個級別開背景 membw，依序跑 uring、gpu、xcache（每輪換順序） | 各 arm 在負載下的 QPS |

- **背景 GB/s**：`mempressure_report.py` 依每次 vsearch 自己的量測時段（`window_start_epoch` 到 `window_start_epoch + seconds`）挑出落在時段內的 100 ms 取樣，再取平均（第 4–5 行、第 41 行），所以每個 arm 對應的是它自己執行那段時間的背景負載。
- **「vs lvl 0」** = 該級別的 QPS 中位數 ÷ 級別 0（沒有背景負載）的中位數 − 1。
- CPU 分配：`taskset` 把 vsearch 綁在實體核心 0–3（含 SMT），membw 用其餘的核心，所以兩者只搶記憶體頻寬，不搶 CPU。

### 2.7 nsys：kernel 時間與空隙

```sh
sudo nsys profile --run-as=root --trace=cuda,osrt --sample=none --cpuctxsw=none --gpu-metrics-devices=0 \
     --output=$HOME/apple/prof/<名稱> <vsearch 指令>   # 實際用過的參數，見 xmem-opt-notes.md
nsys stats --report cuda_gpu_kern_sum --format csv --force-export=true <檔案>.nsys-rep   # 每種 kernel 的總時間和次數
nsys stats --report cuda_gpu_trace   --format csv --force-export=true <檔案>.nsys-rep   # 每次 kernel 的開始時間和長度
```

- **fetch 和 rerank 的平均時間**：從 `cuda_gpu_trace` 篩出 `xcache_fetch` 和 `xcache_rerank` 兩種 kernel，把各自的 duration 取平均。
- **空隙**：上一批 rerank 結束（開始時間＋長度）到下一批 fetch 開始之間的時間，再取平均（awk 指令在本機的 `lch-handoff.md`，不在 repo 裡）。這段是 GPU 讀取管線閒著的時間。
- 必須加 `--run-as=root`：nsys 預設會用一般使用者身分執行程式，就打不開 `/dev/xmem`。
- **不要用 ncu** 量會發 NVMe 讀取的 kernel（`gpu_reads`、`gpu_pipe_reads`、`xcache_fetch`、`xcache_rerank`）：ncu 會重播 kernel，可能重複發出 NVMe 命令。

## 3. 安全檢查（每個腳本都有，不是效能指標）

| 檢查 | 怎麼做 |
|---|---|
| 分割區用 label 找 | `readlink -f /dev/disk/by-partlabel/xmem-sn850x`（nvme0／nvme1 每次開機可能對調） |
| 不在系統碟、沒有掛載 | `lsblk -s` 找出 `/` 底下所有的碟，目標碟不能在裡面；`lsblk -nro MOUNTPOINT` 要是空的 |
| 獨佔 | 整個執行期間持有 `mkdir /tmp/sky-box-lock`，任何情況結束都會釋放（`trap`） |
| NVMe 還活著 | 每次執行後讀 `/sys/class/nvme/nvme*/state`，出現 `dead`、`connecting`、`resetting` 就停 |
| 沒有寫入 | xcache 每批檢查 `SSD_WRITES`；實驗前後整份 `cmp` |
| 空值不算通過 | 每個值都要來自成功執行的指令，空字串直接停止 |
