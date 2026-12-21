# xmem-opt 版本紀錄

本機維護的工作紀錄：每一版改了什麼、怎麼驗證、量到什麼數字。程式碼在 `xmem/` 的 `xmem-opt` 分支（以 Jessie 的 `baseline` 為底），用 bundle 傳到 sky-desktop 的 `~/apple/xmem-opt` 編譯執行。

更新規則：每次 commit／打包新 bundle 就在「版本」表加一列，並在下面補上細節和量測結果。數字一律註明是單次還是多輪平均。

12/17 改寫了 `xmem-opt` 的 8 個 commit（作者改為 AppleChen17、移除 co-author 行；檔案內容與時間不變），本文的 commit hash 已換成改寫後的新值。舊的 bundle 檔（`xmem-opt-*.bundle`）裡是改寫前的 hash：`90eeb77`→`09be7b2`、`1fc4c8b`→`8525734`、`58927a3`→`45a7e0c`、`78ec706`→`32fd9a6`、`45c5a67`→`0581c57`、`bfb19e6`→`cac5ad8`、`27f4c1f`→`3bab41a`、`75bc87e`→`355393e`。

---

## 版本

| 版本 | commit | bundle（SHA-256 前 12 碼） | 內容 | 狀態 |
|---|---|---|---|---|
| base | `38cb8d3` | `xmem-baseline-38cb8d3.bundle`（`53f4e71a118`） | Jessie 的 baseline + 學長的 gpu 卡死修正（system fence、`st.mmio` doorbell） | 對照組，在 `~/apple/xmem-baseline` |
| v1 | `09be7b2` | `xmem-opt-gpupipe.bundle`（`b2dac42028f8`） | gpu arm 支援 `VSEARCH_PIPELINE=2`（流水線） | 已驗證 |
| v2 | `8525734` | （已刪，被 v3 取代） | 新 arm `xcache`：xmem 頁面快取 | 被 v3 修正 |
| v3 | `45a7e0c` | `xmem-opt-xcache2.bundle`（`fc33f78b6bf1`） | xcache：快取 slot 數至少 2 × BATCH × R（design.md 的 Cursor 規則） | 已驗證 |
| v4 | `32fd9a6` | `xmem-opt-xcache3.bundle`（`06d3561a170e`） | xcache 支援 `VSEARCH_PIPELINE=2`（快取 + 流水線） | 已驗證（10M、100M） |
| v5 | `0581c57` | `xmem-opt-v5.bundle`（`eb3c1d0b1a24`） | 讀取 stream 高優先權（`VSEARCH_READ_PRIORITY`，預設 high）；xcache fetch 執行緒數（`VSEARCH_FETCH_THREADS`） | 已量測（100M）：優先權無效；fetch 2048 最佳 |
| v6 | `cac5ad8` | `xmem-opt-v6.bundle`（`b856a08d81fc`） | xcache V2：rerank 一結束就送出下一批 fetch（補上 nsys 看到的 0.28 ms SSD 閒置） | 已量測：100M 只 +0.25%（預期 +3% 落空）；10M fetch 2048 達 17,044 |
| v7 | `3bab41a` | `xmem-opt-v7.bundle`（`bf81f548edfb`） | `VSEARCH_FETCH_THREADS` 預設 2048（0 = 每候選一個） | E16 正式成績用這版 |
| v8 | `355393e` | `xmem-opt-v8.bundle`（`cb809f8c81c5`） | xcache V2：下一批 fetch 直接排在 GPU 上，緊接在 rerank 之後（`VSEARCH_XCACHE_CHAIN=gpu`，預設；`host` = v7 行為） | 已量測：正確但無增益（10M +0.07%、100M +0.2%） |

| v9 | `63bb0fa` | `xmem-opt-v9.bundle` | xcache 支援多碟（`XMEM_PART=A,B`，同偏移的複製佈局） | 單碟逐筆比對一致 |
| v10–v11 | `ad29187`、`021caa3` | `xmem-opt-v11.bundle`（`4aa4bcf11483`） | `opt/membw.c`、`opt/mempressure.sh`、`opt/mempressure_report.py`：記憶體壓力實驗 | 已量測（見 100M 段落後的「記憶體壓力實驗」） |
| v12 | `5987d47` | `xmem-opt-v12.bundle`（`af59cf6396f2`） | `VSEARCH_FIRSTS`：各碟不同偏移（uring、xcache）；`opt/twossd.sh` | code review 前 |
| v13 | `9af4f5b` | `xmem-opt-v13.bundle`（`93608982d0a3`） | code review 修正：安全檢查遇到空值或指令失敗就停、A1 加 depth 504、記憶體與 membw 存活檢查、membw 分塊計數 | 已量測（兩顆 SSD，10M） |
| v14 | `ba12f0a` | `xmem-opt-v14.bundle`（`9fff0833286d`） | `twossd.sh` 可設定 `CFGS`（每組含深度）、`SKIP_A2` | 已量測（uring 深度與 ring 數） |
| v15 | `e295218` | `xmem-opt-v15.bundle`（`8c63ba27e9d7`） | `mempressure.sh` 加 `DATASET=100M` | 已量測（100M 記憶體壓力） |
| v16–v17 | `c6a19dd`、`1564b78` | `xmem-opt-v17.bundle`（`9ccf7a4c0ad4`） | `copy100m_xmem.sh`（有保護的 100M 複製到 `xmem` 16 GiB）、`twossd.sh` 加 `DATASET=100M`；v17 修正護欄雜湊檢查 | 已量測（100M 兩顆 SSD） |
| v18 | `23da68e` | `xmem-opt-v18.bundle`（`75b1432ee038`） | `twossd.sh` 每組設定可帶 `VSEARCH_FETCH_THREADS`、`VSEARCH_READ_PRIORITY`；表格加 search、pages | 已量測（fetch 1024 +3.4%） |
| v19 | `c5bb2a1` | `xmem-opt-v19.bundle`（`17eba1d9b699`） | `VSEARCH_FETCH_BLOCK`；A2 也比對帶參數的設定 | 已量測（block 大小無幫助；fetch 1024 重現 +3.6%） |
| v20 | `9c44818` | `xmem-opt-v20.bundle` | xcache V2：`VSEARCH_FETCH_OVERLAP=2\|3`（各批 fetch 可重疊，預設 0 = 關）；`twossd.sh` 加 A3（105 批逐筆比對）；`opt/test_overlap.sh`（排程的模擬測試） | 已量測（10M 兩顆 SSD）：重疊 3 批 +8.4%（p50 +33%），重疊 2 批 −5.3% |
| v21 | `844fed4` | `xmem-opt-v21.bundle` | `twossd.sh` 加 `DATASET=20M\|30M\|40M\|50M`：讀兩顆碟上 100M 副本的前段（不寫資料），用 Jessie 的 index 與 ground truth；recall 跟 E13 不同就停 | 已量測（兩顆 SSD，xcache 對 uring 4 ring）：30M +11.8%、40M +8.9%、50M +7.3%；重疊 3 批 +24.3% / +20.6% / +15.3% |
| v22 | `cb6e54f` | `xmem-opt-v22.bundle` | `twossd.sh` 加 `LOADS="none ram cpu both max"`：忙碌主機實驗（背景搶 RAM 頻寬、搶 vsearch 的 CPU、或兩者），兩顆 SSD；`cpusample.py` 量 vsearch 測量區間內的 CPU 時間與等 CPU 的時間；`busyhost_report.py` 出表。不設 `LOADS` 時行為不變；vsearch 程式沒改 | 已量測（10M、30M）：搶 CPU 時 uring −57% / −62%，xcache −37% / −30%；每查詢 CPU 時間少 67% / 61% |
| v23 | `ba19055` | `xmem-opt-v23.bundle` | xcache 加 `VSEARCH_L2_PAGES`（xmem 的主機記憶體層 L2，預設 0 = 關）；`twossd.sh` 加 `L2EXP=1`（L2 實驗的設定組） | 30M、L1 256 MiB 在 `VSEARCH_XCACHE_CHAIN=gpu` 下停住（rerank 前頁被擠出）→ v24 |
| v24 | `591a215` | `xmem-opt-v24.bundle`（`d926b02f7887`） | `twossd.sh` 每組設定可帶 `VSEARCH_XCACHE_CHAIN`；`L2EXP` 的小 L1 設定改用 `host`；cache 表加 `refetch` 欄。12/21 推上 GitHub（含 Jessie 的 demo 合併 `1ef478d`） | 已量測（一顆 SSD；10M–100M 掃描、10M／30M 忙碌主機） |

### v8 的動機：離 SSD 上限還有多遠（E16 數字）

| | 測量期間讀了幾頁 | 時間 | 實際每秒讀幾頁 |
|---|---|---|---|
| 10M xcache V2 | 412,050 | 0.587 s | 約 70.2 萬 |
| 100M xcache V2 | 550,560 | 0.775 s | 約 71.1 萬 |
| 10M uring V2 Records | 597,940 | 0.821 s | 約 72.8 萬 |
| 100M uring V2 Records | 599,790 | 0.816 s | 約 73.5 萬 |

SSD 觀察到最快約 73.7 萬頁/秒（profile 裡 fetch kernel）。uring 已用到 99.7%，xcache 只有 95–96%（批次間 0.24 ms SSD 閒置）。用滿 SSD 的上限：10M 約 17,900 QPS（目前 17,031，95.2%），100M 約 13,400 QPS（目前 12,911，96.4%）。v8 要拿回這 4–5%。

### v8 量測（5 輪中位數，E16 設定；12/17）

| 版本 | 10M QPS | 100M QPS |
|---|---|---|
| uring V2 Records | 12,161 | 12,238 |
| xcache V2 chain=host（v7） | 17,036 | 12,901 |
| xcache V2 chain=gpu（v8） | 17,048（+0.07%） | 12,928（+0.2%） |

逐筆比對（10M 對 vram、100M 對 uring V1 Pages）全部一致；30 次執行 recall 一致、`bad=0`。

- **預測又落空**（第二次：v6 預測 +3% 得 +0.25%，v8 預測 +4–5% 得 +0.2%）。
- 已確認：fetch kernel 內部 SSD 已滿速（profile：5,940 頁 / 8.06 ms ≈ 73.7 萬頁/秒）；profile 中「fetch ÷（fetch + rerank + 空隙）」≈ 96.4%，與實測達成率吻合。
- 但把下一批 fetch 提前排到 GPU 上沒有效果，模型漏了東西。兩種可能：(1) 沒有 profiler 時空隙本來就小，0.24 ms 多半是 profiler 開銷，與 uring 的 3.5% 差距來自快取路徑每次缺頁的額外成本或每批尾端在飛讀取變少；(2) GPU 上的空隙縮小了，但下一批 fetch 因與複製、search 重疊而等量變慢。需要 v8 的 nsys 錄影區分。
- 結論：讀取速度剩下最多約 3–4% 的空間，兩次都沒拿到；要明顯變快只能減少讀取頁數（依 IVF 叢集重排資料）。
- 建議把預設改回 `host`（保留缺頁重讀的安全網），`gpu` 留作實驗選項。

---

## 最終成績：E16（v7 binary，5 輪中位數，照 Jessie 的實驗定義；12/17）

設定照 `EXPERIMENTS.md` §1：`OMP_NUM_THREADS=2`、B=100、R=60、nprobe=128、warm 5、measured 100、QPS=0、depth 256、rings 1、chunk 1024、fixed 0；每次 run 的 batch percentiles 再取 5 輪中位數。同一顆 `xmem-sn850x`、同一段資料範圍、5 輪交錯。xcache 用預設 fetch 2048、快取 4 GiB。**基準是 Jessie 最好的模式 uring V2 Records。**原始資料：sky-desktop `~/apple/logs/e16.txt`、`e16-*.log`、`e16-dump-*`。

### DEEP10M

| 版本 | QPS | 相對 uring V2 Records | p50 ms | p99 ms | read ms | 每批讀 SSD 頁數 | 主機記憶體 B/查詢 |
|---|---|---|---|---|---|---|---|
| vram（上限） | 32,690 | +168.4% | 3.05 | 3.10 | 0 | 0 | 0 |
| uring V1 Pages | 8,782 | −27.9% | 11.34 | 14.23 | 8.28 | 5,979 | 489,836 |
| uring V1 Records | 8,849 | −27.4% | 11.24 | 16.46 | 8.18 | 5,979 | 313,998 |
| uring V2 Pages | 12,034 | −1.2% | 16.56 | 17.37 | 8.26 | 5,979 | 489,836 |
| **uring V2 Records（基準）** | **12,181** | 基準 | 16.33 | 17.12 | 8.15 | 5,979 | 313,998 |
| gpu V1 | 8,878 | −27.1% | 11.21 | 16.27 | 8.13 | 5,979 | 0 |
| gpu V2 | 12,143 | −0.3% | 16.40 | 17.06 | 8.19 | 5,979 | 0 |
| xcache V1 | 11,758 | −3.5% | 8.57 | 10.78 | 5.80 | 4,120 | 0 |
| **xcache V2** | **17,031** | **+39.8%** | 11.69 | 16.21 | 5.81 | 4,120 | 0 |

### DEEP100M（vram 會 OOM，不跑）

| 版本 | QPS | 相對 uring V2 Records | p50 ms | p99 ms | read ms | 每批讀 SSD 頁數 | 主機記憶體 B/查詢 |
|---|---|---|---|---|---|---|---|
| uring V1 Pages | 7,565 | −38.3% | 13.21 | 14.52 | 8.21 | 5,998 | 491,350 |
| uring V1 Records | 7,609 | −37.9% | 13.13 | 16.06 | 8.14 | 5,998 | 314,790 |
| uring V2 Pages | 12,080 | −1.4% | 16.46 | 16.95 | 8.21 | 5,998 | 491,350 |
| **uring V2 Records（基準）** | **12,254** | 基準 | 16.21 | 16.79 | 8.10 | 5,998 | 314,790 |
| gpu V1 | 7,592 | −38.0% | 13.15 | 13.73 | 8.15 | 5,998 | 0 |
| gpu V2 | 11,649 | −4.9% | 17.06 | 17.58 | 8.54 | 5,998 | 0 |
| xcache V1 | 8,158 | −33.4% | 12.55 | 17.42 | 7.88 | 5,506 | 0 |
| **xcache V2** | **12,911** | **+5.4%** | 15.74 | 16.51 | 7.87 | 5,506 | 0 |

### 正確性

- 逐筆完全比對（`compare_results.py`，照 V10–V11：warm 2、10 批）：7 組全部 `exit=0`，最大距離誤差 0。10M 以 vram 為參考（uring V2 Records、gpu V2、xcache V1、xcache V2），100M 以 uring V1 Pages 為參考（uring V2 Records、gpu V2、xcache V2）。
- 效能測試 85 次：recall 全部一致，`bad` 合計 0，`ssd_writes=0`，10M 資料比對未變。

### 摘要

| 比較 | 10M | 100M |
|---|---|---|
| xcache V2 對 uring V2 Records | +39.8%，p50 −28.4% | +5.4%，p50 −2.9% |
| xcache V2 對 uring V2 Pages | +41.5% | +6.9% |
| xcache V1 對 uring V1 Records（都沒流水線） | +32.9%，p50 −23.8% | +7.2%，p50 −4.4% |
| gpu V2 對 uring V2 Records（只換讀取路徑） | −0.3% | −4.9% |
| 從今天起點 gpu V1 到 xcache V2 | +91.8% | +70.1% |

- 跟 Records 比，100M 的差距從 +6.9%（對 Pages）縮小為 +5.4%，跟預期一致。
- 只換讀取路徑（gpu）不會更快：所有讀法都卡在同一顆 SSD（約 70 萬 IOPS）。xmem 的效益來自快取省下的讀取（10M −31%、100M −8%），以及完全不經主機記憶體（uring Records 仍約 31 萬 B/查詢）。
- 100M 已到吞吐量下限：100 批 × 5,506 頁 ÷ 約 71 萬 IOPS ≈ 0.78 s，實測 100 批約 0.775 s。整個實驗的時間就是 SSD 把不同的頁各讀一次的時間。

---

## v7 3 輪結果（E16 之前，已被 E16 取代；12/17）

共同設定：B=100、R=60、nprobe=128、warm 5、measured 100、depth 256、8 組佇列、`xmem-sn850x`、closed loop。V1 = `VSEARCH_PIPELINE=1`，V2 = `VSEARCH_PIPELINE=2`；xcache 用預設 fetch 2048、快取 4 GiB。
欄位：QPS、延遲 p50 / p99（ms）、各階段 p50（ms）、每批從 SSD 讀的頁數、每查詢經主機記憶體的位元組。

### DEEP10M（E01 workload，原始 index）

| 版本 | QPS | 相對 uring V2 | p50 | p99 | search | pages | read | rerank | 每批頁數 | 主機記憶體 B/查詢 |
|---|---|---|---|---|---|---|---|---|---|---|
| vram（上限） | 32,707 | +171.9% | 3.05 | 3.09 | 2.74 | 0.237 | 0.00 | 0.079 | 5,979 | 0 |
| uring V1 | 8,782 | −27.0% | 11.34 | 13.40 | 2.74 | 0.235 | 8.28 | 0.084 | 5,979 | 489,836 |
| uring V2（Jessie，基準） | 12,029 | 基準 | 16.55 | 17.37 | 2.75 | 0.225 | 8.26 | 0.074 | 5,979 | 489,836 |
| gpu V1 | 8,874 | −26.2% | 11.21 | 16.42 | 2.77 | 0.237 | 8.15 | 0.055 | 5,979 | 0 |
| gpu V2 | 12,152 | +1.0% | 16.38 | 16.96 | 2.79 | 0.213 | 8.18 | 0.060 | 5,979 | 0 |
| xcache V1 | 11,755 | −2.3% | **8.57** | 10.94 | 2.77 | 0.000 | 5.80 | 0.009 | 4,120 | 0 |
| **xcache V2** | **17,027** | **+41.6%** | 11.66 | 16.00 | 2.91 | 0.000 | 5.83 | 0.024 | 4,120 | 0 |

### DEEP100M（Jessie 的 deep-scalability-v1；vram 會 OOM，不跑）

| 版本 | QPS | 相對 uring V2 | p50 | p99 | search | pages | read | rerank | 每批頁數 | 主機記憶體 B/查詢 |
|---|---|---|---|---|---|---|---|---|---|---|
| uring V1 | 7,560 | −37.2% | 13.20 | 17.31 | 4.65 | 0.238 | 8.22 | 0.084 | 5,998 | 491,350 |
| uring V2（Jessie，基準） | 12,043 | 基準 | 16.50 | 17.07 | 4.67 | 0.216 | 8.25 | 0.073 | 5,998 | 491,350 |
| gpu V1 | 7,570 | −37.1% | 13.18 | 16.46 | 4.68 | 0.238 | 8.18 | 0.056 | 5,998 | 0 |
| gpu V2 | 11,628 | −3.4% | 17.11 | 17.55 | 4.70 | 0.213 | 8.55 | 0.065 | 5,998 | 0 |
| xcache V1 | 8,123 | −32.6% | **12.62** | 16.69 | 4.69 | 0.000 | 7.93 | 0.011 | 5,506 | 0 |
| **xcache V2** | **12,804** | **+6.3%** | 15.92 | 16.77 | 5.00 | 0.000 | 7.95 | 0.027 | 5,506 | 0 |

39 次執行：recall 全部一致（10M 0.9582 / 0.9583、100M 0.9725 / 0.9732），`bad` 合計 0，`ssd_writes=0`，10M 資料整份比對未變。3 輪之間差距都在 0.5% 以內。原始 log：sky-desktop `~/apple/logs/v7*`。

### 重點

- 從今天起點 gpu V1 到 xcache V2：10M +91.9%（8,874 → 17,027），100M +69.1%（7,570 → 12,804）。
- 同樣沒流水線（V1）時：xcache V1 比 uring V1 快 33.9%（10M）、7.4%（100M），延遲是 SSD 版本中最低。
- 有流水線（V2）時：xcache V2 比 uring V2 快 41.6%（10M）、6.3%（100M）；gpu V2 與 uring V2 相當（+1.0% / −3.4%）。
- 10M 與 100M 的差距來自快取能省的讀取：10M 每批 −31% 頁數，100M 只 −8%；兩者都受 SSD 約 70 萬 IOPS 限制。
- xmem 三個版本經主機記憶體的流量都是 0；uring 約 49 萬 B/查詢（12K QPS 下約 5.9 GB/s）。
- 跟 Jessie E13 比要注意：她的 100M V0 是 7,999（系統碟上的檔案），我們的 uring V1 是 7,560（sn850x raw 分割區），不同顆碟，不能直接比。

### 各版本數值總表（歷次量測的 QPS；報告與交接以「最終成績：E16」一節為準）

| 版本 | 設定 | 10M | 100M | 每查詢經主機記憶體 | 備註 |
|---|---|---|---|---|---|
| base | uring V0（Jessie） | 8,764（3 輪） | — | 約 49 萬 B | |
| base | **uring V2（Jessie，基準）** | 12,006 – 12,039（3 輪） | 12,048 – 12,059（3 輪） | 約 49 萬 B | |
| base | gpu V0 | 8,891（3 輪） | — | 0 | 今天的起點 |
| base | vram | 32,763（3 輪） | OOM（Jessie E13） | 0 | 上限：整份放 VRAM |
| v1 | gpu V2 | 12,141 – 12,165（3 輪） | 11,606 – 11,636（3 輪） | 0 | 100M 比 uring 慢約 3.5% |
| v3 | xcache V1 | 11,789（3 輪） | — | 0 | 延遲最低（10M p50 8.6 ms） |
| v4 | xcache V2（fetch 每候選一個） | **15,275（3 輪）** | 12,052（3 輪） | 0 | 10M 比 uring V2 快 27% |
| v5 | xcache V2，fetch 512 | — | 12,308（2 輪） | 0 | |
| v5 | xcache V2，fetch 2048 | — | 12,799（3 輪） | 0 | 100M 比 uring V2 快 6.1% |
| v6 | xcache V2，fetch 約 6,000 | 15,363（2 輪） | — | 0 | |
| v6 | **xcache V2，fetch 2048** | **17,044（2 輪）** | **12,831（2 輪）** | 0 | 10M 比 uring V2（12,042）快 41.5%；100M 比 uring V2（12,065）快 6.3% |
| v6 | xcache V2，fetch 3072 | — | 12,834（2 輪） | 0 | search 回升到 6.7 ms |
| v6 | xcache V2，fetch 4096 | — | 12,295（2 輪） | 0 | search 8.2 ms，超過 read |

recall：10M 全部 0.9582 / 0.9583；100M 全部 0.9725 / 0.9732；所有執行 `bad=0`、`ssd_writes=0`。

**注意：10M 和 100M 兩欄不能互相比**（10M 快取能省 31% 讀取，100M 只省 8%）。同一個資料集才比：100M 上 v4 12,052 → v5 fetch 2048 12,799（+6.2%）。

---

## 各版細節

### v1：gpu 流水線（`apps/vsearch/opt/pipeline_gpu.cuh`）

- 沿用 Jessie 的 `pipeline_schedule`（兩批同時在飛、同一時間只有一個讀取）。
- 讀取 kernel 改跑在獨立的 non-blocking stream，用 event 判斷完成，不用 `cudaDeviceSynchronize`。
- 一個 `xmem::device` 開 2 × cap 個 slot，兩批各用一半（slot j 在 `l1 + j × 4096`，PRP 是 `bus[j]`、`bus[slots + j]`），kernel 多一個 slot 起點參數，不改 xmem 本體。
- FAISS 搜尋後只等 FAISS 自己的 stream（`VSEARCH_FAISS_SYNC=stream`，預設）；`device` 保留原本的整卡同步，做 A/B。
- `vsearch.cu`：允許 `gpu` 搭配 `VSEARCH_PIPELINE=2`；Makefile 把 `opt/*` 加進相依清單。
- 編譯期保護：引用學長修正才有的 `xmem::mmio_store`，原始碼沒有修正就編不過。

### v2 / v3：xcache（`apps/vsearch/opt/xcache.cuh`）

- FAISS 搜尋後，GPU 執行緒用 `xmem::cursor` 取得候選向量的頁面：在 VRAM 快取就直接用，不在就由 GPU 從 SSD 讀。CPU 不再排頁面清單，候選也不用傳回 CPU。
- 快取跨批次保留（`xmem::device(n1, 0, pages, ...)`，`n2=0`，沒有主機記憶體層）。
- 這張 GeForce 沒有 GPUDirect RDMA 寫入順序保證，所以分兩步：fetch kernel 把頁面讀進快取 → 主機 `cuFlushGPUDirectRDMAWrites` → rerank kernel 用 `try_page`（不會在 kernel 內發新的讀取）。頁面被淘汰就整批重來。有順序保證的 GPU 走單一 fused kernel。
- 只讀保護：不寫頁面、不呼叫 `flush`；每批檢查 xmem 的 `SSD_WRITES` 計數器沒動，有動就停。
- 正確性：rerank 的運算和選前 10 名的邏輯跟原版一樣；最後一批取 8 個向量跟 `pread` 比對（`check_bad`）。
- v3 修正：design.md 規定 L1 slot 數要「多於」持有 cursor 的 lane 同時保留的頁數，改成至少 2 × BATCH × R。
- 環境變數：`VSEARCH_CACHE_PAGES`（預設 min(資料頁數, 2^20) = 最多 4 GiB）。

### v4：xcache + 流水線

- FAISS 在自己的 stream 寫進兩份候選緩衝區的其中一份，同時上一批的 fetch／flush／rerank 在我們的 stream 上跑。
- search 時間用 FAISS stream 上的 CUDA event；延遲從 search 送出開始算（含排隊）。只支援 closed loop（`VSEARCH_QPS=0`）。

### v5：stream 優先權、fetch 執行緒數

- `VSEARCH_READ_PRIORITY=high`（預設）| `normal`：gpu V2 的讀取 stream、xcache V2 的快取 stream 用 context 最高優先權建立。只影響「排隊中的 block」誰先上 SM，不搶佔正在跑的 block，也不影響 SM 內 warp 排程，所以效果可能很小。
- `VSEARCH_FETCH_THREADS`（預設 0 = 每個候選一個執行緒）：fetch kernel 的執行緒數。SSD 在約 256 個讀取在飛時就飽和，用幾百個執行緒就夠，可把 SM 還給 FAISS。
- 注意：預設改成 high 之後，gpu V2 的預設行為跟 v1–v4 量測時不同；A/B 時用 `normal` 重現舊行為。
- 不用 `ncu` profile 會發 I/O 的 kernel（它會重播 kernel，NVMe 命令無法還原）；用 `nsys`。

### v6：rerank 一結束就送出下一批 fetch

- nsys 顯示每批 rerank 結束到下一批 fetch 開始之間，SSD 閒置 0.28 ms（約週期的 3.5%），主機在做簿記：傳回結果、讀計數器、檢查錯誤、傳回候選、算 recall。
- 改法：rerank 完立刻讀計數器（下一批還沒送出，計數不會混到）→ 結果和候選用 `cudaMemcpyAsync` 複製到 pinned 主機記憶體，排在下一批 fetch 前面（同一個 stream）→ 立刻送出下一批 fetch → 主機在 SSD 讀資料時做檢查與計分。再下一批 search 會覆寫這批的候選緩衝區，所以等複製完成（event）才送出。
- `VSEARCH_WARM=0` 時空的 phase 直接返回，避免留下沒收尾的 fetch。
- 預期：空檔降到幾十 µs，100M 約 +3%。**實測只有 +0.25%**（週期 7.81 → 7.79 ms）。
- 用 v6 的 nsys 錄影驗證（見「profile 紀錄」的 v5 / v6 比較）：空檔只從 0.281 降到 0.242 ms，profile 下 QPS 也只 +0.23%。**「空檔主要是 profiler 開銷」的假說被推翻**；v6 移走的計分簿記只佔 0.04 ms，剩下約 0.24 ms 是 rerank 結束到下一批 fetch 送出之間，仍要主機依序等待的 CUDA 呼叫鏈。

### v6 量測（2 輪交錯，平均；12/17）

| 資料 | 設定 | QPS | 相對 uring V2 | p50 | search | read | 每批頁數 |
|---|---|---|---|---|---|---|---|
| 100M | uring V2 | 12,065 | 基準 | 16.47 ms | 4.67 | 8.24 | 5,998 |
| 100M | xcache fetch 2048 | 12,831 | +6.3% | 15.86 ms | 4.99 | 7.93 | 5,506 |
| 100M | xcache fetch 3072 | 12,834 | +6.4% | 15.85 ms | 6.72 | 7.92 | 5,506 |
| 100M | xcache fetch 4096 | 12,295 | +1.9% | 16.54 ms | 8.20 | 8.15 | 5,506 |
| 10M | uring V2 | 12,042 | 基準 | 16.55 ms | 2.75 | 8.23 | 5,979 |
| 10M | xcache fetch 約 6,000 | 15,363 | +27.6% | 13.23 ms | 6.53 | 6.44 | 4,121 |
| 10M | **xcache fetch 2048** | **17,044** | **+41.5%** | **11.65 ms** | 2.91 | 5.81 | 4,121 |

smoke（10 批）recall 與 v5 完全相同；正式比較全部 recall 一致、`bad=0`，10M 比對未變。

- fetch 最佳區間 2048–3072；3072 時 search 已回升（6.7 ms，仍藏在 read 下），4096 時 search 超過 read。2048 最穩。
- 10M 原本 search（被拖到 6.5 ms）與 read 一起卡住，fetch 2048 讓 search 回到 2.9 ms，QPS +11%。
- 兩個資料集現在都只剩 SSD 讀取：10M 4,121 頁 / 5.81 ms ≈ 71 萬頁/秒，100M 5,506 頁 / 7.93 ms ≈ 69 萬頁/秒，等於 SSD 上限。
- 10M 從今天起點 gpu V0（8,891）到 v6 fetch 2048（17,044），共 +92%。

---

## profile 紀錄（nsys，12/17）

- 錄影：100M、xcache V2、20 批，fetch 約 6,000 對 2048，檔案在 sky-desktop 的 `~/apple/prof/prof-xc-all.nsys-rep`、`prof-xc-2048.nsys-rep`（v5 binary）。
- 指令要點：`sudo nsys profile --run-as=root --trace=cuda,osrt --sample=none --cpuctxsw=none --gpu-metrics-devices=0`。

### 每批時間分布（timeline）

| | fetch 約 6,000 | fetch 2048 |
|---|---|---|
| fetch kernel | 8.066 ms | 8.058 ms |
| fetch → rerank 空隙（同步 + flush） | 0.009 ms | 0.008 ms |
| rerank kernel | 0.076 ms | 0.051 ms |
| rerank → 下一批 fetch 空隙（SSD 閒置） | 0.280 ms | 0.281 ms |

- fetch 已在 SSD 極限：約 5,940 頁 / 8.06 ms ≈ 73.7 萬頁/秒（`ssd io` 實測 70 萬）。
- 兩步驟（flush）成本只有 9 µs，這張 GeForce 的保護措施幾乎不花時間。

### FAISS kernel 被拖慢的部分（每批平均）

| kernel | fetch 約 6,000 | fetch 2048 | 差距 |
|---|---|---|---|
| `ampere_sgemm_128x64_tn`（粗量化矩陣乘法） | 943 µs | 185 µs | 5.1 倍 |
| `l2SelectMinK`（選 IVF 叢集） | 418 µs | 193 µs | 2.2 倍 |
| `pqScanNoPrecomputedMultiPass` | 2.87 ms | 2.86 ms | 不變 |
| `pqCodeDistances` | 1.53 ms | 1.63 ms | 幾乎不變 |

被拖慢的是需要整張 GPU 的 kernel：約 6,000 個 fetch 執行緒 = 47 個 block，幾乎每個 SM 都有一個，佔住暫存器和 block 名額；2048 個執行緒只有 16 個 block。

### v5 對 v6（100M、fetch 2048、20 批；`~/apple/prof/prof-xc-2048.nsys-rep`、`prof-v6-2048.nsys-rep`）

| | v5 | v6 | 變化 |
|---|---|---|---|
| rerank → 下一批 fetch 空隙 | 0.281 ms | 0.242 ms | −0.04 ms |
| profile 下 QPS | 11,896 | 11,924 | +0.23% |
| 沒有 profiler 的 QPS | 12,799 | 12,831 | +0.25% |
| fetch kernel | 8.058 ms | 8.058 ms | 不變 |

結論：

- v6 移走的部分（CPU 計分、錯誤檢查、等結果傳回）只佔 0.04 ms；有無 profiler 的增益一致（約 0.2%）。
- 「空檔主要是 profiler 開銷」的假說不成立。剩下約 0.24 ms 是 rerank 結束到下一批 fetch 送出之間，主機仍要依序等待的 CUDA 呼叫：等 rerank 並讀回缺頁數、讀快取計數器、排入複製、確認下一批 search 完成、清計數器、送出 kernel。nsys 追蹤每個呼叫會放大這段，但放大多少無法從現有資料確定。
- 要消除它，下一批 fetch 必須直接排在 GPU 上（用 event 等下一批 search），計數器快照也改在 GPU 上依序複製，主機不卡在中間。上限約 3%（0.24 ÷ 7.8 ms），缺頁重試流程會變複雜；列為未來工作。

---

## 安全紀錄（sky-desktop）

- 只用 `xmem-sn850x`，每次用標籤解析名稱（nvme0／nvme1 每次開機會互換），並檢查：不在系統碟、該碟沒有任何掛載點、先拿 `/tmp/sky-box-lock`。
- 資料：10M 在 `xmem-sn850x` 0–4 GiB（`FIRST=0 LEN=4096000000`），100M 在 8–48 GiB（`FIRST=8589934592 LEN=40960000000`），已在 `~/README.md` 登記。
- 只讀：vsearch 所有 arm 都只讀；`bench/ssd` 只用 `io` 模式（**`fill`／`check`／`rand`／`ssd.sh` 會覆寫分割區，不能用**）。
- 每次實驗後用 `cmp` 把分割區上的 10M 跟原始檔整份比對，至今全部一致。
- 12/17 `ssd io` batch 模式（快取路徑的 doorbell 寫法）：depth 32 跑 5 秒、depth 256 跑 10 秒，共約 840 萬次讀取，0 錯誤。
- nsys 在 `sudo` 底下預設用原使用者身分跑程式（uid 10003），打不開只有 root 能用的 `/dev/xmem`；要加 `--run-as=root`。不要為此改 `/dev/xmem` 的權限。
- `/dev/shm` 有 sticky bit，且 `fs.protected_regular=2`：root 不能覆寫別人擁有的檔案，nsys 會改存到 `/tmp/nsys-root/`。錄影前先刪同名舊檔或換檔名；`nsys stats` 要加 `--force-export=true`，否則會沿用舊的 `.sqlite`。
- `/dev/shm` 重開機會清空，要留的 log 和 profile 複製到 `~/apple/logs`、`~/apple/prof`。

---

## 量測結果：DEEP10M（E01 workload：原始 index、10K 查詢）

共同設定：B=100、R=60、nprobe=128、warm=5、measured=100、depth=256、8 組佇列、`xmem-sn850x`。

### 正式比較（3 輪交錯，平均）

| 版本 | QPS | p50 | 每批讀 SSD 頁數 | 每查詢經主機記憶體 | 說明 |
|---|---|---|---|---|---|
| vram | 32,763 | 3.05 ms | 0 | 0 | 上限：4 GB 預先載入 VRAM |
| **xcache V2（v4）** | **15,275** | 13.08 ms | 4,121 | 0 | 比 uring V2 快 27.2% |
| gpu V2（v1，stream sync） | 12,165 | 16.36 ms | 5,979 | 0 | |
| gpu V2（device sync） | 11,853 | 16.81 ms | 5,979 | 0 | 只等 FAISS stream 多 2.4% |
| uring V2（Jessie） | 12,006 – 12,039 | 16.5 ms | 5,979 | 489,836 B | |
| xcache V1（v3） | 11,789 | **8.60 ms** | 4,121 | 0 | 沒有流水線，延遲最低 |
| gpu V0 | 8,891 | 11.20 ms | 5,979 | 0 | 今天的起點 |
| uring V0 | 8,764 | 11.33 ms | 5,979 | 489,836 B | |

全部 recall 0.9582 / 0.9583、`bad=0`、`ssd_writes=0`。

### xcache 快取熱度（單次）

| 設定 | QPS | 每批讀 SSD 頁數 | 說明 |
|---|---|---|---|
| warm 5、100 批 | 11,791 | 4,121（−31%） | 正式設定 |
| warm 50、量另外 50 批查詢 | 12,558 | 3,712（−38%） | 熱快取、不同查詢 |
| warm 100、同一批查詢重跑 | 35,092 | 0 | 上限（重複查詢），報告要標明 |

1 萬個查詢總共只碰到 441,557 個不同的頁（資料的 44%）。

### 其他觀察

- SSD 天花板約 70 萬 IOPS（`ssd io` 699,707；SYNTH 71–73 萬）。depth 從 256 加到 1008 幾乎沒有幫助。
- 流水線時 GPU 被 FAISS 和讀取一起使用：xcache V2 的 read 從 5.83 變 6.49 ms，search 從 2.77 變 6.68 ms（search 藏在 read 底下，不影響 QPS）。
- 誠實註記：uring 用 Linux page cache（不用 `O_DIRECT`）也能有跨批次重用，只是資料在主機記憶體；快取帶來的 31% 是跟無快取的 baseline 比。

---

## DEEP100M（主攻場景）

- 檔案（Jessie 的 deep-scalability-v1）：`root=~/vsearch-baseline/datasets/deep-scalability-v1`，index `$root/index-100000000/data`，查詢 `$root/queries/data`，真值 `$root/truth-100000000/data`。
- 分割區：`FIRST=8589934592`、`LEN=40960000000`。
- Jessie 的 E13（她量的是 OS 碟上的檔案，**跟我們的 `xmem-sn850x` 不是同一顆碟，不能直接比**）：VRAM OOM、V0 Pages 7,999、V1 Pages 13,324、recall 0.9725 / 0.9732。

### 正式比較（v4，3 輪交錯，平均；12/17）

共同設定同 10M；xcache 快取 1,048,576 頁（4 GiB，資料的 10%）。

| 版本 | QPS | p50 | search | read | 每批讀 SSD 頁數 | 每查詢經主機記憶體 |
|---|---|---|---|---|---|---|
| uring V2 | 12,048 | 16.50 ms | 4.67 | 8.24 | 5,998 | 491,350 B |
| gpu V2 | 11,606（−3.7%） | 17.12 ms | 4.70 | 8.56 | 5,998 | 0 |
| xcache V2 | 12,052（±0%） | 16.69 ms | 8.34 | 8.30 | 5,506（−8%） | 0 |

全部 recall 0.9725 / 0.9732（與 Jessie E13 相同）、`bad=0`、`ssd_writes=0`，10M 資料比對未變。smoke（10 批）uring 與 xcache recall 都是 0.9728 / 0.9748。

### 瓶頸分析

- SSD IOPS：5,506 頁 ÷ 約 70 萬 IOPS ≈ 7.9 ms，xcache read 8.3 ms，已貼近上限；三種讀法讀同一顆碟，QPS 相同。
- 快取在 100M 只省 8%：只裝得下 10% 的資料，而且查詢之間很少重用同一頁。
- GPU 互搶：xcache 的 fetch kernel（約 6,000 個執行緒等 I/O）讓 FAISS 從 4.7 變 8.3 ms；gpu V2 則是讀取 kernel 被 FAISS 拖慢（8.56 對 8.24）。
- xmem 在 100M 的優勢在資源：uring 在 12K QPS 下約 5.9 GB/s 經過主機記憶體，xmem 是 0；要用 CPU 時間、主機記憶體頻寬佐證（lch 的 profile）。

### v5 A/B：優先權、fetch 執行緒數（2 輪交錯，平均；12/17）

| 設定 | QPS | search | read | 每批頁數 | 結論 |
|---|---|---|---|---|---|
| gpu V2，priority normal | 11,635 | 4.70 | 8.54 | 5,998 | |
| gpu V2，priority high | 11,645（+0.1%） | 4.70 | 8.52 | 5,998 | 優先權無效 |
| xcache V2，normal，fetch = 每候選一個（約 6,000） | 12,084 | 8.27 | 8.29 | 5,506 | v4 行為 |
| xcache V2，high，fetch 約 6,000 | 12,073 | 8.32 | 8.23 | 5,506 | 優先權無效 |
| **xcache V2，high，fetch 512** | **12,308（+1.9%）** | **4.73** | 8.25 | 5,506 | **search 回到 4.7：互搶假說證實** |
| xcache V2，high，fetch 256 | 10,330（−14.5%） | 4.71 | 9.86 | 5,506 | 執行緒太少，SSD 吃不滿 |

全部 recall 0.9725 / 0.9732、`bad=0`，10M 比對未變。

- 互搶證實：fetch kernel 從約 6,000 降到 512 個執行緒，FAISS 從 8.3 ms 回到 4.7 ms（等於沒有 fetch 同時執行的 uring V2）。
- 現在只剩 read 是瓶頸：SSD 上限估計 5,506 ÷ 70 萬 ≈ 7.87 ms（約 12,700 QPS），fetch 512 的週期 8.12 ms，已達上限的 97%。
- 優先權無效：讀取 kernel 的 block 比 FAISS 先送出，早已在 SM 上；優先權只排序排隊中的 block。

### fetch 執行緒數細掃（xcache V2，priority high；2 輪平均；12/17）

| 執行緒數 | QPS | search | read |
|---|---|---|---|
| 384 | 11,997 | 4.71 | 8.47 |
| 512 | 12,303 | 4.73 | 8.25 |
| 768 | 12,564 | 4.74 | 8.07 |
| 1024 | 12,608 | 4.78 | 8.04 |
| **2048** | **12,801** | 5.00 | 7.93 |
| 約 6,000（每候選一個） | 12,084 | 8.27 | 8.29 |

- 更正：之前以為 512 就能吃滿 SSD（`ssd io` 在 256 個讀取在飛就飽和）。快取路徑每次缺頁還要查表、搶 slot、填頁，同一 warp 的缺頁逐一處理，需要更多執行緒才能讓 SSD 一直有工作。
- 2048 之後 search 開始回升（4.7 → 5.0），再加大互搶會回來；最佳值可能在 2048 到 6,000 之間，待掃 3072、4096。

### 最終正式比較（v5，3 輪交錯，平均；12/17）

| 版本 | QPS | 相對 uring V2 | p50 | p99 | 每批頁數 | 每查詢讀 SSD | 每查詢經主機記憶體 |
|---|---|---|---|---|---|---|---|
| uring V2 | 12,059 | 基準 | 16.48 ms | 17.0 ms | 5,998 | 245,675 B | 491,350 B |
| gpu V2 | 11,636 | −3.5% | 17.08 ms | 17.6 ms | 5,998 | 245,675 B | 0 |
| **xcache V2，fetch 2048** | **12,799** | **+6.1%** | **15.86 ms** | **16.7 ms** | 5,506 | 225,509 B | 0 |

全部 recall 0.9725 / 0.9732、`bad=0`，10M 比對未變。xcache 的週期 7.81 ms，跟 SSD 上限估計（5,506 頁 ÷ 70–73 萬 IOPS ≈ 7.6–7.9 ms）相當。

### 快取容量掃描（xcache V2，normal，fetch 約 6,000；2 輪平均）

| 快取 | slot 數 | 每批頁數 | 相對無快取（5,998） | QPS |
|---|---|---|---|---|
| 0.5 GiB | 131,072 | 5,918 | −1.3% | 11,927 |
| 1 GiB | 262,144 | 5,855 | −2.4% | 11,845 |
| 2 GiB | 524,288 | 5,805 | −3.2% | 11,707 |
| 4 GiB | 1,048,576 | 5,506 | −8.2% | 12,084 |

- 4 GiB 在 105 批中從不淘汰（總缺頁約 58 萬）；2 GiB 在後段開始淘汰，省下的讀取就少很多。100M 的重用大多來自很早以前碰過的頁，快取要能保留整段時間才有效。
- 這組的 QPS 受 search／read 一起卡住影響，跳動 ±2%，只看每批頁數。
- 往上加大快取不會更好：4 GiB 已經沒有淘汰，命中率由查詢本身的重用決定。

### 記憶體壓力實驗（v11 `021caa3`；10M；3 輪中位數；12/18）

方法：`opt/mempressure.sh`。vsearch 用 `taskset` 釘在實體核心 0–3（CPU 0–3、8–11），背景 `membw`（每執行緒在兩塊 256 MiB 間 memcpy）釘在其餘 8 個 CPU，只搶記憶體頻寬、不搶 CPU。每級先用 4 執行緒的 probe 在 vsearch 的核心上量「剩下可用的頻寬」。機器：AMD Ryzen 7 9850X3D、29 GiB。A 段 v11 單碟逐筆比對一致（距離誤差 0）。原始資料：sky-desktop `~/apple/logs/mempressure-10M-1218/`（12/19 從 `mempressure/` 改名保存）。

membw 單獨跑（邏輯 memcpy 吞吐量）：1 執行緒 38.2、2 執行緒 42.5、4 執行緒 44.6、8 執行緒 44.6 GB/s。

| 背景 membw 執行緒 | vsearch 核心剩下的頻寬（probe） | uring V2 Records | gpu V2 | xcache V2 |
|---|---|---|---|---|
| 0 | 44.3 GB/s（100%） | 13,261 | 12,763 | 18,280 |
| 2 | 30.0 GB/s（68%） | 13,098（−1.2%） | 12,784（+0.2%） | 18,239（−0.2%） |
| 4 | 22.9 GB/s（52%） | 12,925（−2.5%） | 12,758（−0.0%） | 18,278（−0.0%） |
| 8 | 14.3 GB/s（32%） | 12,544（−5.4%） | 12,766（+0.0%） | 18,239（−0.2%） |

36 次執行 recall 一致、`bad=0`，10M 資料比對未變。uring 的 read p50 7.50 → 7.89 ms（+5.2%）。

- uring 隨壓力單調下降，xmem 兩條路徑都在 ±0.2% 內：xmem 的資料 SSD → VRAM 不經主機 DRAM，對記憶體競爭不敏感。
- 壓力下 gpu V2 與 uring V2 的排名對調（無壓力 −3.8%，8 執行緒時 +1.8%）；xcache 對 uring 的領先從 +37.8% 擴大到 +45.4%。
- 效果有限：一顆 Gen4 SSD 下 uring Records 只需約 314 KB/查詢 × 12,500 QPS ≈ 4 GB/s 的主機記憶體（邏輯值），最大壓力下仍有 14.3 GB/s；變慢主要來自競爭造成的延遲。SSD 更多更快時需求會等比例放大（推論，未量）。
- 注意：背景在 2 執行緒時就接近飽和（C 段各級背景約 41–46 GB/s），「級別」主要增加競爭強度而非總流量，橫軸用 probe 剩下的頻寬或執行緒數。各 arm 視窗內的背景吞吐量（0.6–0.8 s）太短、雜訊大，不能當證據。第 0 級基準比 E16 高（uring 13,261 對 12,181、xcache 18,280 對 17,031），推測是 `taskset` 固定核心的影響（未驗證），只能跟自己的第 0 級比。只有記憶體競爭，沒有 CPU 競爭；只有 10M。
- 12/19 更正：同樣條件重跑，10M 在 8 執行緒時只有 −2.5%（見下一節），−5.4% 沒有重現；不同天之間會飄 2–4%。

### 記憶體壓力實驗：100M（v15 `e295218`；3 輪中位數；12/19）

方法同上，`DATASET=100M bash opt/mempressure.sh`：`xmem-sn850x` 8 GiB 起的 100M，參考檔 `e16-dump-100M-uring-V1-pages.tsv`。A 段逐筆比對一致（距離誤差 0）；36 次執行 recall 0.9725/0.9732、`bad=0`；結束時 100M 整份比對未變。原始資料：sky-desktop `~/apple/logs/mempressure-100M-1219/`。

membw 單獨跑：1 / 2 / 4 / 8 執行緒 = 39.9 / 38.2 / 38.8 / 38.2 GB/s。

| 背景 membw 執行緒 | probe | uring V2 Records | gpu V2 | xcache V2 |
|---|---|---|---|---|
| 0 | 38.7 GB/s（100%） | 13,581 | 12,207 | 14,009 |
| 2 | 25.8 GB/s（67%） | 13,310（−2.0%） | 12,160（−0.4%） | 14,012（+0.0%） |
| 4 | 19.3 GB/s（50%） | 13,367（−1.6%） | 12,153（−0.4%） | 14,002（−0.1%） |
| 8 | 13.8 GB/s（36%） | 13,305（−2.0%） | 12,189（−0.2%） | 14,024（+0.1%） |

- uring 受影響、xmem 兩條路徑不受影響，跟 10M 一樣；xcache 對 uring 的領先從 +3.2% 擴大到 +5.4%。
- 跟 10M 不同：100M 時 gpu 在壓力下仍比 uring 慢（12,189 對 13,305）。

### 記憶體壓力實驗：10M 與 100M 同一次連續執行（v15；3 輪中位數；12/19）

為了排除不同天的影響，同一次連續跑 `DATASET=10M LEVELS="0 8"` 和 `DATASET=100M LEVELS="0 8"`。兩段的 A 段逐筆比對都一致；各 18 次執行 recall 一致、`bad=0`；結束時資料整份比對未變。原始資料：sky-desktop `~/apple/logs/mempressure/`（10M）、`~/apple/logs/mempressure-100M/`（100M）。

probe：兩段都是無負載 38.9 GB/s，8 執行緒時 13.8 / 13.7 GB/s（剩 35%）。

| arm | 10M 無負載 | 10M 8 執行緒 | 變化 | 100M 無負載 | 100M 8 執行緒 | 變化 |
|---|---|---|---|---|---|---|
| uring V2 Records | 13,355 | 13,018 | **−2.5%** | 13,570 | 13,287 | **−2.1%** |
| gpu V2 | 12,937 | 12,857 | −0.6% | 12,188 | 12,195 | +0.1% |
| xcache V2 | 18,442 | 18,428 | −0.1% | 14,052 | 14,010 | −0.3% |

- 同一次執行下，10M 和 100M 的 uring 都掉約 2–2.5%，gpu、xcache 都在 ±0.6% 內。之前「100M 掉得比 10M 少」主要是不同天的差異。
- 同一次執行內各輪很穩定（例：100M uring 加壓 13,287 / 13,316 / 13,277，差距 < 1%），所以約 2% 的下降是真的，只是幅度不大。
- 跨天比較會飄 2–4%（12/18 的 10M −5.4% 沒重現），只能在同一次執行內比較。
- uring 的 read p50：10M 7.44 → 7.61 ms，100M 7.29 → 7.44 ms。

### 兩顆 SSD 的資料比對（12/18，只讀）

| 比對 | 結果 |
|---|---|
| 學長 `xmem` 8–12 GiB 的 10M 對 `deep10M.packed` | 整份相同 |
| 我們 `xmem-sn850x` 0 GiB 的 10M 對 `deep10M.packed` | 整份相同 |
| Jessie 100M `packed/data` 的前 10M 對 `deep10M.packed` | 相同（E01 與 E13 的 10M 向量一樣，只差索引） |
| 學長 `xmem` 16 GiB 的 100M 對 Jessie `packed/data` | 第 1 個位元組就不同 |
| 學長 16 GiB 開頭的第一個向量 | norm = 1.0000、範圍 −0.35 到 +0.21：是 DEEP 向量 |
| 學長 16 GiB 對 Jessie `base.fbin`（raw float32） | 第 1 個位元組就不同 |

- 學長的 100M 是 DEEP 向量，但順序或排列與 Jessie 的不同，不能搭配 Jessie 的索引使用；待問學長。
- 兩顆 SSD 的 10M 不用寫資料：`xmem-sn850x` 0 GiB 加 `xmem` 8 GiB（各碟不同偏移，需改程式）。100M 需要在 `xmem` 寫 41 GB，目前沒有空位。

### 兩顆 SSD（v13 `9af4f5b`；10M；3 輪中位數；12/18）

方法：`opt/twossd.sh`。`xmem-sn850x` 0 GiB（我們的）＋ `xmem` 8 GiB（學長的，只讀），`VSEARCH_FIRSTS=0,8589934592`，沒寫任何資料。兩顆 LBA 都是 512 bytes。原始資料：sky-desktop `~/apple/logs/twossd/`。

安全與正確性：A0 兩份前後都整份一致；A1 `xmem`（系統碟）上 `ssd io` batch 模式 depth 32 / 256 / 504 皆 0 錯誤、全程 `live`；A2 四組逐筆比對（uring、xcache 各一碟與兩碟）全部一致；B 18 次執行 recall 一致、`bad=0`。

`ssd io`（同一次）：`xmem`（SN850 1TB，接晶片組）depth 32 = 290,702、256 = 622,210、504 = 730,372 IOPS；`xmem-sn850x` depth 256 = 709,053 IOPS。

| 版本 | QPS | 相對一顆 | p50 | p99 | read |
|---|---|---|---|---|---|
| uring V2 Records，1 顆 | 13,337 | — | 14.95 | 15.96 | 7.44 |
| uring V2 Records，2 顆、1 ring | 19,602 | +47.0% | 10.02 | 13.06 | 4.92 |
| uring V2 Records，2 顆、2 ring | 21,332 | +59.9% | 9.22 | 11.12 | 4.58 |
| gpu V2，1 顆 | 12,834 | — | 15.47 | 17.35 | 7.73 |
| xcache V2，1 顆 | 18,346 | — | 10.82 | 14.47 | 5.46 |
| **xcache V2，2 顆** | **28,581** | **+55.8%** | **6.95** | **8.94** | 3.59 |

- 兩顆下 xcache 比 uring 最佳設定（2 ring）快 34.0%，延遲也低；相對差距持平（一顆 +37.6%），絕對差距從 5,009 擴大到 7,249 QPS。
- uring 兩顆時 1 ring 19,602 → 2 ring 21,332（+8.8%）。**更正（12/18）**：一開始解讀成「CPU 路徑開始成為限制」不成立。`VSEARCH_DEPTH=256` 是每個 ring 的值，1 ring 時兩顆碟每顆只分到約 128 個在飛（sn850x 要約 256 才吃滿），2 ring 時是 512。+8.8% 混了「在飛數量」和「CPU 執行緒數」兩個因素。要分開，需比較兩顆碟下「1 ring、DEPTH=512」與「2 ring、DEPTH=256」（總在飛相同）。結果見下一節：兩個因素都有，但主因是 CPU 執行緒。
- 相對差距持平（+37.6% → +34.0%）、絕對差距擴大：優勢來源仍是快取少讀 31% 的頁，兩顆碟讓雙方讀取能力都加倍，比例大致不變。略降是因為 xcache 的批次間隔（約 3.50 ms）已接近 search，不再純粹受 SSD 限制。這組數據不能證明「SSD 多了以後直接路徑勝過 CPU 路徑」。
- 都不到兩倍：xcache 的批次間隔約 3.50 ms，read 約 3.59 ms，search 約 2.9 ms：仍受 read 限制，但 search 緊跟在後，再加一顆碟 search 就會成為瓶頸。
- 注意：今天單碟數字高於 E16（uring 13,337 對 12,181、xcache 18,346 對 17,031），可能是不同天的機器狀態（未驗證），只能在本實驗內比較；第二顆是系統碟（執行時 OS 大致閒置）；兩顆型號不同；gpu 沒有兩碟版本；只有 10M、3 輪。

### 兩顆 SSD：分開 uring 的在飛數量與 ring 數（v14 `ba12f0a`；10M；3 輪中位數；12/18）

方法：`CFGS="uring records 2 1 256;uring records 2 1 512;uring records 2 2 128;uring records 2 2 256" SKIP_A2=1 bash opt/twossd.sh`。只跑 uring，沒有 GPU 發的讀取，A1 自動略過。A0 前後兩份皆整份一致；12 次執行 recall 0.9582/0.9583、`bad=0`。原始資料：sky-desktop `~/apple/logs/twossd-sep/`。

| 代號 | ring | 每 ring 深度 | 總在飛 | QPS | 相對 A | p50 | p99 | read |
|---|---|---|---|---|---|---|---|---|
| A | 1 | 256 | 256 | 20,196 | — | 9.85 | 11.66 | 4.91 |
| B | 1 | 512 | 512 | 20,309 | +0.6% | 9.81 | 11.53 | 4.88 |
| C | 2 | 128 | 256 | 20,925 | +3.6% | 9.37 | 11.21 | 4.67 |
| D | 2 | 256 | 512 | 22,061 | +9.2% | 8.96 | 10.34 | 4.41 |

- 1 ring 時加深度沒用（A→B +0.6%）：一條 CPU 執行緒送出／收回的速度就是上限，多給在飛名額它也填不滿。
- 總在飛相同時，2 ring 比 1 ring 快：256 時 +3.6%（A→C，接近 2–4% 的輪間差距，偏弱），512 時 +8.6%（B→D，明確）。
- 有兩條執行緒後，深度才有用（C→D +5.4%）。
- 結論：上一節 +8.8% 的主因是 CPU 執行緒，深度要配合多執行緒才發揮。原本「CPU 路徑開始成為限制」的說法，對 **1 ring** 是對的；更正說的「混了兩個因素」也對，只是兩者有交互作用。
- uring 已接近硬體上限：D 的讀取量 = 22,061 / 100 × 5,979 ≈ 132 萬頁/s。兩顆碟實測上限約 71 萬（sn850x，depth 256）＋ 73 萬（xmem，depth 504）≈ 144 萬頁/s，D 已用到約 92%。換算 uring 的 QPS 天花板約 144 萬 / 5,979 × 100 ≈ **24,100**（假設讀取完全飽和、search 完全被重疊），再加 ring 最多再多約 9%。
- **xcache 兩顆 28,581 高於 uring 的理論天花板約 24,100**（今天早些時候同機器同設定測得，非同一輪交錯）：即使 uring 調到完美，也追不上，因為它每批要讀 5,979 頁，xcache 只讀 4,120 頁。xcache 的讀取量 28,581 / 100 × 4,120 ≈ 118 萬頁/s，只用到約 82%，還有空間。
- 對最佳 uring（D）：xcache 快約 29.6%（28,581 對 22,061；兩者不同次執行）。
- 注意：天花板用的是 `ssd io`（GPU 發的讀取）測到的 IOPS，uring 走主機路徑的上限可能略不同；sn850x 只量了 depth 256；今天 A 的 20,196 比上一次 1 ring 的 19,602 高 3%，是輪與輪之間的變動。

### 兩顆 SSD：uring 再加深度或執行緒，對照 xcache（v14 `ba12f0a`；10M；3 輪中位數；12/18）

方法：`CFGS="uring records 2 2 256;uring records 2 2 512;uring records 2 4 256;xcache pages 2 1 256" SKIP_A2=1 bash opt/twossd.sh`。四組在同一次執行裡交錯跑。xcache 不讀 `VSEARCH_RINGS`、`VSEARCH_DEPTH`，那一行的 `rings=1 depth=256` 只是佔位；它的並行度是 2048 條 fetch 執行緒，每顆碟最多 504 個讀取在飛（8 佇列 × 63）。原始資料：sky-desktop `~/apple/logs/twossd-sep2/`。

安全與正確性：A0 前後兩份皆整份一致；A1 `xmem` 上 `ssd io` depth 32 / 256 / 504 = 288,298 / 646,326 / 743,858 IOPS，0 錯誤；`xmem-sn850x` depth 256 = 706,994；12 次執行 recall 0.9582/0.9583、`bad=0`。

| 設定 | CPU 執行緒 | 總在飛 | QPS | 相對 2×256 | p50 | p99 | read |
|---|---|---|---|---|---|---|---|
| uring Records 2 ring × 256 | 2 | 512 | 21,215 | — | 9.26 | 11.10 | 4.58 |
| uring Records 2 ring × 512 | 2 | 1024 | 21,051 | −0.8% | 9.38 | 11.20 | 4.63 |
| uring Records 4 ring × 256 | 4 | 1024 | 21,879 | +3.1% | 9.03 | 10.19 | 4.46 |
| **xcache 2 顆** | 0 | 每顆 ≤ 504 | **28,185** | **+32.9%** | **6.89** | **9.67** | 3.53 |

- 每個 ring 深度到 256 就夠：2 ring 時 256 → 512 沒有幫助（−0.8%，在輪間差距內）。
- 加執行緒的效果遞減：1 → 2 ring 上一節是 +8.6%；2 → 4 ring 只有 +3.1%（三輪 22,111 / 21,650 / 21,879，都高於 2 ring 的 21,110–21,368，差距小但穩定）。多用 2 顆 CPU 核心換 3%。
- uring 停在約 22K：4 ring 每秒讀 21,879 / 100 × 5,979 ≈ 131 萬頁；這次 A1 的兩顆碟上限約 707K + 744K ≈ 145 萬頁/s，QPS 上限約 24,300，uring 用到約 90%。剩下約 10% 沒用到的原因沒量（可能是 search 沒完全重疊，或 Records 挑向量的 CPU 成本），只是推測。
- **xcache 不用 ring 執行緒，比 uring 最佳設定（4 ring）快 28.8%**（28,185 對 21,879，同一次執行），也高於 uring 的上限約 24,300：每批只讀 4,120 頁，uring 讀 5,979 頁。xcache 每秒讀約 116 萬頁，約 80% 的碟上限。
- 一句話：兩顆 Gen4 上，uring 用 4 條 CPU 執行緒到約 21.9K QPS，已接近 SSD 上限；xcache 不用這些執行緒，靠快取少讀 31% 的頁，做到 28.2K（+28.8%）。
- 注意：同一個設定 2 ring × 256，上一節是 22,061，這次是 21,215（−3.8%），不同次執行之間會飄，只能在同一次執行內比較；只有 10M、3 輪。

### 100M 放到 `xmem` 分割區（12/19，寫入）

學長同意可以覆蓋 `xmem` 分割區後，用 `opt/copy100m_xmem.sh` 把 Jessie 的 100M（`deep-scalability-v1/packed/data`，40,960,000,000 B）寫到 `xmem`（當次為 `nvme1n1p4`，系統碟）的 [16 GiB, 54.15 GiB)，覆蓋 README 上 16–55 GiB 那段 `~/sky` 自己的 100M。

- 寫入前：確認目標是 label `xmem` 的分割區（128 GiB、未掛載、非 swap、無 holder、無檔案系統簽章、不是 `/`）；來源跟 `xmem-sn850x` 8 GiB 的副本整份相同；學長的 10M 整份正確；記下三段護欄的雜湊值（16 GiB 前 64 MiB、結尾後 64 MiB、60 GiB 起 256 MiB）。
- 寫入：`dd oflag=direct`，40.7 s（約 1.0 GB/s），NVMe 全程 `live`。
- 寫入後：整份逐 byte 比對一致；三段護欄雜湊不變；10M 不變。
- v16 的護欄檢查有 bug（量錯變數長度，第一次檢查就停下來，未寫入）；v17 修正，並在 dd 失敗或讀不足時拒絕產生雜湊。
- README 那一行尚未更新。

### 兩顆 SSD：100M（v17 `1564b78`；3 輪中位數；12/19）

方法：`CFGS="uring records 1 1 256;uring records 2 4 256;xcache pages 1 1 256;xcache pages 2 1 256" DATASET=100M bash opt/twossd.sh`。`xmem-sn850x` 8 GiB 起 ＋ `xmem` 16 GiB 起，`VSEARCH_FIRSTS=8589934592,17179869184`。原始資料：sky-desktop `~/apple/logs/twossd-100M/`。

安全與正確性：A0 兩份 100M 前後都整份一致；A1 `xmem` 100M 範圍上 `ssd io` depth 32 / 256 / 504 = 302,909 / 722,524 / 847,033 IOPS，0 錯誤；`xmem-sn850x` depth 256 = 716,957；A2 四組（uring、xcache 各一碟與兩碟）逐筆比對 E16 100M 參考檔全部一致；12 次執行 recall 0.9725/0.9732、`bad=0`。

| 設定 | QPS | 相對一顆 | p50 | p99 | read | pages/批 | host B/查詢 |
|---|---|---|---|---|---|---|---|
| uring Records，1 顆、1 ring | 13,595 | — | 14.54 | 15.65 | 7.27 | 5,998 | 314,790 |
| uring Records，2 顆、4 ring | 20,324 | +49.5% | 9.74 | 9.96 | 4.03 | 5,998 | 314,790 |
| xcache，1 顆 | 14,046 | — | 14.42 | 15.95 | 7.27 | 5,506 | 0 |
| xcache，2 顆 | 20,410 | +45.3% | 9.77 | 10.21 | 5.58 | 5,506 | 0 |

- 一顆碟時 xcache +3.3%，兩顆碟時只剩 **+0.4%**，兩邊打平。
- 原因：瓶頸換到 FAISS search。兩顆碟時每批約 4.9 ms，100M 的 search 約 4.7 ms（E16）；uring 的 read 只要 4.03 ms，每秒讀約 122 萬頁，只用到兩顆碟上限（約 156 萬頁/s）的約 78%。xcache 少讀的 8% 頁在這裡用不上。
- 從各次 log 的 `summary` 取出（3 輪平均；每批間隔 = 100 / QPS）：

  | 設定 | 每批間隔 | search p50 | read p50 | 瓶頸 |
  |---|---|---|---|---|
  | uring 1 顆 | 7.36 ms | 4.65 | 7.27 | 讀取 |
  | uring 2 顆 4 ring | 4.92 ms | 4.65 | 4.03 | search（+ pages 約 0.25 ms） |
  | xcache 1 顆 | 7.12 ms | 4.98 | 7.28 | 讀取 |
  | xcache 2 顆 | 4.90 ms | 4.89 | 5.58 | search |

  uring 兩顆碟：pages 實測 0.217–0.219 ms（`summary` 第 16 欄；xcache 為 0），間隔 4.92 ≈ search 4.655 + pages 0.218 = 4.87 ms，其餘約 0.05 ms 為固定開銷；read 4.03 ms 有空閒。xcache 兩顆碟：間隔 ≈ search 4.89 ms。xcache 的 read（5.58）比間隔長是計時方式造成的：第 k+1 批的 fetch 在第 k 批結束時就排進佇列並記下 read 的起點，但在 GPU 上要等第 k+1 批的 search 結束才開始（`opt/xcache.cuh` 的 `cuStreamWaitEvent`），所以 read 含「等 search 剩下的時間」，不是純讀取時間，不能直接跟 uring 的 read 比。uring 的 search 用主機時鐘量，xcache 用 GPU event，量法不完全相同。
- **xcache 把 search 拖慢約 5%**（4.65 → 4.89 ms；一顆碟時 4.98 ms）：fetch kernel 跟 FAISS 搶 GPU，uring 在 CPU 上讀，不會搶。打平是兩件事抵消：xcache 的 search 慢 0.24 ms，但省掉 pages 0.22 ms。若 xcache 不拖慢 search，每批約 4.65 ms，約 21.5K QPS，比 uring 快約 5–6%（推算，未量）。可試：調低 `VSEARCH_FETCH_THREADS`（2048 → 1024 / 512）；一顆碟時執行緒少會讓讀取變慢，兩顆碟時讀取有空閒，結果可能不同。
- 10M 兩顆碟時 search 約 2.9 ms，仍受讀取限制，所以 xcache 領先 28.8%（上一節）；100M 的 search 比較重。
- QPS 相同，但成本不同：uring 用 4 條 CPU 執行緒，主機記憶體流量約 20,324 × 314,790 ≈ 6.4 GB/s（邏輯值）；xcache 兩者都是 0。
- 這次 `xmem` 在 100M 範圍上的 IOPS（depth 504 = 847K）比 10M 範圍（744K）高，原因未查。

### 兩顆 SSD：10M 的 fetch 執行緒數與 timeline（v19 `c5bb2a1`；3 輪中位數；12/19）

目的：10M 兩顆碟時 xcache 只用到約 80% 的 SSD 上限，找剩下的空間在哪。原始資料：sky-desktop `~/apple/logs/twossd-10M-ft/`、`~/apple/prof/10m2.FWRWdS/`（nsys）。

| 設定 | QPS | 相對 uring | search | p50 | p99 | read |
|---|---|---|---|---|---|---|
| uring Records 4 ring | 21,329 | — | 2.74 | 9.19 | 10.51 | 4.56 |
| xcache fetch 1024 | 27,122 | +27.2% | 2.82 | 7.13 | 10.34 | 3.66 |
| xcache fetch 1536 | 27,699 | +29.9% | 2.85 | 6.99 | 9.74 | 3.62 |
| **xcache fetch 2048（預設）** | **27,521** | **+29.0%** | 2.92 | 7.12 | 9.79 | 3.63 |
| xcache fetch 3072 | 26,723 | +25.3% | 3.48 | 7.09 | 9.63 | 3.96 |
| xcache fetch 4096 | 21,211 | −0.6% | 4.74 | 9.53 | 11.32 | 5.25 |

正確性：A0 前後整份一致、A1 0 錯誤、A2 全部逐筆一致、recall 0.9582/0.9583、`bad=0`。

- 1024–2048 沒有明顯差別（1536 對 2048 只差 0.6%，三輪互有高低），預設維持 2048；3072 以上 search 被拖慢，QPS 下降。
- nsys（各 1 次，95 批；中位數）：

| 每批 | fetch 1024 | fetch 2048 |
|---|---|---|
| fetch | 3.271 ms | 3.264 ms |
| fetch → rerank 空隙 | 0.009 ms | 0.009 ms |
| rerank | 0.059 ms | 0.060 ms |
| rerank → 下一批 fetch 空隙 | 0.026 ms | 0.026 ms |
| **search 已算完、fetch 還沒開始** | **0.512 ms** | **0.432 ms** |

- kernel 交接共約 0.1 ms，沒有什麼可省；可用的空間是「下一批已經算好，卻在等上一批讀完」。
- fetch 比 SSD 全速（4,120 頁約 2.84 ms）多出的時間是每批收尾還是 warp 內互等，nsys 分不出來。
- 對策（v20，結果見下一節）：`VSEARCH_FETCH_OVERLAP=2|3`，自己這批的 search 一算完就開始讀，不等上一批。每批有自己的 stream、緩衝區與 event；快取共用，兩批都缺的頁只讀一次。只支援兩步驟路徑（GeForce）；重疊時每批的頁數是近似值，總和仍正確；`read` 改為 GPU 上的時間，不能跟其他版本的 `read` 直接比。

### 兩顆 SSD：10M 重疊讀取（v20 `9c44818`；3 輪中位數；12/19）

原始資料：sky-desktop `~/apple/logs/twossd-10M-ov/`。

| 設定 | 同時在飛批數 | QPS | 相對原本 xcache | 相對 uring | p50 | p99 | search |
|---|---|---|---|---|---|---|---|
| uring Records 4 ring | 2 | 21,308 | — | — | 9.26 | 11.09 | 2.74 |
| xcache 原本（fetch 2048） | 2 | 27,386 | — | +28.5% | 7.23 | 9.99 | 2.92 |
| 重疊 2 批，每批 1024 | 2 | 25,924 | −5.3% | +21.7% | 7.28 | 12.06 | 2.81 |
| 重疊 2 批，每批 2048 | 2 | 25,696 | −6.2% | +20.6% | 7.49 | 12.24 | 2.88 |
| **重疊 3 批，每批 1024** | 3 | **29,692** | **+8.4%** | **+39.3%** | 9.59 | 15.52 | 2.87 |

正確性：A0 前後整份一致、A1 0 錯誤、A2 全部逐筆一致、A3 三組重疊設定的 105 批跟單碟 uring 逐筆一致、recall 0.9582/0.9583、`bad=0`。

- 重疊 3 批三輪為 29,692 / 29,417 / 30,530，都高於原本的 26,948–27,640。SSD 使用率約 78% → 85%（113 萬 → 122 萬頁／秒，由 QPS × 每批 4,120 頁換算；上限取這次 A1 的 709K + 738K）。
- 用延遲換吞吐量：p50 +33%、p99 +55%，所以預設維持關閉。
- +39.3% 兩邊的在飛批數不同（3 對 2）；同樣 2 批時用 +28.5%。uring 沒有 3 批的版本。
- 重疊 2 批變慢的推測：只有兩份緩衝區，第 k+2 批的 search 要等第 k 批全部結束，而兩批同時讀又讓每批的讀取變長；每批間隔約為（search + read）/ 2 =（2.81 + 4.45）/ 2 ≈ 3.6 ms，跟實測 3.86 ms 接近。未另外驗證。
- 只測了 10M 兩顆碟；`read` 的算法跟其他版本不同，不列入比較。

### 30M、40M、50M（v21 `844fed4`；3 輪中位數；12/19）

方法：`DATASET=30M|40M|50M bash opt/twossd.sh`。原始資料：sky-desktop `~/apple/logs/twossd-30M/`、`twossd-40M/`、`twossd-50M/`。A0–A3 一致，recall 跟 E13 相同，`bad=0`。

| 資料 | 1 SSD uring | 1 SSD xcache | 2 SSD uring 4 ring | 2 SSD xcache | 2 SSD 重疊 3 批 | 頁／批 uring → xcache |
|---|---|---|---|---|---|---|
| 30M | 12,175 | 13,938（+14.5%） | 22,876 | 25,566（+11.8%） | 28,446（+24.3%） | 5,994 → 5,090 |
| 40M | 12,181 | 13,569（+11.4%） | 22,856 | 24,892（+8.9%） | 27,565（+20.6%） | 5,995 → 5,234 |
| 50M | 12,170 | 13,371（+9.9%） | 22,954 | 24,638（+7.3%） | 26,465（+15.3%） | 5,996 → 5,320 |

- 差距隨資料變大而縮小：批次之間重用的頁變少、search 變久。快取（1,048,576 格）在這些執行中沒有滿過，不是容量問題。
- 重疊 3 批有 3 批在飛，uring 是 2 批。

### 忙碌主機：搶 RAM 頻寬與 CPU（v22 `cb6e54f`；10M、30M；兩顆 SSD；3 輪中位數；12/19）

方法：`DATASET=10M|30M LOADS="none ram cpu both max" bash opt/twossd.sh`。vsearch 固定在實體核心 0–3（CPU 0–3、8–11）。`ram`：其他 8 顆 CPU 跑 membw；`cpu`：vsearch 每顆 CPU 一個空迴圈；`both`：兩者；`max`：16 顆 CPU 都跑 membw。uring Records 4 ring 深度 256、xcache fetch 2048、重疊 3 批 fetch 1024。A0 前後一致、A1 0 錯誤、A2／A3 逐筆一致、90 次執行 recall 正確且 `bad=0`。原始資料：sky-desktop `~/apple/logs/twossd-busy/`、`twossd-30M-busy/`。

10M（後三欄依序為 uring / xcache / 重疊 3 批）：

| 壓力 | probe GB/s | uring | xcache | 重疊 3 批 | xcache 對 uring | p50 ms | CPU 秒／萬查詢 | 等 CPU 秒／萬查詢 |
|---|---|---|---|---|---|---|---|---|
| `none` | 39.0 | 22,360 | 29,158 | 32,204 | +30.4% | 8.85 / 6.67 / 8.61 | 1.049 / 0.342 / 0.310 | 0.001 / 0.000 / 0.000 |
| `ram` | 13.8 | 21,912（−2.0%） | 29,176（+0.1%） | 32,079（−0.4%） | +33.2% | 9.03 / 6.53 / 8.91 | 1.188 / 0.341 / 0.311 | 0.004 / 0.000 / 0.000 |
| `cpu` | 34.8 | 9,607（−57.0%） | 18,356（−37.0%） | 24,815（−22.9%） | +91.1% | 19.92 / 11.20 / 11.24 | 0.746 / 0.271 / 0.203 | 1.288 / 0.273 / 0.200 |
| `both` | 8.0 | 10,274（−54.1%） | 18,410（−36.9%） | 24,794（−23.0%） | +79.2% | 19.65 / 11.15 / 11.27 | 0.941 / 0.272 / 0.202 | 1.450 / 0.270 / 0.202 |
| `max` | 6.7 | 5,590（−75.0%） | 24,562（−15.8%） | 32,015（−0.6%） | +339.4% | 35.39 / 6.92 / 8.77 | 2.754 / 0.330 / 0.307 | 2.697 / 0.077 / 0.003 |

30M（後三欄依序為 uring / xcache / 重疊 3 批）：

| 壓力 | probe GB/s | uring | xcache | 重疊 3 批 | xcache 對 uring | p50 ms | CPU 秒／萬查詢 | 等 CPU 秒／萬查詢 |
|---|---|---|---|---|---|---|---|---|
| `none` | 38.9 | 22,905 | 25,483 | 28,496 | +11.3% | 8.66 / 7.82 / 10.24 | 1.016 / 0.392 / 0.350 | 0.001 / 0.000 / 0.000 |
| `ram` | 13.8 | 22,378（−2.3%） | 25,619（+0.5%） | 28,392（−0.4%） | +14.5% | 8.81 / 7.82 / 10.41 | 1.179 / 0.390 / 0.352 | 0.006 / 0.000 / 0.000 |
| `cpu` | 32.7 | 8,788（−61.6%） | 17,805（−30.1%） | 17,882（−37.2%） | +102.6% | 19.95 / 11.21 / 16.83 | 0.771 / 0.280 / 0.279 | 1.418 / 0.282 / 0.282 |
| `both` | 7.9 | 10,340（−54.9%） | 17,853（−29.9%） | 18,295（−35.8%） | +72.7% | 19.66 / 11.17 / 16.79 | 0.874 / 0.280 / 0.273 | 1.372 / 0.281 / 0.276 |
| `max` | 7.2 | 5,508（−76.0%） | 20,765（−18.5%） | 25,088（−12.0%） | +277.0% | 37.17 / 8.41 / 10.85 | 2.869 / 0.329 / 0.309 | 2.600 / 0.153 / 0.101 |

- 只搶 RAM 頻寬：uring −2%，xcache 不變。搶 CPU：uring −57% / −62%，xcache −37% / −30%。弱點在 CPU 排程，不在 RAM 頻寬（`cpu` 時 probe 還有 33–35 GB/s）。
- 無壓力時每個查詢的 CPU 時間，xcache 比 uring 少 67%（10M）、61%（30M）；換算 uring 約 2.3 顆 CPU、xcache 約 1.0 顆。算法見 `busyhost_report.py` 開頭（`/proc` 的 schedstat，只算測量區間，不含中斷等執行緒外的工作）。
- `max` 時 10M 的 probe 6.7 GB/s 略低於 uring 全速的需求（313,998 B × 22,360 ≈ 7.0 GB/s），但 uring 實際只用約 1.8 GB/s，所以不能只歸因於頻寬。
- xcache 也受 CPU 影響：每批仍要由 CPU 啟動 kernel。30M `cpu` 時重疊 3 批沒有好處（17,882 對 17,805，p50 16.83 對 11.21）。
- 限制：`max` 波動大（10M uring 5,521–7,634、xcache 23,014–28,059）；`max` 時 xcache 比 `cpu` 時快，等 CPU 的時間也較短，原因未查；uring 沒有在壓力下重新調 ring 數；vsearch 有固定 CPU，絕對值不要跟其他節比。

### L2（主機記憶體層）：L1 256 MiB ± L2 4 GiB（v24 `591a215`；**一顆 SSD**；3 輪中位數；12/21）

目的：和 BaM 的差別是 xmem 多了 L2。BaM 的設計只有 VRAM 快取；xmem 從 VRAM 擠出的乾淨頁放進主機記憶體（pinned），之後用到時由 GPU 執行緒經 PCIe 搬回，不經 CPU、不重讀 SSD。SSD 讀進來的資料只進 L1，L2 不是中轉站。

設定：L1 用 256 MiB（`VSEARCH_CACHE_PAGES=65536`，沒有 Resizable BAR 時的 BAR1 上限，`docs/errors-and-limits.md`）。之前的 xcache 結果都用預設 4 GiB（`min(資料頁數, 2^20)`），105 批從沒填滿，所以 L2 不會被用到。這節的三組：

| 名稱 | 設定 |
|---|---|
| io_uring | `uring records 1 1 256` |
| BaM design（無 L2） | `xcache pages 1 1 256 VSEARCH_CACHE_PAGES=65536 VSEARCH_XCACHE_CHAIN=host` |
| xmem + DRAM（L2） | 同上再加 `VSEARCH_L2_PAGES=1048576`（4 GiB） |

- L1 256 MiB 時必須用 `VSEARCH_XCACHE_CHAIN=host`：`gpu` 模式下，頁可能在該批 fetch 和 rerank 之間被擠出，rerank 的 `try_page` 只查 L1，找不到就報錯停下（v23 在 30M 遇到）。`host` 會重讀這些頁並計數（`refetch`，每輪 1–9 頁）。
- 都只用一顆 SSD（`xmem-sn850x`，WD_BLACK SN850X）。**沒有跑兩顆 SSD 的 L2 版本**；前面「兩顆 SSD」各節是 L1 4 GiB、無 L2，不要混在一起比。
- A0–A3 一致、`bad=0`、兩份副本前後不變（沒有寫入）。

方法：
```bash
H=VSEARCH_XCACHE_CHAIN=host
C="uring records 1 1 256;xcache pages 1 1 256 VSEARCH_CACHE_PAGES=65536 $H;xcache pages 1 1 256 VSEARCH_CACHE_PAGES=65536 VSEARCH_L2_PAGES=1048576 $H"
for D in 10M 30M 40M 50M 100M; do L2EXP=1 CFGS="$C" DATASET=$D OUT=/dev/shm/l2s-$D LOGS=twossd-$D-l2sweep bash apps/vsearch/opt/twossd.sh || break; done
for D in 10M 30M; do L2EXP=1 LOADS="none ram cpu both" CFGS="$C" DATASET=$D OUT=/dev/shm/l2busy-$D LOGS=twossd-$D-l2busy bash apps/vsearch/opt/twossd.sh || break; done
```
開 L2 時 `LOADS` 不要加 `max`：L2 要 pin 4 GiB，`twossd.sh` 的兩個記憶體檢查分開算、沒有相加。

#### 資料量掃描（QPS；括號為相對 io_uring）

| 資料 | io_uring | BaM design（無 L2） | xmem + DRAM（L2） | 頁／批 uring / 無 L2 / L2 |
|---|---|---|---|---|
| 10M | 11,389 | 12,002（+5.4%） | **15,341（+34.7%）** | 5,979 / 5,595 / 4,120 |
| 30M | 11,339 | 11,339（0.0%） | **12,503（+10.3%）** | 5,994 / 5,874 / 5,090 |
| 40M | 11,350 | 11,306（−0.4%） | **12,129（+6.9%）** | 5,995 / 5,899 / 5,234 |
| 50M | 11,187 | 10,691（−4.4%，p99 47 ms） | **11,251（+0.6%）** | 5,996 / 5,915 / 5,320 |
| 100M | 11,215 | 11,065（−1.3%） | **11,358（+1.3%）** | 5,998 / 5,961 / 5,506 |

省下的 SSD 讀取（1 − 頁／批 ÷ uring 頁／批）和理論上限（1 − L2 執行的不同頁數 `ssd_reads` ÷ 105 批總頁數）：

| 資料 | 無 L2 | L2 | 上限 |
|---|---|---|---|
| 10M | 6.4% | 31.1% | 29.7% |
| 30M | 2.0% | 15.1% | 14.4% |
| 40M | 1.6% | 12.7% | 12.1% |
| 50M | 1.4% | 11.3% | 10.8% |
| 100M | 0.6% | 8.2% | 7.8% |

- L2 幾乎拿回所有可重用的頁（L2 欄略高於上限，是因為上限用 105 批、頁／批只算測量的 100 批）；只有 256 MiB VRAM 時只拿到一小部分。
- 資料越大，批次之間重用的頁越少，L2 的好處跟著變小；50M 以上幾乎打平。
- 不要用 cache 表的 `l1_hits` 算命中率：fetch 和 rerank 的 `try_page` 各算一次，會重複計算。
- 學長在 H100（Micron 9550 Gen5、單通道 DDR5-4800）上測，L2 反而較慢：SSD 快一倍，擠出頁複製到 DRAM 的成本超過省下的 SSD 讀取（每省一次讀取約要 4–14 次擠出複製，10M→100M）。4070 這台 SSD 是瓶頸、DRAM 頻寬有餘（L2 流量約 0.9 GB/s），所以 L2 有用。改善方向：更嚴格的 L2 收納策略（未做）。

#### 忙碌主機（QPS；括號為相對自己無壓力）

| 壓力 | 10M uring | 10M 無 L2 | 10M L2 | 30M uring | 30M 無 L2 | 30M L2 |
|---|---|---|---|---|---|---|
| `none` | 11,216 | 11,860 | 15,141 | 10,647 | 10,679 | 11,816 |
| `ram` | 11,130（−0.8%） | 11,871（+0.1%） | 15,120（−0.1%） | 10,571（−0.7%） | 10,691（+0.1%） | 11,772（−0.4%） |
| `cpu` | 6,946（−38.1%） | 10,698（−9.8%） | 13,450（−11.2%） | 6,791（−36.2%） | 8,914（−16.5%） | 10,216（−13.5%） |
| `both` | 6,680（−40.4%） | 10,512（−11.4%） | 13,630（−10.0%） | 6,570（−38.3%） | 8,878（−16.9%） | 10,075（−14.7%） |

- 搶 CPU：uring −36% 到 −40%，xmem −10% 到 −17%，有沒有 L2 掉得差不多。L2 的查詢與複製都在 GPU 執行緒上，命中數在壓力下不變，所以不會讓 xmem 更怕 CPU 被搶。30M 的 L2（−13.5%）比無 L2（−16.5%）少掉一點是雜訊：10M 方向相反，30M 第一輪也較快約 5%。
- 等 CPU 的時間（每萬查詢）：uring 1.61–1.64 s；xmem 無 L2 0.47 / 0.56 s，L2 0.37 / 0.49 s（10M / 30M）。
- 搶 RAM 頻寬：全部在 0.8% 以內；`ram` 時 probe 還剩 13.8 GB/s，L2 只要約 0.9 GB/s。
- 跟上面「兩顆 SSD」忙碌主機的百分比（uring −57% 到 −62%）不同：一顆 SSD 時瓶頸在 SSD，CPU 被搶的影響比例較小；每萬查詢的等待秒數兩者相近。

原始資料：sky-desktop `~/apple/logs/twossd-{10M,30M,40M,50M,100M}-l2sweep/`、`twossd-30M-l2/`、`twossd-{10M,30M}-l2busy/`。

### 兩顆 SSD：100M 的 fetch 執行緒數與 block 大小（v18 `23da68e`、v19 `c5bb2a1`；各 3 輪中位數；12/19）

問題：上一節的 xcache 把 search 拖慢約 0.23 ms，是不是 fetch kernel 跟 FAISS 搶 GPU？`twossd.sh` 的每組設定可另帶 `VSEARCH_FETCH_THREADS`、`VSEARCH_FETCH_BLOCK`（每個 block 幾條執行緒，v19 新增，預設 128）。原始資料：sky-desktop `~/apple/logs/twossd-100M-ft/`（第一次）、`twossd-100M-fb/`（第二次）。

第一次：改執行緒數（block 128）

| 設定 | QPS | 相對 uring | search | 每批間隔 | 瓶頸 |
|---|---|---|---|---|---|
| uring Records 4 ring | 20,319 | — | 4.65 | 4.92 | search + pages 0.22 |
| xcache fetch 2048（預設） | 20,421 | +0.5% | 4.88 | 4.90 | search |
| **xcache fetch 1024** | **21,004** | **+3.4%** | 4.75 | 4.76 | search |
| xcache fetch 512 | 18,712 | −7.9% | 4.74 | 5.34 | 讀取 |

第二次：改 block 大小，並獨立重跑 fetch 1024

| 設定 | QPS | 相對 uring | search | p50 | p99 | read |
|---|---|---|---|---|---|---|
| uring Records 4 ring | 20,290 | — | 4.65 | 9.75 | 10.23 | 4.07 |
| xcache fetch 2048、block 128 | 20,464 | +0.9% | 4.88 | 9.76 | 10.14 | 5.50 |
| xcache fetch 2048、block 512 | 20,530 | +1.2% | 4.88 | 9.74 | 10.10 | 5.14 |
| **xcache fetch 1024、block 128** | **21,018** | **+3.6%** | 4.75 | 9.50 | 9.94 | 5.21 |

正確性：兩次的 A0 前後整份一致、A1 0 錯誤、recall 0.9725/0.9732、`bad=0`。第一次略過 A2；第二次 A2 對 fetch 2048 / block 128、2048 / 512、1024 / 128 都逐筆比對，全部一致。

- 減少 fetch 執行緒，search 就變快（4.88 → 4.75 ms），QPS 跟著上升，兩次都重現：fetch kernel 確實拖慢 search。
- block 128 → 512（16 個 block → 4 個）：search 不變（4.88），QPS 只多 0.3%。執行緒集中在較少的 SM 上沒有用，拖慢的程度跟執行緒總數有關，不是跟散在幾個 SM 有關。實際搶的是哪種資源（暫存器總量、輪詢、其他）仍未確定。
- block 1024 開不起來：kernel 的暫存器用量使上限為每個 block 512 條。
- 執行緒太少（512）時在飛的讀取不夠，讀取變成瓶頸。
- 剩餘空間：search 完全不被拖慢時約 100 / 4.65 ms ≈ 21.5K（推算），比 fetch 1024 再多約 2.3%。
- 1024 只適用於「search 是瓶頸」的 100M 兩顆碟；一顆碟時讀取是瓶頸，預設維持 2048。報告時要標明用的值。

### L2（主機記憶體層）與預取的討論（12/17）

- xmem 有 L2（`xmem::device` 的 `n2`）和 warm start（`xmem::adopt_l2`，`cache.cuh:1000`），可以把頁面先放進主機記憶體，GPU 再透過 PCIe 直接讀，不經 CPU。
- 「資料一開始在 SSD，背景同時往 L1、L2 搬」在吞吐量上限的情境不會變快：每一頁都要從 SSD 讀一次，SSD 已 97% 忙碌；預取猜對只是把同一次讀取提早做，猜錯是白讀。100M 的實驗時間（約 0.775 s / 100 批）就等於 SSD 讀完所有不同頁的時間（約 0.78 s）。
- 有用的情境：SSD 有空閒時（流量低於容量的 open-loop），預取熱門頁可降低延遲；或在服務開始前整份預先載入（約 14 s，變成「資料在主機記憶體」的情境，需要 41 GB pinned 記憶體、要學長同意，且需加 uring + page cache 的對照才公平）。列為未來工作。

---

## 給 profile 的人（lch）的參考資料

### 重現方式

- 機器：sky-desktop（RTX 4070 SUPER 12 GB、BAR1 16 GiB、SSD WD_BLACK SN850X 2TB），執行檔 `~/apple/xmem-opt/build/apps/vsearch/vsearch`（v5，`0581c57`）。
- 一定要照 `~/README.md` 的規則：用 `xmem-sn850x`、拿 `/tmp/sky-box-lock`、確認該碟沒有掛載點，需要 `sudo`。
- 共同參數：`VSEARCH_BATCH=100 VSEARCH_R=60 VSEARCH_NPROBE=128 VSEARCH_WARM=5 VSEARCH_BATCHES=100 VSEARCH_QPS=0 VSEARCH_DEPTH=256 VSEARCH_RINGS=1 VSEARCH_CHUNK=1024 VSEARCH_FIXED=0 XMEM_QUEUES=8`。
- 10M：`VSEARCH_INDEX=~/deps/data/deep10M.ivf65536_pq32.faissindex`、`VSEARCH_QUERIES=~/deps/data/query.public.10K.fbin`、`VSEARCH_GT=~/deps/data/gt10M-top100.bin`，`vsearch ARM 0 4096000000`。
- 100M：見上面「DEEP100M」，`vsearch ARM 8589934592 40960000000`。
- 版本切換：`ARM` 參數（`uring`、`gpu`、`xcache`、`vram`）＋ `VSEARCH_PIPELINE=1|2`；xcache 另有 `VSEARCH_FETCH_THREADS`、`VSEARCH_CACHE_PAGES`；`VSEARCH_READ_PRIORITY` 無效果，可忽略。

### 原始資料位置（sky-desktop）

| 檔案 | 實驗 |
|---|---|
| `~/apple/logs/sweep.txt` | SYNTH 的 depth 掃描（uring 對 gpu） |
| `~/apple/logs/base.txt` | 同碟基準（uring V0/V2、gpu V0） |
| `~/apple/logs/cmp.txt` | gpu V2 對 uring V2（10M） |
| `~/apple/logs/xc.txt` | xcache 快取熱度（warm 5 / 50 / 100） |
| `~/apple/logs/final.txt` | 10M 正式比較（vram、xcache V2，v4） |
| `~/apple/logs/m100.txt` | 100M 正式比較（v4） |
| `~/apple/logs/v5.txt` | 優先權、fetch 執行緒、快取容量 A/B |
| `~/apple/logs/sweep-ft.txt`、`final100.txt` | fetch 執行緒細掃、100M 正式比較（v5） |
| `~/apple/logs/v6.txt` | v6 量測 |
| `~/apple/logs/v7.txt` | **最終成績（v7）** |
| `~/apple/logs/*.log` | 每次執行的完整輸出（含每批的資料列） |
| `~/apple/prof/*.nsys-rep` | nsys 錄影（v5 fetch 約 6,000 / 2048、v6 fetch 2048） |
| `~/apple/logs/mempressure-10M-1218/` | 記憶體壓力 10M（12/18） |
| `~/apple/logs/mempressure-100M-1219/` | 記憶體壓力 100M（12/19 第一次） |
| `~/apple/logs/mempressure/`、`mempressure-100M/` | 記憶體壓力 10M、100M 同一次連續執行（12/19） |
| `~/apple/logs/twossd/`、`twossd-sep/`、`twossd-sep2/` | 兩顆 SSD 10M（12/18） |
| `~/apple/logs/twossd-100M/` | 兩顆 SSD 100M（12/19） |
| `~/apple/logs/twossd-100M-ft/`、`twossd-100M-fb/` | 兩顆 SSD 100M：fetch 執行緒數、block 大小（12/19） |
| `~/apple/logs/twossd-30M/`、`twossd-40M/`、`twossd-50M/` | 30M–50M，一顆與兩顆 SSD（12/19） |
| `~/apple/logs/twossd-busy/`、`twossd-30M-busy/` | 忙碌主機 10M、30M（12/19） |
| `~/apple/logs/twossd-*-l2sweep/`、`twossd-30M-l2/`、`twossd-*-l2busy/` | L2 實驗，一顆 SSD：資料量掃描、忙碌主機（12/21） |
| `~/apple/copy100m-check.txt`、`copy100m-write.txt` | 100M 寫入 `xmem` 的檢查與寫入輸出 |

### 建議 profile 的重點

| 重點 | 預期看到什麼 | 工具 |
|---|---|---|
| 主機記憶體流量 | uring 每查詢約 49 萬位元組經過主機記憶體（12K QPS ≈ 5.9 GB/s），gpu / xcache 為 0 | 主機端記憶體頻寬計數器（例如 `perf` 的 uncore 事件，或 `pcm-memory` 如有安裝） |
| CPU 時間 | uring 要 io_uring 執行緒與複製；gpu / xcache 的 CPU 只負責送 kernel | `/usr/bin/time` 或 `perf stat`（索引載入的 CPU 成本各版本相同，比較差值） |
| GPU timeline | V2 版本的 search 和讀取是否重疊；xcache fetch 6,000 對 512 執行緒時 FAISS 是否被拖慢 | `nsys`（安全） |
| SM 使用率 | fetch 執行緒多時 SM 被佔住 | `nsys` 的 GPU metrics |

**不要用 `ncu` 去 profile 會發 NVMe I/O 的 kernel**（`gpu_reads`、`gpu_pipe_reads`、`xcache_fetch`、`xcache_rerank`）：ncu 會重播 kernel，NVMe 命令與 doorbell 無法還原，可能讓 SSD 控制器卡死。要分析 FAISS 或 rerank kernel，用 `vram` arm（不碰 SSD）。

### 關鍵數字摘要

- 最終成績見上面「最終成績：E16」：xcache V2 比 Jessie 最好的 uring V2 Records，10M 快 39.8%（17,031 對 12,181），100M 快 5.4%（12,911 對 12,254），逐筆比對完全一致。完整交接文件：`lch-handoff.md`。
- 三種 SSD 讀法都受 SSD IOPS 限制（約 70 萬）；xmem 版本經主機記憶體的流量為 0。
- v7 起 `VSEARCH_FETCH_THREADS` 預設 2048；設 0 可重現「每候選一個執行緒」拖慢 FAISS 的情況（nsys 對照用）。
- 已有的 nsys 錄影：`~/apple/prof/prof-xc-all.nsys-rep`（v5，fetch 約 6,000）、`prof-xc-2048.nsys-rep`（v5）、`prof-v6-2048.nsys-rep`（v6）。

---

## 待辦

- [x] 100M：smoke test、正式比較（uring V2 / gpu V2 / xcache V2）。
- [x] 讀取 / fetch stream 設高優先權：無效。
- [x] 100M 快取大小掃描（往下掃 0.5 / 1 / 2 / 4 GiB）。
- [x] fetch 執行緒數細掃（384 / 512 / 768 / 1024 / 2048）：2048 最佳。
- [x] 正式 3 輪比較（100M）：xcache V2 fetch 2048 = 12,799，比 uring V2 快 6.1%。
- [x] fetch 3072 / 4096 再掃一次：2048–3072 最佳，4096 變差。
- [x] 10M 用 fetch 2048 重測：17,044，比 fetch 約 6,000 快 11%。
- [x] v6 的 nsys 空隙分析：空隙 0.281 → 0.242 ms，「profiler 開銷」假說不成立。
- [x] `VSEARCH_FETCH_THREADS` 預設值改成 2048（v7）。
- [x] v7 完整正式重測（10M 7 組、100M 6 組，3 輪交錯）。
- [x] E16：照 Jessie 的定義（5 輪中位數、`OMP_NUM_THREADS=2`、加入 Records 模式）重測，加上 `compare_results.py` 逐筆比對（7 組全部一致）。
- [x] 給 lch 的交接文件：`lch-handoff.md`。
- [x] `xmem-opt` 分支推上 GitHub（`origin/xmem-opt` = `355393e`，12/17）。
- [x] L2 主機記憶體層（L1 256 MiB + L2 4 GiB，一顆 SSD）：10M–100M 掃描、10M／30M 忙碌主機（v24，12/21）。
- [ ] L2 實驗的兩顆 SSD 版本（未跑）。
- [ ] （未來）L2 主機記憶體層：服務前整份預先載入的分層記憶體情境（需 41 GB pinned 記憶體、學長同意、uring + page cache 對照）。
- [ ] （未來）下一批 fetch 直接排在 GPU 上，消除剩下約 0.24 ms 的空隙（上限約 3%）。
- [x] nsys timeline（v5）：互搶證實；fetch 已在 SSD 極限；每批 SSD 閒置 0.28 ms → v6 修正。
- [x] v6 量測（10M、100M），並用 nsys 確認空檔變小（v6 兩輪；空檔 0.281 → 0.242 ms；v7 已完整重測）。
- [x] 實驗 log 從 `/dev/shm` 複製到 `~/apple/logs`（11 個結果摘要 `.txt`、131 個單次 `.log`，共 1.5 MB）；nsys 錄影在 `~/apple/prof`。
- [x] 量 CPU 時間：uring 與 xcache，10M、30M 兩顆 SSD（v22，見「忙碌主機」）；user / sys 沒有分開。
- [ ] 資料依 IVF 叢集重排（減少每批頁數；會一起改善 uring，屬共同優化；工作量大）。
- [ ] 給 lch 的交接：怎麼跑、哪些版本、要 profile 什麼（host_bytes、CPU 使用率、PCIe 流量）。
- [ ] 問學長：他 `xmem` 分割區 16–55 GiB 的「100M」是什麼資料。
