# M14：xmem L1/L2 Cache Demo（L1 256 MiB、L2 4 GiB）

2026-12-22 依原始碼整理。只在本機驗證過；遠端編譯、GPU、SSD 與效能都還沒有測。

## 1. 版本

| 項目 | 值 |
|---|---|
| 使用的 branch / commit | `xmem-opt` / `1ef478d17cea76b69cb4a9619bf32cb65ddd18af` |
| 先前 Demo 的版本 | `0792c54a2d5614a6c184b44448d2da8780964b79` |
| 依據 | 本機 `origin/xmem-opt`，最後一次 fetch 是 2026-12-21 23:56 |
| 另一條 branch | `origin/xmem-opt-h100`（`dce2358`），也從 `0792c54` 分出，**沒有**併入 `xmem-opt`；兩邊的 `opt/xcache.cuh` 合併會衝突 |

`lch-handoff.md` 是 12/17 的版本，寫的最新 commit 是 `f8af7ad`，沒有提到 L2。L2 的依據是原始碼和 `opt/twossd.sh` 的 `L2EXP`。

## 2. `0792c54` → `1ef478d` 的差異

| Commit | 內容 |
|---|---|
| `ba19055` | `xcache.cuh` 讀 `VSEARCH_L2_PAGES`，傳給 `xmem::device`；啟動行多 `l2_pages`，結尾行多 `l2_hits`；`twossd.sh` 加 `L2EXP=1` |
| `591a215` | `twossd.sh` 接受 `VSEARCH_XCACHE_CHAIN`，小 L1 的兩組改用 `host` |
| `95f6845` | Demo Suite（M01–M13） |
| `1ef478d` | 合併以上兩邊 |

| 範圍 | 變動 |
|---|---|
| xmem 核心（`include/`、`kernel/`、`arbiter/`） | 無。L2 原本就在 `cache.cuh`，這次只是讓 VSearch 開啟它。kernel module 不必因此重編 |
| Reader | 只有 `opt/xcache.cuh`；uring、gpu 沒有變 |
| Pipeline | 無。V2 流水線、`host` / `gpu` chain、`VSEARCH_FETCH_OVERLAP` 都一樣 |
| 環境變數 | 新增 `VSEARCH_L2_PAGES`（預設 0，不開 L2） |
| CLI | 無，仍是 `vsearch ARM FIRST LEN` |
| stdout TSV | 格式無變動 |
| Dataset、index、query、truth、raw range | 相關程式無變動，DEEP30M 設定可沿用 |

`xmem-opt-h100` 另外有 `VSEARCH_SPLIT`、有寫入順序保證的 GPU 上的 overlap、`VSEARCH_URING_CACHE`、`VSEARCH_DIRECT`。這些不在本次 Demo 內。

## 3. L1 / L2 設定

單位是 **4 KiB 頁數**，不是 bytes 或 MiB。

| | 大小 | 計算 | Runner | 環境變數 |
|---|---|---|---|---|
| L1（GPU VRAM） | 256 MiB | 268435456 / 4096 = 65536 | `--cache-pages 65536` | `VSEARCH_CACHE_PAGES=65536` |
| L2（pinned host RAM） | 4 GiB | 4294967296 / 4096 = 1048576 | `--l2-pages 1048576` | `VSEARCH_L2_PAGES=1048576` |

- `XMEM_L1_BYTES`、`XMEM_L2_BYTES` 是 `xmem::store` 用的，對 VSearch 的 xcache 沒有作用。
- L1 至少要 2 × BATCH × R 頁。B=100、R=60 時是 12000；B=512 時是 61440，仍小於 65536。
- Runner 的預設值沒有改（L1 4 GiB、無 L2），新設定要明確加參數。

**Chain 用 `host`**，也就是 runner 的預設。`twossd.sh` 記錄 12/21 在 30M 上，256 MiB 的 L1 在 `gpu` chain 下發生過頁面在 re-rank 前被淘汰。`gpu` 遇到這種情況會報錯中止；`host` 會重讀，最多 4 次，次數記在 `retries`。L1 為 4 GiB 時兩種都能用。

## 4. 資料路徑（`include/xmem/cache.cuh`）

| 情況 | 路徑 | 計數器 |
|---|---|---|
| L1 hit | GPU 直接讀 VRAM | `L1_HITS`：每個 warp、每個不同頁加 1；fetch 和 re-rank 兩個 kernel 都會加 |
| L1 miss、L2 hit | GPU thread 經 PCIe 把整頁從 host RAM 複製到 L1，再讀 | `L2_HITS`：每複製一頁加 1 |
| L1、L2 都 miss | GPU 發 NVMe read，SSD **直接寫進 L1**，不經過 L2 | `SSD_READS`：每頁加 1 |
| L1 淘汰 | Clock 選出頁面；乾淨頁可能複製到 L2，或沿用它在 L2 的舊副本，不被接納時直接丟棄 | 沒有計數器 |
| L2 淘汰 | Clock 加存取頻率；乾淨頁直接丟棄 | 沒有計數器 |
| 寫入 SSD | 不應發生；`SSD_WRITES` 一變動程式就停止 | `SSD_WRITES` |

xcache 用整頁模式（`cursor::page`）取頁，所以 L2 頁一定先搬回 L1，不會在 host RAM 就地讀取。

## 5. Metrics 與 Dashboard 解讀

「推導」是用計數器計算的邏輯量；所有 payload 都不是實測的 PCIe / DMA 流量。

| Dashboard 欄位 | 來源 | 注意 |
|---|---|---|
| L1 / L2 capacity | 設定值，並與 binary 啟動行核對 | 不符時該次標為 failed |
| L1 hits | `l1_hits` | warp 查詢次數，不能和頁數相除，所以 **L1 hit rate 是 N/A** |
| L1 page fills | 推導：L2 hits + SSD reads | 等於補進 L1 的頁數，可視為 L1 miss 的頁數 |
| L2 hits | `l2_hits` | 頁數 |
| L2 misses | 推導：SSD reads | 進到 SSD 的頁都是 L2 沒有的頁 |
| L2 share of L1 fills | 推導：L2 hits / L1 page fills | 兩邊都是頁數，可以相除；這不是整體 hit rate |
| L2→GPU payload | 推導：L2 hits × 4096 | |
| SSD payload、Direct SSD→GPU | TSV `drive_bytes` | 只含正式量測批次，執行中會更新 |
| Host staging | 0 | 只代表 SSD read 不落在 host RAM，不代表資料沒經過 host RAM |
| H2D vector payload、Logical host traffic | 開 L2 時為 N/A | TSV 的 `host_bytes` 在 xcache 固定是 0，沒有算入 L1↔L2 的複製 |
| QPS、P50 / P99、Recall@10、sampled byte check | 最後的 `summary` 行 | byte check 最多抽 8 個候選，不是逐筆比對 |

- L1/L2 計數器只在**程式結束時印一次，而且包含暖身**，執行中會顯示 N/A。
- 分母不同：L2→GPU bytes/query 用「暖身 + 量測」的查詢數；SSD bytes/query 只用量測的查詢數。
- L2 是 pinned RAM，會反映在系統 Host RAM，也可能反映在 process RSS。

### 查詢會重複，這會影響結論

DEEP30M 只有 10,000 筆查詢，B=100 時每 100 批重複一次。一輪最多用到 10,000 × 60 = 600,000 個候選頁，少於 L2 的 1,048,576 格。所以從第二輪起，xmem 的 SSD 讀取應該會很少，io_uring 則每批都要重讀 SSD。4800 批等於跑 48 輪，量到的主要是**快取已暖的重複工作負載**。

- 想看第一次遇到查詢的表現，用 `--warm 5 --batches 95`，剛好一輪。
- 報告正式結果時要說明查詢有重複。原本 4 GiB L1 的設定也有同樣情況。

## 6. Demo 的修改

| 檔案 | 修改 |
|---|---|
| `runner.py` | `--l2-pages`；傳入 `VSEARCH_L2_PAGES`；`MemAvailable` 要有 L2 + 8 GiB（和 `twossd.sh` 相同）；`comparison.csv` 多了 L1/L2 欄位 |
| `metrics.py` | 解析啟動行和 `l2_hits`；推導值；開 L2 時把不知道的量改為 N/A；用舊 binary 或容量不符時判為失敗 |
| `index.html` | L1/L2 容量、資料路徑、計數與比較表 |
| `monitor.py` | 只改模擬資料 |
| `test_demo.py` | 新增 7 個測試 |
| `README.md`、`REMOTE_USAGE.md`、`DEMO_SCRIPT.md`、`STATUS.md`、本文件 | 說明 |

`hardware.py`、shell script、`deep30m.example.json`、實驗工具和 xmem 原始碼都沒有改。Baseline 的執行方式不變。`config.json` 多了 `l2_pages`，所以 M14 之前建立的 session 不能用新 runner 接續，但仍可重播。

## 7. 部署

Bundle 只含已 commit 的內容，所以 M14 修改另外用 `vsearch-demo-m14.tar.gz` 傳送。以下在 Windows PowerShell 執行，把 `USER@HOST` 換成實際值：

```powershell
cd C:\Users\user\nthucs\Virtualization\FinalProject
scp xmem-opt-1ef478d.bundle vsearch-demo-m14.tar.gz USER@HOST:
```

遠端使用新目錄，不動既有的 checkout：

```bash
cd "$HOME"
test ! -e "$HOME/lch-xmem-m14" && git clone -b xmem-opt xmem-opt-1ef478d.bundle "$HOME/lch-xmem-m14"
cd "$HOME/lch-xmem-m14"
git rev-parse HEAD    # 1ef478d17cea76b69cb4a9619bf32cb65ddd18af
tar -xzf "$HOME/vsearch-demo-m14.tar.gz"
git status --short    # 9 個 M 和 1 個 ??，都在 apps/vsearch/demo/
grep -c __threadfence_system include/xmem/nvme.cuh    # 至少 1

export CUDA_HOME=/usr/local/cuda-13.4 PATH="/usr/local/cuda-13.4/bin:$PATH"
export FAISS_DIR="$HOME/deps/faiss-1.16.1" URING_DIR="$HOME/deps/liburing-2.15"
export CCCL="$HOME/xmem/build/_deps/cccl-3.5.0"
export LD_LIBRARY_PATH="$FAISS_DIR/lib:$URING_DIR/lib:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
make -j"$(nproc)" vsearch
grep -c VSEARCH_L2_PAGES build/apps/vsearch/vsearch    # 至少 1，否則是舊 binary
```

路徑取自既有的 `REMOTE_USAGE.md`，不同時請改成實際位置。Python 環境沿用 `$HOME/venvs/vsearch-demo`，建立方式見該文件第 1 節。

## 8. 執行

先依 `REMOTE_USAGE.md` 第 2 節確認 raw range，並和機器管理者確認可以使用。只使用 `xmem-sn850x`。

```bash
cd "$HOME/lch-xmem-m14/apps/vsearch/demo"
export APP="$HOME/lch-xmem-m14/build/apps/vsearch/vsearch"
export PY="$HOME/venvs/vsearch-demo/bin/python"
export OUT="$HOME/vsearch-demo-m14-results"
mkdir -p "$OUT"
sed "s|\${HOME}|$HOME|g" deep30m.example.json > "$OUT/deep30m.json"    # sudo 會改變 HOME，所以用絕對路徑

COMMON=(--manifest "$OUT/deep30m.json" --binary "$APP" --output "$OUT"
  --raw-device /dev/disk/by-partlabel/xmem-sn850x --raw-first 8589934592 --raw-length 12288000000
  --batch-size 100 --warm 5 --interval 1 --timeout 300
  --cache-pages 65536 --l2-pages 1048576 --chain host)
run() { sudo env LD_LIBRARY_PATH="$LD_LIBRARY_PATH" "$PY" runner.py "${COMMON[@]}" --confirm-raw "$@"; }
```

**Dry run**，不需要 sudo，也不碰裝置：

```bash
"$PY" runner.py "${COMMON[@]}" --mode compare --batches 95 --dry-run
```

**Preflight**，不啟動工作負載：

```bash
run --mode compare --batches 95 --preflight
```

應看到 `xcache L1 256 MiB VRAM, L2 4096 MiB pinned host RAM` 和 `Preflight passed`。若只因 Chrome 的 GPU process 被拒絕，確認後在每次 `run` 加上 `--allow-desktop-gpu`。

**Dashboard**，另開終端機，用一般使用者執行：

```bash
"$HOME/venvs/vsearch-demo/bin/python" "$HOME/lch-xmem-m14/apps/vsearch/demo/monitor.py" \
  --output "$HOME/vsearch-demo-m14-results" --port 8765 --interval 1
```

在 Windows 執行 `ssh -N -L 8765:127.0.0.1:8765 USER@HOST`，再開 http://127.0.0.1:8765 。舊的 monitor 若還佔用 8765，先停掉它或換 port。

**Smoke test**，10 批：

```bash
S="smoke-$(date +%H%M%S)"
run --mode xmem --batches 10 --session "$S"
sudo grep "vsearch: xcache" "$OUT/$S/xmem/stderr.txt"
```

啟動行要有 `cache_pages=65536 l2_pages=1048576`，結尾行要有 `l2_hits=` 和 `ssd_writes=0`。10 批填不滿 L1，所以 `l2_hits=0` 是正常的。

**Short rehearsal**，查詢剛好一輪：

```bash
run --mode compare --batches 95 --session "rehearsal-$(date +%H%M%S)"
```

確認兩邊都是 completed、sampled byte check 是 PASS、兩邊 recall 相同，並記下 `l2_hits` 和 `retries`。`twossd.sh` 的 30M 參考 recall 是 0.9655 / 0.9657（100 批）；95 批的平均會略有不同。

**Formal demo**，先跑 baseline 再跑 xmem：

```bash
SESSION="demo-$(date +%Y%m%d-%H%M%S)"
run --mode baseline --batches 4800 --session "$SESSION"
run --mode xmem --batches 4800 --session "$SESSION"
sudo cat "$OUT/$SESSION/comparison.csv"
```

4800 是估計值；依 rehearsal 的 QPS 調整，兩邊必須用相同批數。

**對照組**（選用），用來分辨 L2 的效果。每組用新的 session，後面的參數會覆蓋 `COMMON`：

```bash
run --mode xmem --batches 4800 --session "l1only-$(date +%H%M%S)" --l2-pages 0
run --mode xmem --batches 4800 --session "l1-4g-$(date +%H%M%S)" --cache-pages 1048576 --l2-pages 0
```

## 9. 尚未驗證與已知限制

- **沒有效能數據。** Repository 裡沒有 256 MiB + 4 GiB 的結果。組員的 `L2EXP` 用兩顆 SSD，uring 用 4 rings；本 Demo 是單顆 SSD、1 ring，數字不能直接互比。
- **不要預設它比 4 GiB L1 快。** L2 hit 仍要經過 PCIe。這個設定較適合說明「少用 VRAM，仍減少 SSD 讀取」。
- **開 L2 後不能再說「資料完全不經過主機記憶體」。** 只有 SSD read 直接進 VRAM；淘汰到 L2 和 L2 hit 都經過 host RAM。
- **需要請組員確認的正確性問題。** 這張 GPU 需要主機 flush 才保證看得到 SSD 剛寫入的資料。`xmem-opt-h100` 因此禁止在這類 GPU 上同時用 L2 和 overlap，因為頁面可能在 flush 前就被複製到 L2。本 Demo 固定 `VSEARCH_FETCH_OVERLAP=0`，避開了該情況。同一個 fetch kernel 內讀入又淘汰，理論上也有相同風險；L1 遠大於一批的頁數，所以機率應該很低，但我只讀了程式，沒有測過。請向組員索取 `twossd.sh` A3（105 批逐筆比對）在 L2 設定下的結果。
- 執行中看不到 L2 hits；沒有淘汰次數、L1→L2 複製量、L1 hit rate、實測 DMA 流量。
- 遠端編譯、4 GiB pinned 配置、實際的 `MemAvailable`、raw range 的內容和新 Dashboard 的瀏覽器畫面都未驗證。
- `twossd.sh` 會對系統碟所在的 `xmem` 分割區做 GPU 讀取，不屬於本 Demo，請勿自行執行。
