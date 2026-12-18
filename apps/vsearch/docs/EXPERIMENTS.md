# Conventional Baseline Experiments

**Implementation:** `a43a14e`（核心搜尋）、`5bf5eea`（Automation）、`a0a3871`（DEEP Preparation / 最終工具）。

**Task IDs:** V01–V13、E01–E17。相關 P0–P4 見 [IMPLEMENTATION.md](IMPLEMENTATION.md)，D/R/G Tasks 見 [DATASET.md](DATASET.md)，重現指令見 [USAGE.md](USAGE.md)。

## 1. Experimental setup

RTX 4070 SUPER（12,282 MiB physical VRAM）、Ryzen 7 9850X3D、約 30 GiB Host RAM、NVMe SSD、Linux 7.3.1-xmem、CUDA 13.4、FAISS 1.16.1、liburing 2.15。所有正式 Conventional Runs 使用 regular-file direct I/O，並遵守共享機器 Lock。此處不將 raw-device xmem 結果視為已完成比較。

| Mode | ARM | Placement | Pipeline depth |
|---|---|---|---:|
| VRAM | vram | packed | 1 |
| V0 Pages | uring | pages | 1 |
| V0 Records | uring | records | 1 |
| V1 Pages | uring | pages | 2 |
| V1 Records | uring | records | 2 |

正式共同設定：B=100、R=60、nprobe=128、warm=5、measured=100、QPS=0、depth=256、rings=1、chunk=1024、fixed=0、IOPOLL=SQPOLL=0、OMP_NUM_THREADS=2；各實驗的例外如下。固定 buffer 未要求註冊，不代表所有 host memory 未 pinned。E01–E10 使用原有 DEEP10M；E11–E13 使用同一新訓練模型的六個 nested prefixes。兩組 10M index 不同。E17 沿用 E13 的 DEEP100M dataset，補充 B=512 的 Control 與 Combined I/O Tuning 比較。

QPS = retired measured queries / measured wall time；latency 為 batch-level intended arrival 到結果完成（V1 為 host observation）。P50/P99/P999 是每次 run 的 batch percentiles，再取 repetitions 的 median，而非合併全部 samples。Stage durations 可重疊；read 包含 SSD、host staging、H2D 等工作。Drive/host bytes 為 logical accounting，非硬體 traffic。除另註外，數值為五次 repetitions 的 median；不把重複 query executions 當成獨立資料集。100 batches 時 P99/P999 幾乎無法區分，尾端估計須保守解讀。

## 2. Implementation validation (V01–V13)

| Task | Coverage | Result |
|---|---|---|
| V01 | Original / final build; dependency resolution | PASS |
| V02 | Host self-test | PASS |
| V03 | Scatter 192/192 | PASS |
| V04 | Production scheduler 108 cases | PASS |
| V05 | 42 injected failures + warm-up boundary | PASS |
| V06 | Worker publication, exception, stale ownership, shutdown | PASS |
| V07 | Binary formats and atomic publication | PASS |
| V08 | Core Python tests 23/23 on Linux | PASS |
| V09 | Original uring smoke (9,101.6 QPS, recall .9545) | PASS |
| V10 | Five-mode sampled verification | PASS |
| V11 | Five-mode exact comparison | PASS |
| V12 | Small fixture exhaustive verification | PASS |
| V13 | Pipeline stress and expected configuration rejection | PASS |

V10–V11：B=100、warm=2、measured=10，每 mode 8/8 sampled comparisons，四種 SSD modes 對 VRAM 的 exact comparisons 各涵蓋 1,200 queries（含 warm-up）；finite distance difference=0。V12–V13 共 77 jobs（2 preparation、33 searches、39 comparisons、3 expected rejections），全部符合 acceptance criteria。Fixture B=1/2、R=60、nprobe=1，包含 startup/drain、不同 arrival mode、rings、warm-up 與 batch count。Mock fault injection 不等於實際 kernel/device failure coverage。

- V10–V11: `deep10m-correctness.btPV5M/`
- V12–V13: `vsearch-ndsah89w/invocation-tdkqbsvl/collected-bx_4_ax3/`

## 3. E01 — Baseline Benchmark

**Tasks:** P0–P4, E01. **Objective:** 比較五種 conventional modes。共同設定，5 modes × 5 repetitions = 25 runs；250,000 measured query executions，全部成功，bad=0。

| Metric | VRAM | V0 Pages | V0 Records | V1 Pages | V1 Records |
|---|---|---|---|---|---|
| QPS | 32692.4 | 9079.6 | 9154.5 | 12583.6 | 12721.7 |
| QPS sample SD | 75.33 | 149.52 | 53.7 | 94.85 | 295.43 |
| P50 ms | 3.056 | 10.923 | 10.895 | 15.751 | 15.63 |
| P99/P999 ms | 3.083 | 12.324 | 12.247 | 17.489 | 17.599 |
| Search P50 ms | 2.732 | 2.738 | 2.737 | 2.745 | 2.733 |
| Planning P50 ms | 0.243 | 0.243 | 0.238 | 0.226 | 0.216 |
| Read P50 ms | 0 | 7.865 | 7.833 | 7.853 | 7.76 |
| Rerank P50 ms | 0.077 | 0.084 | 0.081 | 0.073 | 0.064 |
| Drive B/query | 0 | 244918 | 244918 | 244918 | 244918 |
| Host B/query | 0 | 489836 | 313998 | 489836 | 313998 |

ID recall .9582、tie recall .9583；VRAM 最快，SSD baseline 的主要 stage cost 為 read。

**Raw data:** `vsearch-9ky9t4fc/invocation-u5xne2fs/collected-wsapvapl/`（相對於 `~/vsearch-baseline/experiments/`）

## 4. E02 — Pipeline & Placement Ablation

沿用 E01 同一組 25 runs，並非額外 25 runs。V1/V0 Pages=1.386×、Records=1.390×；V0 Records/Pages=1.008×、V1 Records/Pages=1.011×；V1 Records/V0 Pages=1.401×。Records 的 logical host bytes 減少約 35.9%，但 SSD bytes 不變。Pipeline 提升 throughput 約 39%，同時 closed-loop P50 增加約 44%（Pages）及 43%（Records）。簡化 sum/max stage model 接近 1.39×，不能當作實測 physical overlap。

**Raw data:** `vsearch-9ky9t4fc/invocation-u5xne2fs/collected-wsapvapl/`（相對於 `~/vsearch-baseline/experiments/`）

## 5. E03 — Batch Size Sweep

**Configuration:** B=32,64,100,128,256,512,1000；5 modes × 7 sizes × 5 repetitions = 175 searches（另有 2 preparation jobs）。每次 10 query cycles，取 10,000 rows 內可整除 B 的最大 prefix。17,416,000 measured query executions；全部通過。不同 B 的實際 query prefix 與 latency sample count 略有不同。

#### achieved_qps

| Batch | VRAM | V0 Pages | V0 Records | V1 Pages | V1 Records |
|---|---|---|---|---|---|
| 32 | 26358.9000 | 7049.5000 | 7258.4000 | 10113.3000 | 10611.3000 |
| 64 | 32491.0000 | 8545.1000 | 8604.2000 | 11519.3000 | 11633.4000 |
| 100 | 32620.7000 | 8678.0000 | 8860.2000 | 12262.6000 | 12325.3000 |
| 128 | 35038.0000 | 9084.5000 | 9262.1000 | 12708.1000 | 12618.3000 |
| 256 | 34966.3000 | 9706.3000 | 9806.2000 | 13605.5000 | 13909.2000 |
| 512 | 35447.6000 | 10096.9000 | 10107.9000 | 14160.2000 | 14156.8000 |
| 1000 | 35731.8000 | 9748.7000 | 9746.6000 | 13944.8000 | 13900.0000 |

#### p50_ms

| Batch | VRAM | V0 Pages | V0 Records | V1 Pages | V1 Records |
|---|---|---|---|---|---|
| 32 | 1.2110 | 4.4710 | 4.3390 | 6.2690 | 5.9580 |
| 64 | 1.9670 | 7.4090 | 7.3460 | 11.0120 | 10.9090 |
| 100 | 3.0610 | 11.3450 | 11.1540 | 16.1460 | 16.1030 |
| 128 | 3.6480 | 13.8600 | 13.6210 | 19.9460 | 20.0380 |
| 256 | 7.3200 | 26.1270 | 25.9530 | 37.4700 | 36.7570 |
| 512 | 14.4360 | 50.6890 | 50.6340 | 72.1630 | 72.1570 |
| 1000 | 27.9640 | 103.4990 | 103.3990 | 142.5910 | 143.1290 |

#### p99_ms

| Batch | VRAM | V0 Pages | V0 Records | V1 Pages | V1 Records |
|---|---|---|---|---|---|
| 32 | 1.2330 | 5.6680 | 5.5070 | 7.6740 | 7.4070 |
| 64 | 1.9950 | 8.6460 | 8.6840 | 13.0120 | 12.6470 |
| 100 | 3.0910 | 13.7540 | 13.0440 | 18.9000 | 18.9570 |
| 128 | 3.6830 | 16.6220 | 16.5910 | 22.8690 | 23.7820 |
| 256 | 7.4030 | 28.7950 | 27.7580 | 39.6110 | 37.9050 |
| 512 | 14.5160 | 51.3780 | 51.4030 | 72.9720 | 73.0530 |
| 1000 | 28.1440 | 104.5610 | 104.2340 | 148.0630 | 148.0890 |

#### p999_ms

| Batch | VRAM | V0 Pages | V0 Records | V1 Pages | V1 Records |
|---|---|---|---|---|---|
| 32 | 1.2660 | 6.0150 | 5.8090 | 8.3350 | 8.0830 |
| 64 | 2.0140 | 9.3850 | 9.3420 | 14.2210 | 13.3500 |
| 100 | 3.2940 | 15.0560 | 13.8480 | 20.0480 | 20.8750 |
| 128 | 3.7210 | 18.1590 | 17.7850 | 24.1960 | 24.9090 |
| 256 | 7.4170 | 29.8520 | 29.0450 | 40.5890 | 38.3070 |
| 512 | 14.5230 | 51.4370 | 51.4850 | 73.0890 | 73.1160 |
| 1000 | 28.1440 | 104.5610 | 104.2340 | 148.0630 | 148.0890 |

B=512 的 V1 Pages 14,160.2 QPS 為此 sweep 最高 SSD throughput，與 Records 14,156.8 幾乎相同。B=1000 延遲接近翻倍而 throughput 略降。V1 相對同 placement V0 提升約 35–46%；不應只以最大 QPS 選擇 batch。

**Raw data:** `vsearch-w0blfq8e/invocation-xy2q07zd/collected-83ea9iue/`（相對於 `~/vsearch-baseline/experiments/`）

## 6. E04 — Queue Depth Sweep

E04–E06 共用一組 default control；四種 SSD modes、36 distinct configurations × 5 repetitions = 180 runs，1.8M measured executions，全部通過。每次只變更一個 I/O knob；其他維持共同設定。

#### achieved_qps

| Value | V0 Pages | V0 Records | V1 Pages | V1 Records |
|---|---|---|---|---|
| 64 | 7107.6000 | 7174.9000 | 9096.3000 | 9152.1000 |
| 128 | 8580.7000 | 8630.9000 | 11659.0000 | 11746.0000 |
| 256 | 9204.5000 | 9303.0000 | 12753.0000 | 12875.8000 |
| 512 | 9264.9000 | 9357.9000 | 12913.0000 | 13091.2000 |

#### p50_ms

| Value | V0 Pages | V0 Records | V1 Pages | V1 Records |
|---|---|---|---|---|
| 64 | 13.8670 | 13.7930 | 21.5910 | 21.5350 |
| 128 | 11.6120 | 11.5830 | 17.1020 | 16.9480 |
| 256 | 10.7960 | 10.6790 | 15.5600 | 15.3700 |
| 512 | 10.7410 | 10.6620 | 15.3860 | 15.1870 |

#### p99_ms

| Value | V0 Pages | V0 Records | V1 Pages | V1 Records |
|---|---|---|---|---|
| 64 | 16.0680 | 15.6420 | 25.1510 | 25.1910 |
| 128 | 12.4300 | 12.1530 | 18.0080 | 17.8690 |
| 256 | 12.1300 | 11.7670 | 16.8320 | 17.3330 |
| 512 | 11.5880 | 11.4840 | 16.7360 | 16.0320 |

Depth 64→512 的 V1 Records QPS +43.0%；256→512 僅小幅增加。較高 queue depth 可減少 I/O starvation，但不是所有裝置都相同。

**Raw data:** `vsearch-wvnv47l5/invocation-nz9ypm3e/collected-6xtdbbzp/`（相對於 `~/vsearch-baseline/experiments/`）

## 7. E05 — Ring Count Sweep

#### achieved_qps

| Value | V0 Pages | V0 Records | V1 Pages | V1 Records |
|---|---|---|---|---|
| 1 | 9204.5000 | 9303.0000 | 12753.0000 | 12875.8000 |
| 2 | 9132.6000 | 9301.0000 | 12711.0000 | 12955.1000 |
| 4 | 9012.2000 | 9294.4000 | 12457.9000 | 12957.9000 |

#### p50_ms

| Value | V0 Pages | V0 Records | V1 Pages | V1 Records |
|---|---|---|---|---|
| 1 | 10.7960 | 10.6790 | 15.5600 | 15.3700 |
| 2 | 10.9070 | 10.7450 | 15.6630 | 15.3260 |
| 4 | 11.0480 | 10.7480 | 15.9690 | 15.3410 |

#### p99_ms

| Value | V0 Pages | V0 Records | V1 Pages | V1 Records |
|---|---|---|---|---|
| 1 | 12.1300 | 11.7670 | 16.8320 | 17.3330 |
| 2 | 11.7810 | 11.3740 | 16.6060 | 16.6720 |
| 4 | 11.9410 | 11.4740 | 16.8650 | 16.3650 |

Rings=1 在三種 modes 最佳，V1 Records 使用 4 rings 僅提升約 0.64%；保留預設 1 ring。

**Raw data:** `vsearch-wvnv47l5/invocation-nz9ypm3e/collected-6xtdbbzp/`（相對於 `~/vsearch-baseline/experiments/`）

## 8. E06 — Chunk Size Sweep

#### achieved_qps

| Value | V0 Pages | V0 Records | V1 Pages | V1 Records |
|---|---|---|---|---|
| 128 | 9332.3000 | 9364.4000 | 13089.9000 | 13142.1000 |
| 512 | 9328.1000 | 9362.0000 | 13048.1000 | 13136.5000 |
| 1024 | 9204.5000 | 9303.0000 | 12753.0000 | 12875.8000 |
| 2048 | 9141.7000 | 9322.3000 | 12696.6000 | 13031.0000 |

#### p50_ms

| Value | V0 Pages | V0 Records | V1 Pages | V1 Records |
|---|---|---|---|---|
| 128 | 10.6690 | 10.6380 | 15.1590 | 15.1220 |
| 512 | 10.6970 | 10.6420 | 15.2130 | 15.1240 |
| 1024 | 10.7960 | 10.6790 | 15.5600 | 15.3700 |
| 2048 | 10.9050 | 10.7010 | 15.6470 | 15.2410 |

#### p99_ms

| Value | V0 Pages | V0 Records | V1 Pages | V1 Records |
|---|---|---|---|---|
| 128 | 11.7910 | 11.5740 | 16.2000 | 15.9140 |
| 512 | 11.4610 | 11.8280 | 16.1360 | 16.0350 |
| 1024 | 12.1300 | 11.7670 | 16.8320 | 17.3330 |
| 2048 | 11.5590 | 11.8530 | 16.8160 | 16.3940 |

Chunk=128 在此 sweep 表現最佳或接近最佳。V1 Records 相對 1024 QPS +2.07%。Depth=512、rings=1、chunk=128 的組合未共同驗證，不能宣稱是最佳組合。

**Raw data:** `vsearch-wvnv47l5/invocation-nz9ypm3e/collected-6xtdbbzp/`（相對於 `~/vsearch-baseline/experiments/`）

## 9. E07 — Open-loop QPS Sweep

5 offered rates × 5 modes × 5 repetitions = 125 runs；每 run 1,801 measured batches，合計 22,512,500 query executions。正式 override `--qps-min-batches 1800 --qps-seconds 5 --repetitions 5`，非舊 README 的預設 10,801 batches。全部通過，recall .9582/.9583。

#### Achieved QPS

| Offered QPS | VRAM | V0 Pages | V0 Records | V1 Pages | V1 Records |
|---|---|---|---|---|---|
| 4000 | 4001.9 | 4001.2 | 4001.2 | 4001.2 | 4001.2 |
| 9000 | 9003.6 | 8656 | 8766.1 | 8999.9 | 8999.9 |
| 12000 | 12004.2 | 8641.3 | 8768.3 | 11904.2 | 11995 |
| 18000 | 18004.5 | 8638.8 | 8786.6 | 11924.8 | 12034.6 |
| 36000 | 32647.8 | 8662.3 | 8777.7 | 11930.2 | 12062.3 |

#### P50 ms

| Offered QPS | VRAM | V0 Pages | V0 Records | V1 Pages | V1 Records |
|---|---|---|---|---|---|
| 4000 | 3.115 | 11.546 | 11.405 | 11.613 | 11.488 |
| 9000 | 3.111 | 403.903 | 270.015 | 14.128 | 14.12 |
| 12000 | 3.112 | 2872.622 | 2766.646 | 74.945 | 31.274 |
| 18000 | 3.056 | 5427.376 | 5231.389 | 2551.171 | 2499.108 |
| 36000 | 259.449 | 7896.749 | 7755.141 | 5039.939 | 4971.868 |

#### P99 ms

| Offered QPS | VRAM | V0 Pages | V0 Records | V1 Pages | V1 Records |
|---|---|---|---|---|---|
| 4000 | 3.153 | 12.198 | 11.943 | 12.39 | 12.232 |
| 9000 | 3.143 | 798.159 | 538.996 | 14.154 | 14.147 |
| 12000 | 3.143 | 5783.439 | 5483.739 | 128.538 | 37.583 |
| 18000 | 3.087 | 10739.049 | 10393.793 | 5052.127 | 4914.799 |
| 36000 | 511.435 | 15633.294 | 15359.114 | 9999.249 | 9832.098 |

#### P999 ms

| Offered QPS | VRAM | V0 Pages | V0 Records | V1 Pages | V1 Records |
|---|---|---|---|---|---|
| 4000 | 3.19 | 12.878 | 12.375 | 13.238 | 13.227 |
| 9000 | 3.168 | 805.943 | 544.948 | 14.181 | 14.185 |
| 12000 | 3.186 | 5838.472 | 5536.824 | 129.168 | 38.002 |
| 18000 | 3.111 | 10841.96 | 10491.286 | 5100.252 | 4962.413 |
| 36000 | 516.147 | 15782.492 | 15509.501 | 10090.818 | 9925.704 |

V0 飽和約 8.6–8.8K，V1 約 12K。9K offered 時 Records P99 由 539 ms 降至 14.147 ms；12K 時由 5483.739 降至 37.583 ms。4K 下效益不明顯；高負載 delay 累積反映有限長度 arrival trace 的 overload，而不是穩態 queueing distribution。Achieved/Offered 略高於 1 可來自測量邊界，並非成功率。

**Raw data:** `vsearch-qzekw8rx/invocation-kdlqwaep/collected-ltxy6jp_/`（相對於 `~/vsearch-baseline/experiments/`）

## 10. E08 — GPU Memory Footprint

E08–E10 共用五個 sessions，每個 session 5 modes；B=100、warm=5、measured=500、sampling=200 ms。共 25 runs、1.25M measured executions，全部通過。以下為五次 median，非精確 allocation accounting。

| Metric (MiB) | VRAM | V0 Pages | V0 Records | V1 Pages | V1 Records |
|---|---|---|---|---|---|
| Device baseline | 128 | 128 | 128 | 128 | 128 |
| Device peak | 6218 | 2334 | 2314 | 2358 | 2318 |
| Process peak | 6082 | 2198 | 2178 | 2222 | 2182 |

SSD modes 相較 VRAM 降低約 64% process VRAM；V1 Pages 額外 24 MiB，Records 額外 4 MiB。取樣可能漏掉 transient peaks。

## 11. E09 — Host Memory Footprint

| Metric (KiB) | VRAM | V0 Pages | V0 Records | V1 Pages | V1 Records |
|---|---|---|---|---|---|
| Observed RSS peak | 3376172 | 3362828 | 3350844 | 3348888 | 3347532 |
| Observed VmHWM | 3381440 | 3381320 | 3381484 | 3381500 | 3381588 |

VmHWM 差距僅 268 KiB，無法從全程 peak 隔離 pipeline staging 的額外配置；不能宣稱 pipeline 完全沒有 host memory overhead。

## 12. E10 — Launch-to-measurement Time

| Metric | VRAM | V0 Pages | V0 Records | V1 Pages | V1 Records |
|---|---|---|---|---|---|
| Launch-to-window (s) | 3.2258 | 2.4656 | 2.5603 | 2.3919 | 2.5547 |
| Sample SD (s) | 0.1451 | 0.0863 | 0.1585 | 0.1811 | 0.15 |
| Wall time (s) | 5.1657 | 8.3669 | 8.3668 | 6.7664 | 6.9164 |
| QPS | 32633 | 9128.8 | 9305.8 | 12718.2 | 12871.5 |

Launch-to-window 包含初始化與 warm-up，不是 standalone initialization timer。VRAM preload 可能是差異來源之一，但未獨立量測。E08–E10 的 mode order 固定，可能受到系統狀態影響。

**Raw data:** `vsearch-clm9petu/invocation-5h6fkt8e/collected-gix9mc4h/`（相對於 `~/vsearch-baseline/experiments/`）

**Raw data:** `vsearch-sko0w_oj/invocation-7ohr4k88/collected-kfhm4m8p/`（相對於 `~/vsearch-baseline/experiments/`）

**Raw data:** `vsearch-o95zty4p/invocation-6pgvkp04/collected-yhclrnti/`（相對於 `~/vsearch-baseline/experiments/`）

**Raw data:** `vsearch-t9ybja4z/invocation-zwz4cmfp/collected-uxuxgti4/`（相對於 `~/vsearch-baseline/experiments/`）

**Raw data:** `vsearch-wey0rrb9/invocation-v6m59cpe/collected-nnwwopzm/`（相對於 `~/vsearch-baseline/experiments/`）

## 13. E11 — Capacity & OOM

**Related tasks:** P0, P1, G11. E11–E13 使用新建立的六個 nested DEEP prefixes，正式 session 共 182 jobs，178 pass、4 expected OOM；沒有 unexpected failure。E11 共六次 capacity probe。

| Dataset | Packed bytes | Observed VRAM | Available bytes at OOM |
|---|---|---|---|
| 10M | 4096000000 | fit | — |
| 20M | 8192000000 | fit | — |
| 30M | 12288000000 | OOM | 9313648640 |
| 40M | 16384000000 | OOM | 8913092608 |
| 50M | 20480000000 | OOM | 8514633728 |
| 100M | 40960000000 | OOM | 6513950720 |

OOM 由 `vram_reader::all_ full-vector database allocation` 與 CUDA allocation error 共同確認。CUDA reported total=12,533,956,608 bytes；不同於 nvidia-smi physical capacity。20M fit、30M OOM 是觀察界線而非精確容量上限；SSD 成功跑 100M，相較最大已驗證 fitting size 20M 為 5×。

## 14. E12 — Large-scale Correctness

B=100、warm=5、measured=12、sampled verification + exact dumps。26 scored searches、208/208 valid sampled comparisons、20 exact comparisons（每次 17 batches / 1700 query executions，含 warm-up）。零 byte mismatch、failed/short read、invalid；maximum finite distance difference=0。10/20M 用 VRAM reference，30/40/50/100M 用 V0 Pages reference。後者不代表獨立 ground truth proof，需搭配 recall 與 payload verification。

## 15. E13 — Scalability Throughput

26 valid dataset/mode configurations × 5 repetitions = 130 runs、1.3M measured query executions，bad=0。共同設定，explicit verification/dump 關閉；VRAM 只量測 10M/20M。

#### QPS

| Dataset (M) | VRAM | V0 Pages | V0 Records | V1 Pages | V1 Records |
|---|---|---|---|---|---|
| 10 | 32478.2 | 9506.9 | 9597 | 13391.6 | 13554 |
| 20 | 30109.9 | 9277.8 | 9373 | 13357.5 | 13505 |
| 30 | — | 9104.1 | 9207.9 | 13382.1 | 13555.9 |
| 40 | — | 8893 | 8981.7 | 13307.7 | 13484.6 |
| 50 | — | 8745.2 | 8825.2 | 13354.2 | 13522.3 |
| 100 | — | 7999.4 | 8070.3 | 13323.6 | 13477.5 |

#### P50 ms

| Dataset (M) | VRAM | V0 Pages | V0 Records | V1 Pages | V1 Records |
|---|---|---|---|---|---|
| 10 | 3.073 | 10.478 | 10.37 | 14.795 | 14.636 |
| 20 | 3.317 | 10.718 | 10.622 | 14.868 | 14.701 |
| 30 | — | 10.949 | 10.837 | 14.868 | 14.656 |
| 40 | — | 11.209 | 11.099 | 14.94 | 14.742 |
| 50 | — | 11.414 | 11.313 | 14.883 | 14.684 |
| 100 | — | 12.45 | 12.361 | 14.872 | 14.684 |

#### P99/P999 ms

| Dataset (M) | VRAM | V0 Pages | V0 Records | V1 Pages | V1 Records |
|---|---|---|---|---|---|
| 10 | 3.105 | 11.299 | 11.22 | 15.798 | 15.517 |
| 20 | 3.419 | 11.363 | 11.22 | 15.853 | 15.642 |
| 30 | — | 11.58 | 11.364 | 15.48 | 15.315 |
| 40 | — | 11.802 | 11.723 | 15.732 | 15.675 |
| 50 | — | 11.918 | 11.868 | 15.688 | 15.539 |
| 100 | — | 13.064 | 12.933 | 15.561 | 15.412 |

| Dataset (M) | ID recall | Tie recall | V1/V0 Pages | V1/V0 Records |
|---|---|---|---|---|
| 10 | 0.9531 | 0.9536 | 1.4086 | 1.4123 |
| 20 | 0.9613 | 0.9615 | 1.4397 | 1.4408 |
| 30 | 0.9655 | 0.9657 | 1.4699 | 1.4722 |
| 40 | 0.9673 | 0.9674 | 1.4964 | 1.5013 |
| 50 | 0.9689 | 0.9691 | 1.527 | 1.5322 |
| 100 | 0.9725 | 0.9732 | 1.6656 | 1.67 |

10M→100M V0 throughput 約下降 16%，V1 約下降 0.5–0.6%。V0 Records search P50 2.750→4.656 ms，而 read 7.306→7.370 ms，與 pipeline 隱藏部分 compute cost 的解釋一致，但尚未證實硬體 overlap。100M V1 Records 13,477.5 QPS，較 V0 Records +67.0%。不同 prefix 的 ground truth 不同，不能從 recall 上升推論更大資料一定更準確。DEEP100M 未完成額外 batch/I/O/open-loop sweep。

**Raw data:** `vsearch-xqswcvjz/invocation-hkahnczo/collected-oaw_r9f2/ (E11–E13)`（相對於 `~/vsearch-baseline/experiments/`）

## 16. E14–E16 — Team integration (Pending)

| Task | Status | Required evidence |
|---|---|---|
| E14 Stage profiling | Pending team integration | FAISS, planning, SSD, H2D, rerank timings and trace alignment |
| E15 Data movement / overlap | Pending team integration | Hardware counters and actual overlap; profiler overhead |
| E16 xmem comparison | Pending team integration | Matched dataset/index/query/truth, SSD/device, byte range, B/R/nprobe, arrival mode, repetitions and metric definitions |

## 17. E17 — DEEP100M Large-batch Benchmark and Parameter Tuning

### Objective and experimental configuration

E17 檢查 E03–E06 在 DEEP10M 觀察到的有利參數能否沿用至 DEEP100M。E13 保留跨 Dataset Size 同參數的 scalability 比較。下表的 E13 欄僅列 DEEP100M。

| Parameter | E13 | E17-a Control | E17-b Tuned |
|---|---:|---:|---:|
| Dataset | DEEP100M | DEEP100M | DEEP100M |
| Dimension | 96 | 96 | 96 |
| Batch Size | 100 | 512 | 512 |
| Queue Depth | 256 | 256 | 512 |
| Ring Count | 1 | 1 | 1 |
| Chunk Pages | 1024 | 1024 | 128 |
| Candidates R | 60 | 60 | 60 |
| nprobe | 128 | 128 | 128 |
| Fixed Buffer | 0 | 0 | 0 |
| IOPOLL | 0 | 0 | 0 |
| SQPOLL | 0 | 0 | 0 |
| Offered QPS | 0 | 0 | 0 |
| Query Count | 10000 | 9728 | 9728 |
| Warm-up Batches | 5 | 5 | 5 |
| Measured Batches | 100 | 190 | 190 |
| Correctness Measured Batches | 12 | 12 | 12 |
| Repetitions | 5 | 5 | 5 |

E17-a（Control）與 E17-b（Tuned）共用 packed dataset、FAISS index、executable，以及原始 10000 筆 queries 與對應 truth 的前 9728 筆。兩組均設 `OMP_NUM_THREADS=2`、seed=2026。每個 query cycle 有 19 個 batches，每次正式 run 測量 10 cycles，共 97280 次 query executions。兩組設定僅 queue depth 與 chunk pages 不同。

### Validation results

| Job Type | Control | Tuned | Total |
|---|---:|---:|---:|
| Expected VRAM OOM | 1 | 1 | 2 |
| Sampled Correctness | 4 | 4 | 8 |
| Exact Comparison | 3 | 3 | 6 |
| Performance Runs | 20 | 20 | 40 |
| Total Jobs | 28 | 28 | 56 |
| Unexpected Failures | 0 | 0 | 0 |

兩組合計 54 pass、2 次預期的 full-vector allocation OOM。40 次 performance runs 共測量 7600 個 batches、3891200 次 query executions。兩份 `failed_runs.csv` 都只有表頭。

各組均在自己的 session 內以 V0 Pages 為 exact comparison reference，沒有跨組 exact comparison。每次 comparison 含 5 個 warm-up 與 12 個 measured batches。E17-b 每次比對 17 個 batches、8704 個 query instances，三次合計 26112 個，均無 mismatch，最大有限距離誤差為 0。四次 sampled byte verification 各有 8 筆 valid 且完成比對的 records，共 32 筆。Byte mismatches、invalid offsets、failed reference reads 與 short reference reads 均為 0。E17-a 的通過狀態依 suite execution logs，提供的紀錄未附該組詳細 correctness.csv。

### Throughput comparison

SSD 數值為五次正式 performance runs 的 median QPS。Full VRAM 欄記錄 capacity probe 結果。

| Mode | E13 | E17-a | E17-b | E17-a 相對 E13 | E17-b 相對 E17-a |
|---|---:|---:|---:|---:|---:|
| Full VRAM | OOM | OOM | OOM | — | — |
| V0 Pages | 7999.4 | 8721.4 | 8568.7 | +9.03% | −1.75% |
| V0 Records | 8070.3 | 8731.3 | 8604.6 | +8.19% | −1.45% |
| V1 Pages | 13323.6 | 14503.8 | 14609.3 | +8.86% | +0.73% |
| V1 Records | 13477.5 | 14514.7 | 14527.1 | +7.70% | +0.09% |

| Configuration | V1 Pages / V0 Pages | V1 Records / V0 Records |
|---|---:|---:|
| E17-a | 1.6630x | 1.6624x |
| E17-b | 1.7050x | 1.6883x |

E17-b V1 Pages 的 14609.3 QPS 為本次觀察到的最高配置 median，比 E13 最高的 13477.5 QPS 高約 8.40%。其 matched speedup 達 1.7050×，同時反映 V1 Pages 的小幅上升及 V0 Pages 分母下降。

### Throughput stability

| Configuration | Mode | Median | SD | SD/Median (%) | Min | Max |
|---|---|---:|---:|---:|---:|---:|
| Control | V0 Pages | 8721.4 | 11.77 | 0.1350 | 8704.2 | 8733.8 |
| Control | V0 Records | 8731.3 | 5.82 | 0.0666 | 8721.0 | 8736.1 |
| Control | V1 Pages | 14503.8 | 31.53 | 0.2174 | 14482.5 | 14562.4 |
| Control | V1 Records | 14514.7 | 8.12 | 0.0559 | 14503.2 | 14525.8 |
| Tuned | V0 Pages | 8568.7 | 149.56 | 1.7455 | 8415.2 | 8758.0 |
| Tuned | V0 Records | 8604.6 | 122.96 | 1.4290 | 8484.8 | 8763.5 |
| Tuned | V1 Pages | 14609.3 | 168.04 | 1.1502 | 14281.3 | 14688.9 |
| Tuned | V1 Records | 14527.1 | 239.69 | 1.6499 | 14134.2 | 14693.7 |

表中保留提供的相對變異值。用已取位的 SD 與 median 重算，Control V0 Records、Tuned V0 Pages、Tuned V1 Records 分別為 0.0667%、1.7454%、1.6500%，與表中末位相差 0.0001 個百分點。

各列含五次 runs，relative variability 定義為 SD/Median。Tuned 各 mode 的相對變異約為 Control 的 5.3–29.5 倍。V1 Records 的 median 僅提高 0.09%，相對變異由 0.0559% 增為 1.6499%。各 mode 的兩組 min–max 範圍均重疊，現有彙總值不足以判定差異具統計顯著性。

### Latency analysis

下表單位為 ms，先計算每次 run 的 batch completion latency percentiles，再跨 runs 取 median。這些數值描述整批完成時間，不能解讀為單筆 query service time。

| Mode | E13 P50 | Control P50 | Tuned P50 | Control P99 | Tuned P99 | Control P999 | Tuned P999 |
|---|---:|---:|---:|---:|---:|---:|---:|
| V0 Pages | 12.450 | 58.656 | 59.000 | 59.648 | 73.861 | 59.747 | 79.994 |
| V0 Records | 12.361 | 58.591 | 58.950 | 59.499 | 63.038 | 59.566 | 67.822 |
| V1 Pages | 14.872 | 70.313 | 69.490 | 71.418 | 71.926 | 71.538 | 72.181 |
| V1 Records | 14.684 | 70.213 | 69.589 | 71.448 | 81.360 | 71.459 | 81.679 |

| Mode | P50 Change | P99 Change | P999 Change |
|---|---:|---:|---:|
| V0 Pages | +0.59% | +23.83% | +33.89% |
| V0 Records | +0.61% | +5.95% | +13.86% |
| V1 Pages | -1.17% | +0.71% | +0.90% |
| V1 Records | -0.89% | +13.87% | +14.30% |

相較 E13，large-batch workload 提高吞吐，也拉長 batch completion latency。Tuned V1 Records 的 P99 增加 13.87%，兩種 V0 的 median throughput 下降且 tail latency 增加。每次 run 僅有 190 個 measured batches，P999 接近樣本極值，無法可靠估計母體第 99.9 百分位。

### Stage timing analysis

| Mode | Configuration | Search | Page Planning | Read & Staging | Rerank |
|---|---|---:|---:|---:|---:|
| V0 Pages | Control | 22.261 | 1.300 | 34.935 | 0.181 |
| V0 Pages | Tuned | 22.340 | 1.313 | 35.147 | 0.182 |
| V0 Records | Control | 22.259 | 1.274 | 34.907 | 0.148 |
| V0 Records | Tuned | 22.353 | 1.289 | 35.101 | 0.150 |
| V1 Pages | Control | 22.409 | 1.253 | 35.108 | 0.169 |
| V1 Pages | Tuned | 22.496 | 1.257 | 34.711 | 0.169 |
| V1 Records | Control | 22.266 | 1.222 | 35.093 | 0.136 |
| V1 Records | Tuned | 22.349 | 1.226 | 34.803 | 0.136 |

單位為 ms，各欄為 per-run stage P50 的 median。Read & Staging 是耗時最長的 stage，涵蓋讀取與 staging，不能單獨解讀為 SSD device service time。Tuned 的 read P50 在 V1 Pages / Records 分別減少 1.13% / 0.83%，在 V0 Pages / Records 分別增加 0.61% / 0.56%。Search 與 Page Planning 耗時接近。Queue depth 與 chunk size 可能影響排程或 completion timing，E17 未執行 hardware profiling，stage durations 無法重建實際 timeline 或證明 physical overlap。

### Data movement and recall

| Metric | Pages | Records |
|---|---:|---:|
| Drive Bytes per Query | 245344 | 245344 |
| Host Bytes per Query | 490687 | 314441 |
| ID Recall | 0.9725 | 0.9725 |
| Tie-aware Recall | 0.9732 | 0.9732 |

兩組結果相同，Control 平均為 30667.9 pages/batch。Records 比 Pages 少約 35.92% logical host bytes/query。Drive 與 host counters 均為應用程式的 logical accounting，無法據此推算實際 DRAM、PCIe 或 SSD physical traffic。

### Configuration selection

後續 throughput-oriented large-batch 比較建議採 E17-a（B=512、depth=256、rings=1、chunk=1024、R=60、nprobe=128、fixed=0）。V1 Records 為 14514.7 QPS、P99 71.448 ms、relative variability 0.0559%、matched speedup 1.6624×、ID Recall 97.25%。其 median 距最高觀察值僅約 0.65%，四種 SSD modes 的 Control 皆有較低的相對變異及 P99。Tuned 僅略增 V1 median，且降低 V0 median。

### Limitations

E13 與 E17 的 batch size、query prefix、measured query count 及測量時間均不同，無法單獨估計 batch size 效果。E17 兩組同時改動 depth 與 chunk，無法區分個別效果。配置分別在先後兩個 sessions 執行，repetitions 未交錯。每組每 mode 僅五次 repetitions，未提供逐次數值供統計檢定，小幅 V1 改善仍無顯著性證據。本次僅比較兩種配置，未建立全域最佳參數。

### Raw data location

2026-12-15 遠端 suite checkout 為 `~/vsearch-baseline/datasets/deep-prep-tools`（`a0a3871`），baseline checkout 為 `~/vsearch-baseline/final`（`5bf5eea`）。執行檔 `~/vsearch-baseline/final/build/apps/vsearch/vsearch` 的紀錄 SHA-256 為 `80d3ac2846c53d0f585e2e409af804dd79ca358687770252510d0f5866ca563d`。Dataset root 為 `~/vsearch-baseline/datasets/deep-scalability-v1`。E17-b 前檢查的 tracked 與 staged diffs 皆為空，仍有 untracked `apps/vsearch/experiments/__pycache__/` 與 `deep_exact`，commit 無法完整描述當時的 working tree。

以下路徑相對於 `~/vsearch-baseline/experiments/`。各 collected 路徑的第一層為 session 目錄。

| 用途 | 路徑 | 內容 |
|---|---|---|
| Preparation | `e17-jXUvCw8z/` | `deep100m-e17.json`、`prefix.fbin`、`prefix.truth`、`control-plan.log`、`tuned-plan.log`、`control-run.log`、`tuned-run.log` |
| E17-a collected | `vsearch-znleggal/invocation-ug4hw6up/collected-eqludwjc/` | runs、batch_metrics、summary、correctness、speedup、failed_runs 六份 CSV |
| E17-b collected | `vsearch-dp74l6cy/invocation-xj0i94wx/collected-7qd6a1bv/` | 同上 |

E17-a / E17-b 是文件層級的 Task IDs，以 session 與 runtime configuration 區分。既有 scalability group 的內部 case 沿用 `E11-capacity`、`E12-sampled-exact`、`E12-vs-v0-pages` 與 `E13-throughput`。上述遠端結果依提供的實驗紀錄整理，本次未重跑或獨立驗證原始 CSV。

### Conclusion

DEEP10M sweep 的有利 I/O 參數無法直接推廣至 DEEP100M。E13 繼續作為同參數 scalability 基準，E17-a 作為已測 large-batch workload 的共同配置，E17-b 保留作 tuning 分析。後續 xmem 比較應分別報告共同配置結果與各自調參後的最高觀察吞吐。

## 18. Result provenance and limitations

各 session 的 `runs.csv`, `batch_metrics.csv`, `summary.csv`, `correctness.csv`, `speedup.csv`, `failed_runs.csv` 與 `runs/` raw logs 為正式紀錄。E11 capacity 由 runs.csv 的 classification 與 allocation fields 取得；沒有獨立 capacity.json 或 scalability.csv。重跑與收集指令見 [USAGE.md](USAGE.md)。本文件保留主要 median matrices，而非複製全部 per-run samples。E07 與部分 E01/E13 數值來自先前正式結果整理；未在本次重新取得遠端 CSV，不能視為獨立重算或逐欄 audit。E14–E16 尚未完成整合，且沒有將 DEEP100M 延伸 sweeps 當作已完成 E03–E07。
