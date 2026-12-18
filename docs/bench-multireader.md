# bench_multireader

The multi-reader read benchmark of the arbiter (`arbiter/zerosm/bench_multireader.cu`): several readers, one method and
one issuer per run, JSON on stdout or `--out`.

## Flags

Defaults in brackets:

```
--mode readers|mps_gemm [readers]      --method zerosm|stream_submit|cpu_sync|persistent_2sm|copilot_split|linux_cpu_io [zerosm]
--issuer emu|nvme [emu]                --parts P1,P2,...  (else ARB_PART)
--workload scale|qos [scale]           --pattern seq|rand [seq]
--consumer none|kernel [none]
--readers 1..16 [4]  --batch 1..128 [4]  --depth 1..16 [4]  --req_bytes 4096..131072 [4096]
--delay_us 0..10000 [0]  --dur_ms 50..60000 [2500]  --warm_ms 0..10000 [300]
--dma_payload 0|1 [0]  --seed_ssd 0|1 [0]  --check 0|1 [0]  --check_nonzero_pct 0..100 [100]  --check_ambiguous_pct 0..100 [0]  --co_gemm 0|1 [0]  --n 128..16384 [4096]  --out FILE [stdout]
```

## Content check

`--check 1` (`--issuer nvme --method zerosm --consumer none --workload scale`): the slots are filled with 0xa5 before
the run; after it, every slot is copied back and compared with an `O_DIRECT` read of its block, and each matched page
with the same offset on the other drives. `content_result` in the JSON: FAIL on a bad or unreadable page or a page
count other than readers x depth x batch x bytes / 4 KiB; INCONCLUSIVE below `--check_nonzero_pct` pages on non-zero
blocks or above `--check_ambiguous_pct` pages another drive also holds; else PASS; exit 2 unless PASS. At most 64
`content,...` lines on stderr, then their count. The zero-SM window sits between `cudaProfilerStart` and
`cudaProfilerStop` (`nsys profile --capture-range=cudaProfilerApi` traces only it; stopped on a throw too).

## Variables

| Variable | Meaning (default) |
|---|---|
| `ARB_PART` | Partitions or namespaces of the drives, not mounted, comma-separated (or `--parts`). |
| `ARB_QUEUES` | Reserved queues per arbiter thread on each drive (6), from the first id clear of Linux's doorbells (`xmem/nvme/doorbell.h`); thread w on ids `w x ARB_QUEUES` further. |
| `ARB_QDEPTH` | Queue depth (63, at most `IDS`). |
| `ARB_CORES` | Comma-separated CPUs for the arbiter threads, then the readers (default: the last CPUs the process may use). |
| `ARB_WORKERS` | Arbiter threads, each with its own fair queue and queues on every drive, serving readers w, w + W, ... (default: one per drive, at most one per reader; 1 with `--issuer emu`). |
| `ARB_READER_DRIVE` | `--method zerosm --consumer none`: 1 binds reader r to drive r mod N (its blocks moved into that drive's stripes of its span), as one tenant per drive (0). |
| `EMU_DRIVES` | `--issuer emu`: drives the emulated issuer stripes over as the real one, 32 channels each; with `--delay_us` a thread keeps at most 32 in flight per drive (1). |
| `EMU_SLOW` | `--issuer emu`: service-time factor of the last emulated drive (1). |
| `ARB_FLUSH` | 0 returns completions without the GPU write flush, for timing the flush by its absence only: data may not have landed when a reader sees its completion (1). Calls and total time of the flush are printed either way. |
| `ARB_RATE_GBPS` | `--method zerosm`: the total over its readers, split evenly; reader r's wave k not enqueued before start + k x K x batch x bytes / rate, one comparison and one count per wave inside the timed loop. Paced or not is chosen once per run between two instantiations of the loop (a generic lambda); the unpaced one holds no pacing code (unset or 0). Requests arrive in bursts of one wave (batch requests). A wave's latency (`light_p50_us`, `light_p99_us`) ends when the loop first sees it complete, not when its slot is reused. GB/s here is 1e9 B/s: at 4096 B, IOPS = rate x 1e9 / 4096 (4 M IOPS = 16.384, 6 M = 24.576). |
| `ARB_IDLE_US`, `ARB_IDLE_SPIN_US` | After `ARB_IDLE_SPIN_US` (default `ARB_IDLE_US`) microseconds of polls without work, each arbiter thread and the wave-issuing thread sleep at most `ARB_IDLE_US` per poll, the wave thread never past its next paced wave; any work restarts the spin. A request or completion can wait up to one sleep plus the wake-up. The JSON adds each thread's CPU seconds in the window (`arb_cpu_s` per arbiter thread, `wave_cpu_s`) (0: never sleeps). |
