# Experiment suite

Runs the vector-search program over planned workloads, one group at a time, and collects the results. Each run gets its
own directory under `$VSEARCH_ROOT/experiments` with its command, environment, output and memory samples; a stopped
session continues with `--resume SESSION`. A run holds the machine's experiment lock, `VSEARCH_LOCK`, throughout.

| Variable | Meaning |
|---|---|
| `VSEARCH_LOCK` | Lock directory that every experiment job on the machine takes (required for a run). |
| `VSEARCH_ROOT` | Where datasets and experiment runs are kept (`~/vsearch-baseline`). |

```sh
python3 -B suite.py GROUP [--profile quick|full] [--dataset DATASET.json] [--dry-run]
python3 -B suite.py all GROUP... | --all
```

GROUP is `correctness`, `benchmark`, `batch-sweep`, `io-sweep`, `qps-sweep`, `memory` or `scalability` (several
datasets: `--scale-datasets`, format in `deep_scalability.example.json`); `python3 suite.py -h` lists every option.

| File | What it is |
|---|---|
| `suite.py` | Plans, runs, resumes and collects the groups. |
| `workloads.py` | The groups, their modes and numeric settings, and dataset loading. |
| `supervise.py` | Run supervision: the machine lock, deadlines, process groups, the children's environment. |
| `records.py` | Where runs are kept, run identities and JSON records, checked input files and numbers. |
| `collect_results.py`, `compare_results.py` | Checks and collects the program's result files; compares two runs' results. |
| `prepare_queries.py`, `sample_memory.py` | Query prefixes for the batch sweep; GPU and host memory sampling during a run. |
