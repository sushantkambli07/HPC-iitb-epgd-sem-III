# HPC target architecture

![HPC target architecture](diagrams/hpc_target_architecture.png)

Source: [`diagrams/hpc_target_architecture.svg`](diagrams/hpc_target_architecture.svg).
Colour = HPC technique; **dashed border = to implement / tune**; grey = unchanged baseline component;
badges = experiment IDs in [`tools/benchmarking/experiments.yaml`](../../tools/benchmarking/experiments.yaml).
Rationale and sketches for each change: [HPC_IMPROVEMENTS.md](HPC_IMPROVEMENTS.md).

## 1. Design principles

1. **The kernel stays the same.** `extract_image_features(path) → (64, 3290)` is a pure function. Every backend
   (serial, process pool, MPI) calls the *same* kernel, so correctness comes down to "same inputs, same order".
2. **Backends are configuration, not forks.** One code path selected by `execution.backend` / `execution.workers`
   (to add to `config.py`), so every variant can be benchmarked with `-o` overrides and `run_benchmark.py` sweeps.
3. **Remove serial waste before adding cores.** Data layout and I/O (E1) come first because they set the Amdahl ceiling.
4. **One thread budget.** Processes × threads ≤ logical cores, enforced by a thread governor
   (`OMP_NUM_THREADS=1`, `threadpoolctl`, `cv2.setNumThreads(1)` in workers).
5. **Measure everything the same way.** All variants write the same `run.json`, so the measurement plane (tools/) needs no changes.

## 2. Component changes

| Layer | Component | Baseline (today) | Target | Experiment | Files |
|---|---|---|---|---|---|
| Control | Backend switch | serial only | `execution.backend = serial \| process \| mpi`, `execution.workers`, `execution.schedule`, `execution.chunksize` | E2, E6a | `config.py`, `pipeline.py` |
| Control | Thread governor | library defaults (OpenBLAS 12 threads) | 1 native thread per worker / rank | E2, E4, E6 | `features/parallel.py`, `features/mpi_backend.py` |
| Control | Correctness gate | manual | automated tests: parallel == serial | all | `tests/test_parallel.py` |
| Extraction | Scheduler | – | static block / static cyclic / dynamic chunks | E2 | `features/parallel.py` |
| Extraction | Process pool | – | `multiprocessing` spawn pool or joblib/loky | E2 | `features/parallel.py` |
| Extraction | MPI ranks | – | bcast → cyclic slice → gather, `reduce(MAX/MIN)` | E6a | `features/mpi_backend.py` |
| Extraction | Descriptors | Gabor kernels rebuilt per tile; uint8 recomputed ×4 | hoisted / computed once (bit-identical) | E1c | `features/descriptors.py` |
| Extraction | Assembly | list of float64 blocks → DataFrame | preallocated contiguous float32 buffer, index-tagged results | E1a | `features/extractor.py` |
| Storage | Feature files | CSV text float64, written / parsed 5× | `.npy` float32 (+ small metadata table), memory-mapped | E1b | `data/io.py`, `data/labeling.py`, `pipeline.py` |
| Training | RFE forest | `n_jobs=None` (1 core) | `rfe_n_jobs` = best measured | E3a | config only |
| Training | SVC | cache 200 MB, `probability=True` in every CV fit | cache tuned; probability only on final refit | E3b, E3c | config / `modeling/trainer.py` |
| Training | CV / HP search | 5 fold-tasks, nested with RF threads | flattened (params × folds) task list on joblib or MPI; nesting guard | E4, E6b | `modeling/trainer.py`, `modeling/hpsearch_mpi.py` |
| Training | BLAS threads | 12 (OpenBLAS default) | per-stage `threadpool_limits` | E3d | `modeling/trainer.py` |
| Inference | Test extraction + predict | serial, single batch | reuse E2/E6a backends; latency p50/p99 | E8 | `pipeline.py` |
| Measure | Profilers, monitor, benchmark, analysis | **exists** (`tools/`) | unchanged | – | `tools/` |

## 3. Execution views

### 3.1 Shared memory (E2): one process per worker on one node

```mermaid
sequenceDiagram
    participant CLI as cricket-detector extract<br/>(parent process)
    participant Pool as Pool(P, spawn)
    participant W as worker k (1 thread)
    CLI->>CLI: set OMP_NUM_THREADS=1, build work list (index, path)
    CLI->>Pool: imap_unordered(tasks, chunksize)
    loop until the queue is empty
        Pool->>W: next chunk of (index, path)
        W->>W: extract_image_features(path)
        W-->>CLI: (index, 64x3290 array)
        CLI->>CLI: X[index*64:(index+1)*64] = array
    end
    CLI->>CLI: write features (.npy), run.json (wall, imbalance)
```

### 3.2 Distributed memory (E6a): P MPI ranks, one or more nodes

```mermaid
sequenceDiagram
    participant R0 as rank 0
    participant Rk as rank k (k = 1..P-1)
    R0->>R0: list images
    R0->>Rk: bcast(paths)
    par every rank
        R0->>R0: extract paths[0::P]
        Rk->>Rk: extract paths[k::P]
    end
    Rk-->>R0: gather((indices, block))
    Rk-->>R0: reduce(elapsed, MAX) and reduce(elapsed, MIN)
    R0->>R0: assemble X in order, write files + run.json
```

### 3.3 Thread budget (laptop: 12 logical CPUs)

| Configuration | Processes | Threads each | Total | OK? |
|---|---:|---:|---:|---|
| Baseline extraction | 1 | ~1.2 (native) | ~1 | under-used |
| E2, 12 workers, governor on | 12 | 1 | 12 | ✔ |
| E2, 12 workers, governor off | 12 | up to 12 (OpenBLAS / OpenCV) | up to 144 | ✘ oversubscribed |
| Baseline CV (5) × RF `n_jobs=-1` | 5 | 12 | up to 60 | measure (E4) |
| MPI 4 ranks × `OMP_NUM_THREADS=3` | 4 | 3 | 12 | ✔ hybrid |

## 4. Interfaces to add (proposed)

```yaml
# configs/default.yaml (new section; defaults reproduce the baseline)
execution:
  backend: serial        # serial | process | mpi
  workers: null          # null = os.cpu_count() for "process"; ignored for "mpi" (use mpiexec -n)
  schedule: dynamic      # static | dynamic   (process backend)
  chunksize: 1
storage:
  format: csv            # csv | npy
  dtype: float64         # float64 | float32
```

Every new key must default to today's behaviour, so `configs/default.yaml` keeps reproducing the baseline, and
`run.json` must record the backend, workers, schedule, imbalance (`t_max / t_min`) and storage format.

## 5. Implementation roadmap

| Order | Item | Depends on | Done when |
|---|---|---|---|
| 1 | E0 controlled baseline | – | 3 repeats in `benchmarks.csv` |
| 2 | E3a, E3b, E3d, E4 sweeps | E0 | plots in `results/analysis/` (no code needed) |
| 3 | E1c, E1a | – | bit-identical / gate passed; new best-serial time |
| 4 | E1b storage | E1a | I/O stages in seconds; gate passed |
| 5 | E2 process pool + scheduling | E1c | parallel == serial test; speedup curve |
| 6 | E7 scaling study | E2 | strong + weak + Karp–Flatt |
| 7 | E3c | – | CV time drop, identical CV scores |
| 8 | E6a, E6b MPI | MS-MPI installed | equal outputs; comparison with E2 |
| 9 | E8 inference | E2 | p50/p99, images/min |

Diagram source and colour palette: [docs/architecture/ARCHITECTURE.md § Diagram maintenance](../architecture/ARCHITECTURE.md#diagram-maintenance).
