# Plan: distributed memory with MPI (Phase D, from 1 Dec 2026)

**Status (1 Dec 2026): plan only, nothing implemented.** `mpi4py` 4.1.2 is in the venv. Its wheel has both the MS-MPI
and the Intel MPI variants (`MPI.msmpi*.pyd`, `MPI.impi*.pyd`). **No MPI runtime is installed:** there is no `mpiexec`,
no `C:\Program Files\Microsoft MPI`, no Intel MPI in oneAPI (only VTune), and no WSL distribution. `tools/mpi/mpi_hello.py`
and the MPI check in `tools/system/check_environment.py` exist, but no pipeline code uses MPI yet.

This plan replaces Phase 3 of [HPC_TECHNIQUES_PLAN.md](HPC_TECHNIQUES_PLAN.md#phase-3-distributed-memory-with-mpi-weeks-911-week-10-codes)
(E6a, E6b, E6c, S2, S3) and C3 of [OPTIMISATION_PLAN_AUGMENTED.md](OPTIMISATION_PLAN_AUGMENTED.md#5-phase-c-stretch-and-what-the-report-needs).
Those were written before the C++/OpenMP backend and Phases A and B changed where the time goes.
The IDs here are **D0–D10** (D = distributed). The old IDs are given next to each item. Team roles M1–M4 are in
[docs/hpc/PROJECT_PLAN.md](../docs/hpc/PROJECT_PLAN.md#team-roles). **Every time below is an estimate to be tested,
unless it is quoted from a measured run.**

---

## 1. Starting point: what MPI can and cannot change

Phase B run `20261130-165147-run-all-497ea9` (all augmented images, 2,282 + 576; under VTune): **1,706 s**. The median of
4 runs is 1,745 s.

| Part | Wall (s) | Share | How it runs today | What limits it | Can MPI help on **this laptop**? |
|---|---:|---:|---|---|---|
| Model CV + fits | 890.8 | 52.2 % | 12 tasks (2 × (5 folds + 1 final fit)) on a 12-process joblib pool (A2) | the slowest SVC fold (851.8 s) is **one serial libsvm fit**. Under 12-way contention it runs about 2× slower than it would alone | **little**: a task farm gives the same critical path. **On 2+ nodes, yes:** less contention per node shortens that fold |
| Feature extraction | 443.1 | 26.0 % | 1 process: 10 OpenMP threads over the 64 tiles + 2 prefetch loaders | a **serial per-image Python step** (edge + shape, ≈ 0.12 s per image) on the main thread. The OpenMP workers spin **59 %** of their time waiting for it (VTune) | **yes**: hybrid MPI × OpenMP runs that step in every rank at once |
| Predict, evaluate, mark | 167.5 | 9.8 % | chunked joblib pool (A3, A4) | row-independent; already parallel | about the same; the gain is a distributed-memory version |
| Feature selection (RFE) | 158.9 | 9.3 % | 13 sequential rounds, 50 trees each on 12 threads | loop-carried dependency between rounds | only inside a round (Allreduce of importances, D9); no gain on one node |
| File write / read | 19.4 | 1.1 % | `.npz` float32 | – | MPI-IO is about **memory**, not time: no rank holds the full 1.9 GB matrix |
| Other | 25.7 | 1.5 % | | | – |

What this means for MPI:

* **On one laptop, MPI ranks share the same 2 P-cores + 8 E-cores, L3, 42.7 GB/s and 15 W as a process pool**
  ([final/HARDWARE.md 3.6](../final/HARDWARE.md#36-memory-bandwidth-is-shared-too)). MPI cannot beat a well-tuned process
  pool by adding hardware. It wins only where a **single process has a serial section** that several processes can run at
  the same time. Extraction has exactly that.
* **The real lever for training is more nodes.** A second machine brings its own power budget and memory bandwidth, so each
  SVC fold sees less contention. That is the honest MPI story for 52 % of the run (D10).
* **Every MPI path in this plan computes the same numbers as today.** Each image goes through the same kernel. The training
  tasks have the same seeds and folds. Inference is row-independent. So the gate is **bit-identical outputs**, not ±0.01 F1.
  D8 and D9 are the only exceptions.

## 2. Design: how MPI fits the pipeline

### 2.1 SPMD over the whole command

The whole CLI runs under the launcher. Every rank parses the same arguments and config:

```powershell
mpiexec -n 4 .\.venv\Scripts\python.exe -m cricket_detector run-all -c configs/experiments/augmented_mpi.yaml --augmented --img 500
```

* **Rank 0 owns every side effect:** files, `run.json`, `summary.md`, `final/RESULTS.md`, `run_history.jsonl`, plots.
  Other ranks write only `runs/<id>/rank<k>.log`.
* **Stages are distributed or root-only.**
  * Distributed: extract, train.models, predict.infer, and optionally mark.
  * Root-only: label, train.prepare to train.split, train.evaluate and train.save, the grid, and evaluation.
  * During a root-only stage the other ranks are **parked** (2.3).
* **Stage boundaries are explicit:** `ctx.sync("train.models")`. Rank 0 broadcasts the name of the next stage, and every rank
  asserts that it matches. A rank that has drifted then fails at once instead of deadlocking later.
* `mpi4py` is imported **lazily**, only when `execution.backend: mpi`. Runs without MPI never load `msmpi.dll`.
* mpi4py's `MPIPoolExecutor` would hide all of this, but the course assesses the explicit calls. Optionally, compare it once
  in D7.

```mermaid
sequenceDiagram
    participant R0 as rank 0 (root)
    participant Rk as ranks 1..P-1
    Note over R0,Rk: extract (distributed)
    R0->>Rk: bcast(image list, run_id, config hash)
    par every rank, T OpenMP threads each
        R0->>R0: extract my images
        Rk->>Rk: extract my images
    end
    Rk-->>R0: Gatherv float32 blocks (or MPI-IO Write_all into one .npy)
    Rk-->>R0: reduce(t, MAX/MIN/SUM), reduce(cpu, SUM), reduce(peak RSS, MAX)
    Note over R0,Rk: label, RFE, SMOTE, scaling, PCA (root only)
    R0->>R0: work on 12 threads
    Rk->>Rk: parked: Ibarrier + Test + sleep (no CPU)
    Note over R0,Rk: train.models (task farm)
    R0->>Rk: Bcast X_train (50,870 x 118, under 50 MB) and y
    loop until the task list is empty
        Rk->>R0: send(result, tag=RESULT)
        R0->>Rk: send(next task, tag=TASK)
    end
    Note over R0,Rk: predict (distributed): each rank reads and predicts its rows, then Gatherv
    R0->>R0: margin rule, grid, evaluation, run.json
```

### 2.2 New configuration (the defaults keep today's behaviour)

```yaml
execution:
  backend: local           # local (today) | mpi (run under mpiexec -n P)
  threads_per_rank: null   # OpenMP + BLAS threads per rank; null = logical CPUs on the node // ranks on the node
  wait: park               # park: idle ranks sleep-poll a non-blocking barrier | block: plain Barrier (busy-polls)
  extract:
    schedule: cyclic       # block | cyclic | dynamic (master-worker, D3)
    collect: gather        # gather: Gatherv to rank 0 | stream: Isend per batch | mpiio: collective write (D4, needs storage.format=npy)
    batch_images: 32       # images per message (stream) or per task (dynamic)
    prefetch_per_rank: 1   # loader threads per rank (replaces features.prefetch under MPI)
  train: farm              # farm: MPI master-worker over the A2 task list (D5) | local: joblib on rank 0
  predict: mpi             # mpi: each rank predicts a row range (D6) | local
```

* `configs/experiments/augmented_mpi.yaml` and `smoke_mpi.yaml` extend the Phase B presets. They set `execution.backend: mpi`
  and switch the feature tables to `storage.format: npy` (`features.storage: csv`). A `.npy` file can be memory-mapped and
  sliced by rows, and MPI-IO can write into it. A `.npz` is a zip, so every rank would have to load all 1.9 GB.
* `config.validate()` rejects `collect: mpiio` without `npy`, and `backend: mpi` with `size == 1` gets a warning (it is allowed:
  it is the P = 1 point of the scaling curves).

### 2.3 Rules every MPI stage follows (D1)

| Rule | Why | How |
|---|---|---|
| **Park idle ranks** | Blocking MPI calls usually busy-poll. During RFE (12 threads on rank 0) eleven polling ranks would steal the cores and distort the timing. Check with `tools/monitoring/resource_monitor.py`: a parked rank should show about 0 % CPU | `req = comm.Ibarrier()`, then `while not req.Test(): time.sleep(d)` with backoff from 5 to 200 ms. If MS-MPI lacks `Ibarrier`, rank 0 sends a 1-byte release message to an `Irecv`. Measure `wait: block` against `park` once: that is a finding for the report |
| **One thread budget** | ranks × (OpenMP + loader + BLAS threads) must stay ≤ 12, or the CPU is oversubscribed ([HPC_ARCHITECTURE 3.3](../docs/hpc/HPC_ARCHITECTURE.md#33-thread-budget-laptop-12-logical-cpus)) | per rank: `features.n_threads = threads_per_rank`, `threadpool_limits(threads_per_rank)`, `cv2.setNumThreads(0)`, and **joblib `n_jobs = 1` inside every MPI stage** (no process pools inside ranks). Find the ranks on each node with `comm.Split_type(MPI.COMM_TYPE_SHARED)` (the `mpi_comm_split.c` idea), so the budget is right on 2 nodes as well |
| **No hangs** | an exception in one rank leaves the others waiting in a collective for ever | `sys.excepthook` and the CLI's error path call `MPI.COMM_WORLD.Abort(1)` when `size > 1`. Tests always run with a subprocess timeout |
| **Honest timing** | parallel time = slowest rank | `MPI.Wtime()` per rank. `reduce(MAX)` = the stage time; `MIN` and `SUM / P` give the imbalance `t_max / t_mean`. `reduce(SUM)` of `process_time` gives the CPU of all ranks, so CPU/wall still means "CPUs busy". `reduce(MAX)` of peak RSS. `comm_s` = time spent in MPI calls |
| **Same run everywhere** | ranks must agree on the run id and the config | rank 0 creates `run_id` and broadcasts it with a SHA-256 of `config.to_dict()`; every rank compares the hash |
| **Logs** | 4 ranks × INFO = unreadable | rank 0 logs as today. Other ranks log WARNING to the console and INFO to `rank<k>.log`, with a `[r3]` prefix |

## 3. Work items

| ID | Item | Old ID | Course | Result vs today | Effort | Tier |
|---|---|---|---|---|---|---|
| **D0** | MS-MPI runtime, `hello_world`, `mpi_hello`, latency / bandwidth (α–β) | – | W9 cost of communication, W1 latency vs bandwidth | – | 1 h | **1** |
| **D1** | MPI runtime layer: `execution` config, contexts, park, budget, abort, timing reductions | – | W9 SPMD, rank / size, `MPI_Wtime` | – | ½ day | **1** |
| **D2** | **Hybrid MPI × OpenMP extraction**, block / cyclic, Gatherv | E6a | W9–10 bcast, Gatherv, reduce; hybrid MPI + threads | bit-identical | ½–1 day | **1** |
| **D3** | Dynamic master–worker extraction | S2 | W10 Send / Recv, tags, `ANY_SOURCE`, deadlock | bit-identical | ½ day | 2 |
| **D4** | MPI-IO: every rank writes its rows into one `.npy` | E6c | W10 `mpi_io_write.c`, `mpi_file_set_view.c` | bit-identical | ½ day | 2 |
| **D5** | **Training task farm** (Bcast + master–worker) | C3 / E6b | W9–10 Bcast, p2p, task farming | bit-identical | ½–1 day | **1** (if D2 is green) |
| **D6** | Distributed inference (parallel read + Gatherv) | E8 variant | W9 Scatterv / Gatherv, data decomposition | bit-identical | ½ day | 2 |
| **D7** | **Scaling study**: strong, weak, hybrid grid, Karp–Flatt, comm fraction | E7 | W12 strong / weak scaling, Karp–Flatt, stragglers | – | ½ day + runs | **1** |
| D8 | Distributed hyper-parameter search | E6b | W9 task farming | new best parameters possible: gated, not adopted | 1 day | 3 |
| D9 | RFE with `Allreduce` of feature importances | new | W9 Allreduce (the data-parallel sync pattern) | identical selected features expected; verify | 1–1.5 days | 3 |
| D10 | Two nodes (two laptops on a LAN) | S3 | distributed memory at scale | bit-identical | ½–1 day + setup | 3 |

### D0: install and measure the communication cost

1. Install **Microsoft MPI v10.1.x**, runtime only (`msmpisetup.exe`). The SDK is needed only for C code (optional C driver,
   section 4). Open a **new** terminal so `mpiexec` is on `PATH`. Allow the firewall prompt.
2. Check:
   ```powershell
   $PY = "$PWD\.venv\Scripts\python.exe"        # call the venv's python directly (Git Bash activation breaks PATH)
   mpiexec -n 4 $PY tools/mpi/hello_world.py   # first: every rank says hello; one bcast + one gather
   mpiexec -n 4 $PY tools/mpi/mpi_hello.py     # ranks, collectives, ping-pong
   & $PY tools/system/check_environment.py      # "mpiexec -n 2 smoke test: ok"
   ```
3. Keep the ping-pong table in `results/system/mpi_pingpong.txt`. Fit **T(n) = α + n / β**. On one machine, α is the latency
   of the shared-memory transport and β its bandwidth. This model predicts every communication cost in D2–D6, for example
   the 1.92 GB gather of the training features. The report then compares the prediction with the measured `comm_s`.
4. Extend `mpi_hello.py` with a **collective cost** table: `Bcast` and `Gatherv` of 1 KB … 256 MB at P = 2, 4, 8, 12, so
   `log P` and bandwidth terms are visible.
5. **Fallbacks if MS-MPI fails:** `pip install impi-rt` (the Intel MPI runtime, which mpi4py 4.1 supports through its `impi`
   variant), or WSL2 + OpenMPI (this needs a distribution, a Linux build of the C++ library and a second venv: too much
   before the freeze). Docker Desktop packages that Linux route as one image, with containers as nodes:
   [09_mpi_docker_desktop.md](09_mpi_docker_desktop.md).

### D1: the MPI runtime layer

New package `src/cricket_detector/parallel/`:

* `mpi.py`:
  * `get_context(config) -> MpiContext | None`, which imports mpi4py lazily and holds `comm`, `rank`, `size`, `node_comm` and `host`.
  * `ctx.sync(stage)`, `ctx.park()`, and `ctx.root_only()` (a context manager: non-root ranks skip the body and park).
  * `ctx.reduce_timing(wall, cpu, peak_rss) -> dict`.
  * `install_abort_hook()`, `apply_thread_budget(ctx, config)`.
* `decompose.py` holds **pure functions** that can be tested without MPI:
  * `block_ranges(n, p)`, `cyclic_indices(n, p, r)`, `counts_displs(sizes)`;
  * `lpt_order(tasks, cost)`, which sorts by longest processing time first.
* Changes elsewhere:
  * `config.py`: the `ExecutionConfig` section and its validation.
  * `cli.py`: create the context first; only rank 0 finalises the recorder and the reports; abort on error.
  * `observability.py`: an `mpi` block in `environment_snapshot` (library version, size, threads per rank, hosts); per-rank logs.
  * `pipeline.py`: each stage dispatches on `execution.backend`.
* **Done when:** under `mpiexec -n 4`, the run is identical to the local run, because every stage still runs root-only at
  this point. One `run.json` is written. Parked ranks show about 0 % CPU while rank 0 runs RFE, and an exception in any
  rank aborts the whole job.

### D2 (E6a): hybrid MPI × OpenMP extraction

* **Idea:** P ranks, each running the existing `extract_dataset` on its share of the images with T OpenMP threads and 1
  loader. **No new kernel code.** The "pure kernel" principle of [HPC_ARCHITECTURE.md](../docs/hpc/HPC_ARCHITECTURE.md#1-design-principles)
  pays off here.
* **Why it should help** (a hypothesis to test):
  * Per image, the useful CPU is ≈ 0.47 s C++, ≈ 0.12 s of serial Python (edge + shape) and ≈ 0.26 s of loading
    (decode + resize, on the loader threads). These come from the 28 Nov VTune profile: 1,329 s, 347 s and 755 s over
    2,858 images.
  * Today the C++ part is parallel inside the image and the Python part is not, so Amdahl applies *inside every image*.
    With P ranks, P Python steps run at the same time.
  * **Indicator:** extraction CPU per image should fall from 1.42 s toward ≈ 0.9–1.0 s, because the spin goes away.
* **Flow:**
  * rank 0 lists the images, then `bcast`s the list (pickled; small).
  * Each rank takes `block_ranges` or `cyclic_indices` and extracts into its own float32 block.
  * `collect: gather` uses buffer `Gatherv` (uppercase, no pickle). Block decomposition lands **directly in the final
    matrix** with no copy. Cyclic decomposition needs one reorder copy on rank 0, or per-rank `Recv` with a strided
    `Create_vector` datatype (derived datatypes, no copy).
  * Failed images are gathered as name lists, and rank 0 compacts the rows the way the serial path skips them.
* **Variants to compare:**
  * block vs cyclic: on 2 P + 8 E cores, block gives the P-core ranks equal work, so they finish early and wait (stragglers, W12);
  * gather at the end vs `collect: stream`: an `Isend` per 32-image batch overlaps communication with the next batch's
    compute (W9 non-blocking and overlap), keeps each message ≈ 27 MB (far below the 2 GiB int-count limit; MS-MPI has no MPI-4
    large-count calls), and stops each rank holding its whole share;
  * pickled `gather` vs buffer `Gatherv`: the cost of pickling (the `tools/mpi/README.md` rule).
* **Gate:** `features_train.npy` and `features_test.npy` byte-identical to the local run with the same dtype. That holds
  because the OpenMP tile loop computes each tile on one thread, so T does not change any value. The
  parity test already relies on this.
* **Estimate:** extraction 443 → **≈ 250–320 s** at the best (P, T) on this laptop (1.4–1.8×). Compare with **A6**
  (`features.overlap_python`, implemented but off), which hides the same serial step inside one process. If A6 gets close,
  report that honestly: then MPI's value is the distributed-memory model, not the speed.

### D3 (S2): dynamic master–worker extraction

* rank 0 is the dispatcher and collector. It hands out 1–4 images per request:
  `recv(ANY_SOURCE, tag=READY)` → `send(task, dest=status.source, tag=TASK)`, then receives the block with `Recv` into the
  final matrix slots. A `STOP` tag ends the work.
* **Deadlock avoidance:** workers always send their result, then post the receive for the next task. The dispatcher always
  receives from `ANY_SOURCE`, and every message has a distinct tag. Show one *broken* ordering in the slides, where both
  sides block in `Send` on large messages, with its fix.
* The dispatcher parks between messages (`Iprobe` + 1 ms sleep), so P = 13 on 12 CPUs is fine: rank 0 is almost idle.
* **Expected:** better than static schedules on the hybrid CPU (P-core ranks take more images). Report the images per rank.
* *Optional, beyond the course deck:* a one-sided shared counter (`Win` + `Fetch_and_op`) replaces the dispatcher. Every
  rank grabs the next index itself. Check that MS-MPI supports it first.

### D4 (E6c): MPI-IO collective write

* Needs `storage.format: npy`.
  * rank 0 writes the `.npy` header (`np.lib.format`) and the `.meta.npz`, then broadcasts the header length.
  * Every rank opens the temporary file, `File.Open(MODE_WRONLY | MODE_CREATE)`. Under block decomposition it calls
    `Write_at_all(offset = header + first_row × row_bytes)`. Under cyclic it calls `Set_view` with an indexed-block filetype
    and then `Write_all`: the two Week 10 example codes, applied.
  * `Close`, `Barrier`, then rank 0 renames the file into place (the atomic-write rule of `data/io.py`).
  * `label` then hard-links the matrix as today.
* **Gate:** the file is byte-identical to the gathered one.
* **What it buys:** memory. No rank ever holds the full 1.92 GB training matrix. Rank 0's peak in `extract` falls from
  2.1 GB to about 1.9 GB / P. That is the distributed-memory argument, and it mattered when the augmented set did not fit
  ([HARDWARE 3.5](../final/HARDWARE.md#35-memory-capacity-the-full-augmented-set-does-not-fit)). Time: both paths take
  about 5 s here; report it as equal.
* **Fallback** if MS-MPI's MPI-IO misbehaves on NTFS: every rank opens the preallocated file with `np.memmap(mode="r+")`
  and writes its own rows. That is a useful comparison as well: the OS page cache against MPI-IO.

### D5 (C3): training task farm

* After `train.split` on rank 0:
  * `bcast` the shapes and dtype, then `Bcast` `X_train` (50,870 × 118: 24 MB in float32, 48 MB in float64) and `y` as buffers.
  * Every worker recomputes the fold indices from the same `StratifiedKFold(random_state)`, so only a task id travels.
* **Master–worker** over the same 12 tasks as A2, in **LPT order:** SVC final, the SVC folds, RF final, the RF folds.
  Each task calls the existing `_run_training_task`, which keeps the results identical.
* **Results traffic:**
  * fold score + wall + CPU (small `send`);
  * the B1 out-of-fold decision values, ≈ 10,174 × 6 float64 per fold, about 0.5 MB `Send`;
  * **lazy model transfer:** a worker keeps its final model and sends it (pickled) only if rank 0 asks for it after the CV
    picks the winner. So the losing RandomForest never crosses the wire (communication avoidance).
* Threads per rank: RF tasks get `n_jobs = threads_per_rank`. With B5 (oneDAL), measure SVC tasks × oneDAL threads as a hybrid point.
* **Gate:** CV scores, support-vector counts and `group_03_output.csv` identical to the Phase B run (as A2 was to the sequential schedule).
* **Estimate on this laptop:** 891 s → ≈ 850–950 s. Do not promise a gain. The critical path is the slowest libsvm fold.
  The farm earns its place on 2 nodes (D10) and for D8.

### D6: distributed inference (and overlays)

* Each rank memory-maps the `.npy` and reads only its `block_ranges` rows, a parallel read with no scatter.
* It loads the bundle from disk. Compare once with a `bcast` of the pickled bundle.
* Then `transform` → `_predict_chunk` → `Gatherv` the labels (int64) and the probabilities (n × 4 float64) to rank 0. Rank 0
  applies the margin rule and writes as today.
* Block against cyclic chunks: row cost is uniform, so imbalance comes only from P-cores against E-cores.
* `mark`: a cyclic split of the 576 overlays, then a `gather` of the counts. It is short (13 s), but it makes every heavy
  stage distributed.
* **Gate:** predictions and probabilities bit-identical. **Estimate:** 152 → ≈ 140–170 s (the same as A3).

### D7 (E7): scaling study

| Sweep | Points | Workload | Baseline for speedup | About how long it loads the CPU |
|---|---|---|---|---|
| Hybrid grid (P ranks × T threads × L loaders ≈ 12) | (1, 10, 2) = today's preset, (2, 5, 1), (3, 3, 1), (4, 2, 1), (6, 1, 1), (12, 1, 0) | `extract --augmented --img 500` | **(1, 10, 2), the best single process**, never MPI P = 1 ("How to fool the masses") | 6 points × 4 runs × ≈ 80 s ≈ 35 min |
| Strong scaling, pure MPI (T = 1, L = 0) | P = 1, 2, 4, 6, 8, 10, 12 | the same 500 images | P = 1 for Karp–Flatt; the (1, 10, 2) line for the honest speedup | ≈ 50 min |
| Weak scaling | P = 1, 2, 4, 8 with 50 × P images (`--img`) | extract | P = 1 | ≈ 20 min |
| `wait: block` vs `park` | P = 12, full `run-all` at 500 images | run-all | – | 2 × ≈ 8 min |
| End to end | best (P, T) with D2 + D5 + D6 | `run-all --augmented --img all` | the Phase B run at the same storage format | ≈ 30 min |

* **Report** speedup, efficiency, **Karp–Flatt e(p)**, imbalance `t_max / t_mean`, comm fraction `comm_s / wall`, images per
  rank, CPU per image, and the measured against the α–β-predicted communication time.
  * A rising e(p) means overhead or contention; a flat e(p) means a true serial part.
  * Expect a knee once the E-cores and the 15 W limit take over.
* **Tools:**
  * `run_benchmark.py` gets `--launcher "mpiexec -n {p}"` and a `ranks` sweep axis, so one command runs the grid, interleaved;
  * `scaling_analysis.py` gets the imbalance and comm-fraction columns;
  * `performance_report.py` gets method tags `MPI-x`, `MPI-IO`, `MPI-farm`.
* **Rules:** plugged in, *Best performance* mode, `preflight.py` clean, one run at a time, interleaved sweep points,
  1 warm-up + 3 repeats, median and spread. Nothing else on the laptop runs during a sweep.

### D8 (E6b), D9, D10: after the presentation (for the report)

* **D8, distributed hyper-parameter search.** For example C ∈ {1, 10, 100} × γ ∈ {scale, 0.003, 0.03} × 5 folds = 45 SVC
  tasks on the D5 farm, at 500 images. Compare with `GridSearchCV(n_jobs=P)`. With many unequal tasks, dynamic scheduling
  and LPT order matter. The best parameters may differ from Sem-1's C = 10: report them, but do not adopt them into the
  pipeline (that would be a model change, not an HPC change).
* **D9, RFE with Allreduce.**
  * In each of the 13 rounds, every rank fits 50 / P trees with **exactly the seeds scikit-learn's forest would draw**
    (and their bootstrap rows).
  * Then `Allreduce(SUM)` of the per-tree importance vectors and of the count of non-trivial trees. Every rank drops the
    same `step` features, with scikit-learn's tie rule.
  * This is the closest thing in this pipeline to the gradient all-reduce of data-parallel training (W9). It is the
    one place where a reduction drives the algorithm.
  * **Risks:** the summation order changes the last bits, which may flip a tie, so compare the selected feature lists. The
    seeds and bootstrap come from private scikit-learn API (version-pinned in the lock file).
  * No speedup on one node, where RFE already uses 9 CPUs.
* **D10, two laptops.** Step-by-step guide: [08_mpi_two_laptops.md](08_mpi_two_laptops.md).
  * MS-MPI on both, the same repo, venv and data paths, and `verify-data` on both (the SHA-256 manifest proves identical data).
  * Allow `smpd` / `mpiexec` through the firewall, start `smpd -d` on each node (or use the MS-MPI Launch Service), then
    `mpiexec -hosts 2 lapA 6 lapB 6 ...`.
  * There is no shared file system, so use `collect: gather` (MPI-IO would write two separate local files).
  * Measure the α–β model across Wi-Fi or LAN first. A 1.92 GB gather at about 50–100 MB/s costs about 20–40 s against
    about 150 s of extraction per node, which is still worth it.
  * The nodes differ (the team's Ryzen 5 3500U is in `cpp_backend.resolve_threads`'s docstring), so use D3's dynamic
    schedule.
  * **Expected:** extraction close to 2×. The slowest SVC fold gets shorter because each node runs 6 training tasks
    instead of 12. That is the measurement that shows what MPI is for.

## 4. Code changes at a glance

| File | Change | Item |
|---|---|---|
| `src/cricket_detector/parallel/__init__.py`, `mpi.py`, `decompose.py` | new: context, park / sync, thread budget, abort hook, timing reductions; pure decomposition helpers | D1 |
| `config.py`, `configs/default.yaml` docs, `docs/CONFIGURATION.md` | `execution` section + validation; defaults = local | D1 |
| `cli.py`, `observability.py`, `reporting.py` | rank-0-only finalisation and reports, per-rank logs, `mpi` block in `run.json` | D1 |
| `pipeline.py` | dispatch per stage; root-only stages park the other ranks | D1–D6 |
| `features/mpi_extract.py` | decomposition, Gatherv / stream / dynamic, failed-image compaction | D2, D3 |
| `data/mpi_io.py` (+ `read_feature_rows` in `data/io.py`) | header + collective write; memory-mapped row-range reads | D4, D6 |
| `modeling/mpi_farm.py` | Bcast + master–worker over `_run_training_task`; lazy model transfer | D5 (D8) |
| `inference/mpi_predict.py`, `inference/marker.py` | row-range predict + Gatherv; cyclic overlays | D6 |
| `configs/experiments/augmented_mpi.yaml`, `smoke_mpi.yaml` | Phase B + `execution.backend: mpi` + `storage.format: npy` | D1 |
| `run.bat` | `--mpi N` flag that wraps `mpiexec -n N` with the venv's python | D1 |
| `tools/mpi/mpi_hello.py` | collective cost table, α–β fit | D0 |
| `tools/benchmarking/run_benchmark.py`, `tools/analysis/scaling_analysis.py`, `performance_report.py` | launcher and ranks sweep; imbalance and comm columns; method tags | D7 |
| `tools/benchmarking/experiments.yaml`, `docs/hpc/HPC_IMPROVEMENTS.md`, `runbook/RESULTS_LOG.md`, new `runbook/08_mpi.md` | catalogue entries, status, step-by-step guide | all |
| *optional* `cpp/tests/mpi_extract_driver.cpp` | C++ MPI driver over `cf_extract_image` on dumped images (needs the MS-MPI SDK), so MPI is also shown in C as in the course codes | stretch |

## 5. Tests and correctness gates

* **Without MPI (always run):** `tests/test_decompose.py` covers block and cyclic coverage (every index exactly once),
  counts and displacements, LPT order, and failed-image compaction. Config validation covers `execution`.
* **With MPI** (`tests/test_mpi.py`, marked `mpi`, skipped when `mpiexec` is missing): each test launches
  `mpiexec -n 3 python tests/mpi_scripts/<case>.py` on the synthetic images from `conftest.py`, with a subprocess timeout.
  * extraction is byte-identical to `extract_dataset` for block, cyclic, dynamic, gather, stream and mpiio;
  * the farm's CV scores and decision values equal `_cv_and_fit_concurrently`'s;
  * inference equals `parallel_predict`;
  * an exception in rank 2 aborts the job (non-zero exit, no hang).
* **On real data:** `run-all` at 500 images with MPI against the Phase B preset with `storage.format: npy` at 500 images:
  `fc.exe /b` on `group_03_output.csv`, the same CV scores, support vectors and hold-out F1 to every digit
  (`tools/analysis/quality_gate.py` as the second check).
* The local backend must stay untouched: the existing 127 tests pass with `execution` absent.

## 6. Expected results (hypotheses to test)

| Part | Phase B (s) | With MPI on this laptop (s) | Why |
|---|---:|---:|---|
| Feature extraction | 443 | **≈ 250–320** | the serial Python step runs in every rank; spin goes away |
| Model CV + fits | 891 | ≈ 850–950 | same critical path (one libsvm fold); gains only with D10 |
| Predict, evaluate, mark | 168 | ≈ 150–180 | already parallel (A3, A4) |
| RFE, I/O, other | 204 | ≈ 205 | root-only |
| **Total** | **1,706** | **≈ 1,450–1,650** | most of the gain from D2 |

A small end-to-end gain with a large extraction gain is the expected and explainable result. It fits the course's warning
against promising speedups. The strong points for the viva:

1. Where MPI helps on one node and why: a serial section per process, and Amdahl inside each image.
2. Where it cannot help: one libsvm fit, and the dependent RFE rounds.
3. What a second node changes: power, memory bandwidth and contention.

## 7. Risks

| Risk | Effect | Mitigation |
|---|---|---|
| MS-MPI install or firewall problems on Windows | no MPI at all | D0 first, tonight; fallback `impi-rt`; WSL2 only after the presentation |
| Idle ranks busy-poll in blocking calls | distorted timings of RFE and the other root-only stages | `wait: park`; verify with the resource monitor; report `block` against `park` |
| Oversubscription (ranks × threads, joblib pools inside ranks) | slower than local, noisy | thread budget; `n_jobs = 1` inside MPI stages; per-rank `threadpool_limits` |
| Deadlock or a crashed rank | hung run, lost evening | abort hook; stage-name sync; test timeouts; distinct tags |
| Memory: P interpreters (≈ 200–300 MB each) + root buffers during RFE's 7.3 GB peak | swapping at P = 12 | parked ranks free their blocks (`del` + `gc`); `npy` memmap instead of `npz`; stream / MPI-IO; watch peak RSS (MAX and SUM) |
| Messages ≥ 2 GiB | failure in Gatherv | batches of 32 images (`stream`), or MPI-IO |
| Timing noise on this laptop (a 2× same-config rerun, 21.8 % spread across repeats) | unconvincing scaling curves | the D7 rules; quote medians and spreads; machine state in every `run.json` |
| Time before the code freeze (Thu 3 Dec) | half-finished MPI code at the freeze | tiers below; D1 + D2 alone are a complete MPI story |

## 8. Schedule (presentation Sun 6 Dec; code freeze Thu 3 Dec)

| Day | Work | Machine load |
|---|---|---|
| **Tue 1 Dec** (tonight) | D0: install MS-MPI, `mpi_hello` with ping-pong and the α–β fit; start D1 | `mpi_hello` takes seconds |
| **Wed 2 Dec** | D1 done, D2 (block + cyclic, gather) + `test_decompose` / `test_mpi`; 500-image parity check | evening: D7 hybrid grid (≈ 35 min) and strong scaling (≈ 50 min) |
| **Thu 3 Dec** (freeze) | D5 if D2 was green by noon, else D3 or D6; end-to-end MPI run at 500 images for the gate | night: one full `run-all` with MPI (≈ 30 min) |
| Fri 4 – Sat 5 Dec | no new code: scaling plots, Karp–Flatt, α–β comparison, **one MPI slide** (hybrid grid chart + the "where MPI helps / cannot help" table), rehearsal | – |
| After 6 Dec (report) | D4, D6 if skipped, D8, D9, D10 | |

* **Minimum, never cut:** D0 + D1 + D2 + the hybrid-grid chart from D7. That is a complete, measured MPI result:
  SPMD, Bcast, Gatherv, Reduce(MAX/MIN), hybrid MPI + OpenMP, load imbalance and Karp–Flatt.
* **If behind, cut in this order:** D10 → D9 → D8 → D4 → D3 → D6 → D5.
* **Do not let MPI take the slot of the controlled timings.** The unprofiled E5 against E0 runs
  ([OPTIMISATION_PLAN_AUGMENTED.md section 6](OPTIMISATION_PLAN_AUGMENTED.md#6-measurement-protocol)) are still to do and carry
  the headline number.

## 9. Course concepts covered

| Concept (weeks 9–12) | Where |
|---|---|
| SPMD, rank and size, `MPI_Wtime` | D1 (the whole CLI under `mpiexec`) |
| Broadcast | D2 image list, D5 `Bcast` of `X_train`, run id and config hash |
| Variable-size gather (`Gatherv`), buffer vs pickle | D2, D6 |
| Reduce (MAX / MIN / SUM), Allreduce | the timing of every MPI stage; D9 importances |
| Point-to-point, tags, `ANY_SOURCE`, deadlock and its fix | D3, D5 master–worker |
| Non-blocking communication and overlap | D2 `stream` (Isend per batch), parked waits (`Ibarrier` + `Test`) |
| Communicators (`Comm.Split` / `Split_type`) | D1 node-local thread budget; D10 |
| MPI-IO, file views, collective writes | D4 |
| Derived datatypes | D2 cyclic gather into place (`Create_vector`), D4 file view |
| Cost of communication (α–β), cost of collectives | D0, compared with measured `comm_s` in D7 |
| Hybrid MPI + threads | D2 (MPI × OpenMP), D5 (MPI × RF / oneDAL threads) |
| Static vs dynamic scheduling, stragglers on a hybrid CPU | D2 block / cyclic vs D3 dynamic |
| Strong and weak scaling, Karp–Flatt, Amdahl with overhead | D7 |
| Distributed memory at scale | D4 (no rank holds the full matrix), D10 |

Record every result, including the ones that did not help, in [RESULTS_LOG.md](RESULTS_LOG.md).
