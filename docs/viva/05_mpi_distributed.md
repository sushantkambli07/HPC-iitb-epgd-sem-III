# 5. Distributed memory and MPI (Week 4, MPI decks)

**Be honest about the status:** the MPI backend (`src/cricket_detector/features/mpi_backend.py`, items M1/M2) is
**written and has a test, but has not been run**. The laptop has the `mpi4py` binding but no MPI runtime (`msmpi.dll` is
missing). `tests/test_hpc.py::test_mpi_backend_matches_serial` runs automatically once `mpiexec` is on the PATH. Say so
before they ask.

---

## 5.1 Concepts

### Q: What is the distributed-memory model?
**Answer:** Every process (rank) has its **own private memory**. There is no shared address space, so the only way to
share data is to **send messages**. It is the model for clusters, because threads cannot span nodes.

### Q: What is SPMD?
**Answer:** Single Program, Multiple Data. The launcher starts P copies of the same program. Each copy asks "who am I?"
(`rank`) and "how many of us?" (`size`), and works on its own slice of the data. `if rank == 0` branches give rank 0
special jobs such as writing files.

**In our project:** `mpiexec -n 6 python -m cricket_detector extract -c configs/hpc.yaml -o execution.backend=mpi`.
- Every rank runs the same CLI.
- Only rank 0 records the run and logs at INFO level.
- The other ranks take part in extraction only, and `run_all` stops them after it.

### Q: How do ranks map to hardware?
**Answer:** Ranks on one node communicate through shared memory, which is fast. Ranks on different nodes communicate over
the network, which is slower. Placement matters because locality still matters. On our one laptop all ranks are on the
same 6 cores.

---

## 5.2 Our MPI design (M1 / M2)

### Q: Walk me through your MPI extraction.
**Answer:**
1. **`Bcast`**: rank 0 broadcasts the image list, so every rank has the same work list.
2. **Cyclic decomposition**: rank *r* takes images *r, r + P, r + 2P, …*. Neighbouring images go to different ranks, so
   any slow region of the list is spread over all ranks. It is the MPI equivalent of `schedule(static, 1)`.
3. **`Barrier` + `Wtime`**: all ranks start the clock together.
4. Each rank extracts its images.
5. **`Reduce(MAX)` and `Reduce(MIN)`** of the compute times give the slowest and fastest rank, and
   `imbalance_max_over_min`. This is the course's "report the max across ranks" rule.
6. **Gather**: the metadata goes by a small pickled `gather`. The feature rows go either by **`Gatherv`** (contiguous
   float buffers with per-rank counts and displacements) or by a pickled `gather`, for comparison.
7. Rank 0 puts the rows back into image order and alone writes the files.

### Q: Why `Gatherv` and not `Gather`?
**Answer:** Ranks own **unequal** numbers of images: 326 images on 6 ranks is 55, 55, 54, 54, 54, 54. Plain `Gather`
needs the same count from every rank. `Gatherv` takes a per-rank **counts** array and a **displacements** array, so the
rows land in one contiguous buffer on rank 0.

### Q: What is the difference between lower-case `gather` and upper-case `Gatherv` in mpi4py?
**Answer:**
- **Lower-case** methods pickle arbitrary Python objects. They are convenient, but they make extra copies and add
  serialisation time.
- **Upper-case** methods send raw buffers (NumPy arrays) directly with an MPI datatype. No pickling, so it is close to
  the speed of a memory copy.

M2 measures exactly that difference. On the original data it is ≈ 657 MB on rank 0, and ≈ 3.8 GB on the augmented data,
where pickling could also double the memory needed on rank 0. This is the course's "derived datatypes / contiguous
buffers" lesson.

### Q: How would you predict the gather time?
**Answer:** With the **α–β model** for one message: `T(n) = α + n / β`, where α is the latency and β the bandwidth. For a
gather to one root, roughly `(P − 1) · α + total_bytes / β`. With hundreds of MB, the latency term is negligible and the
bandwidth term dominates. Plan item A5 is a ping-pong benchmark to *fit* α and β first, and then compare the predicted
with the measured `t_gather_s`, which the code already records. Not yet run.

### Q: Why gather everything to rank 0 at all?
**Answer:** Because the next stages (label, train) run on one process and read one file. Two alternatives are planned:
- **M3, MPI-IO:** every rank writes its rows straight into one shared binary file at `offset = first_row × 3,290 ×
  itemsize` with `File.Write_at_all`, so there is no gather at all.
- **M4, master–worker:** dynamic scheduling with point-to-point messages, and non-blocking `Isend` of image *k* while
  computing image *k + 1*.

Both are not implemented, and listed as Phase 3 stretch items.

---

## 5.3 Point-to-point, deadlock and collectives

### Q: What is a deadlock in MPI and how do you avoid it?
**Answer:** Both ranks call `Send` first and then `Recv`. If `Send` blocks until a matching receive is posted, neither
rank reaches its `Recv`. Small messages may slip through the buffer and "work", while large ones hang. Fixes:
- order the calls: even ranks send first, odd ranks receive first;
- use `MPI_Sendrecv`;
- use non-blocking `Isend`/`Irecv` + `Wait`.

`MPI_Ssend` is a good debugging tool: if the code deadlocks with it, you were relying on hidden buffering.

**In our project:** we only use **collectives**, which every rank calls in the same order. So there is no hand-written
send/receive pairing that could deadlock.

### Q: Name the main collectives and what they are for.
**Answer:**

| Collective | What happens | Use |
|---|---|---|
| `Bcast` | root → everyone the same data | our image list; initial weights in training |
| `Scatter` / `Scatterv` | root splits data into chunks for ranks | distribute work |
| `Gather` / `Gatherv` | chunks → root | our feature rows |
| `Allgather` | everyone gets everyone's chunk | reassemble sharded tensors (FSDP) |
| `Reduce` | combine (sum, max…) to root | our MAX/MIN compute times |
| `Allreduce` | reduce + broadcast | gradient averaging in data-parallel training; our planned ANOVA (M5) |
| `Reduce_scatter` | reduced slices to each rank | ZeRO/FSDP |
| `Alltoall` | everyone sends a distinct chunk to everyone | transposes, mixture-of-experts routing; the most expensive |
| `Barrier` | wait for all | timing only |

### Q: How is all-reduce implemented efficiently?
**Answer:**
- **Tree:** log P steps, which is good for latency.
- **Ring:** reduce-scatter then all-gather, P − 1 steps each. Every rank sends about 2(P − 1)/P of the data,
  **independent of P**, so it is bandwidth-optimal for large messages. That is what NCCL and Horovod use for gradients.

Its latency term grows linearly with P, so libraries switch algorithms by message size. We did not need all-reduce,
because our models are not gradient-trained networks.

### Q: Why aggregate small messages into big ones?
**Answer:** Each message costs α (latency) regardless of size. Many small messages are latency-bound; few big ones are
bandwidth-bound. That is why DDP buckets gradients. Our design follows it: one gather of big contiguous buffers, not one
message per tile.

---

## 5.4 Why MPI on one laptop

### Q: If MPI won't be faster than your process pool, why build it?
**Answer:** On one node, MPI ranks are processes on the same 6 cores, plus explicit messages, so at best they **match**
the pool. Its value is different:
1. **The same code runs unchanged across nodes.** Extraction is coarse-grained (1.68 MB per 0.6 s), so even over a
   1 GB/s network T_comm / T_comp stays below 1 %. It should keep scaling across a cluster.
2. **Communication can be predicted and measured.** α–β against the measured gather, pickled against `Gatherv`.
3. It demonstrates the course's SPMD and collective patterns on our own workload.

The guidelines grade analysis. A measured "MPI equals the pool on one node, and here is why" is a result.

### Q: Any MPI-specific overheads you planned for?
**Answer:** Yes. Every rank is a fresh Python interpreter, so the ≈ 1.8 s import cost is paid **P times** at start-up.
The lazy imports (S5) help there too. Also, rank 0 needs memory for the whole gathered matrix, plus a second copy
if it is pickled. That is why `Gatherv` is the default (`execution.mpi_gather: gatherv`).

### Q: What would hybrid MPI + threads look like for you (M6)?
**Answer:** For example 3 ranks × 2 OpenCV threads instead of 6 × 1, or a split communicator (`Comm_split`) so one group
extracts the training images while another extracts the test images. The lecture's `prime_number_count_mpi_omp.c` is
the pattern. It is not implemented, and it is the natural next step on a real cluster: MPI between nodes, threads or
processes inside each node.

### Q: How would you run it on a cluster?
**Answer:**
1. A Slurm batch script requesting N nodes, with `srun` or `mpiexec` launching one rank per core (or per node with
   inner threads).
2. Images on the shared parallel file system.
3. Only rank 0 writes the outputs, or every rank writes its own part with MPI-IO (M3).
4. We would first run the α–β ping-pong between nodes to know the network's latency and bandwidth.

This is stretch item X2, and depends on cluster access.
