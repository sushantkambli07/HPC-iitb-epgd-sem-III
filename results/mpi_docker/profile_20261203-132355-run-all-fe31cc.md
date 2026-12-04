# MPI run profile: 20261203-132355-run-all-fe31cc

- command: `cricket-detector run-all --stages extract -o features.distributed=mpi -o paths.processed=results/mpi_docker/processed -o paths.artifacts=results/mpi_docker/artifacts -o paths.results=results/mpi_docker -o runtime.final_report=false -o storage.dtype=float32 -o features.storage=npz`
- status: **success**, started 2026-12-03T13:23:55+00:00 UTC
- rank 0 environment: Python 3.12.16, Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.36, 4 logical CPU(s) visible to rank 0's container

## Time

| measure | seconds |
| --- | --- |
| end to end, measured on the host (docker exec + mpirun + all ranks) | 688.91 |
| mpirun job (launch, all ranks, gather, write) | 687.87 |
| rank 0 process, start to finish (run.json total_wall_s) | 673.7321 |
| rank 0 peak memory MB | 751.8 |

## Stages (rank 0 process)

| stage | backend | wall s | CPU s | peak RSS MB | images | img/s |
| --- | --- | --- | --- | --- | --- | --- |
| extract.train | mpi1-serial | 525.1251 | 511.898 | 751.8 | 326 | 0.6222 |
| extract.train.write |  | 6.2898 | 0.8889 | 751.8 |  |  |
| extract.test | mpi1-serial | 141.2666 | 138.0286 | 751.8 | 64 | 0.454 |
| extract.test.write |  | 0.9884 | 0.2281 | 751.8 |  |  |

## MPI: extract.train

- **1 ranks** on node1
- slowest rank **520.8726 s**, fastest 520.8726 s, load imbalance (max/min) **1.0**
- gather: 261.9 MB in 3.029 s (86 MB/s)
- stage wall 525.1251 s; time outside the slowest rank's compute (listing images, bcast, barrier, gather, assembly): 4.25 s

| rank | host | images | seconds | img/s | load wait s | descriptor s | peak RSS MB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | node1 | 326 | 520.873 | 0.63 | 69.24 | 450.719 | 751.8 |

## MPI: extract.test

- **1 ranks** on node1
- slowest rank **140.6921 s**, fastest 140.6921 s, load imbalance (max/min) **1.0**
- gather: 51.4 MB in 0.2461 s (209 MB/s)
- stage wall 141.2666 s; time outside the slowest rank's compute (listing images, bcast, barrier, gather, assembly): 0.57 s

| rank | host | images | seconds | img/s | load wait s | descriptor s | peak RSS MB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | node1 | 64 | 140.692 | 0.45 | 18.303 | 122.128 | 751.8 |

## Containers (docker stats)

Samples from 18:53:42 to 19:05:15. CPU % is of one core (100 % = 1 CPU busy); 'mean busy' averages the samples above 1 %. Network and disk are the change during the run.

| container | samples | peak CPU % | mean busy CPU % | peak mem MiB | limit MiB | net RX MiB | net TX MiB | disk read MiB | disk write MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cricket-mpi-node1-1 | 206 | 102 | 97 | 611 | 1,500 | 0 | 0 | 365 | 8 |
| cricket-mpi-node2-1 | 206 | 17 | 10 | 13 | 700 | 0 | 0 | 0 | 0 |
| cricket-mpi-node3-1 | 206 | 15 | 12 | 13 | 700 | 0 | 0 | 0 | 0 |
| cricket-mpi-node4-1 | 206 | 15 | 12 | 17 | 700 | 0 | 0 | 0 | 0 |

