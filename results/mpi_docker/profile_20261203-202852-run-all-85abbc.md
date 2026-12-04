# MPI run profile: 20261203-202852-run-all-85abbc

- command: `cricket-detector run-all --stages extract -o features.distributed=mpi -o paths.processed=results/mpi_docker/processed -o paths.artifacts=results/mpi_docker/artifacts -o paths.results=results/mpi_docker -o runtime.final_report=false -o features.opencv_threads=0 -o storage.dtype=float32 -o features.storage=npz`
- status: **success**, started 2026-12-03T20:28:52+00:00 UTC
- rank 0 environment: Python 3.12.16, Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.36, 4 logical CPU(s) visible to rank 0's container

## Time

| measure | seconds |
| --- | --- |
| end to end, measured on the host (docker exec + mpirun + all ranks) | 259.94 |
| mpirun job (launch, all ranks, gather, write) | 258.65 |
| rank 0 process, start to finish (run.json total_wall_s) | 239.3697 |
| rank 0 peak memory MB | 555.0 |

## Stages (rank 0 process)

| stage | backend | wall s | CPU s | peak RSS MB | images | img/s | baseline wall s | speedup | efficiency | Karp-Flatt e |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| extract.train | mpi4-serial | 197.9618 | 185.4795 | 555.0 | 326 | 1.6602 | 556.5902 | 2.81x | 0.70 | 0.141 |
| extract.train.write |  | 4.1555 | 0.6193 | 555.0 |  |  | 8.0701 | 1.94x | 1.94 | - |
| extract.test | mpi4-serial | 36.0408 | 33.9115 | 555.0 | 64 | 1.7889 | 113.9645 | 3.16x | 0.79 | 0.088 |
| extract.test.write |  | 1.1306 | 0.2089 | 555.0 |  |  | 1.1452 | 1.01x | 1.01 | - |

## MPI: extract.train

- **4 ranks** on node1, node2, node3, node4
- slowest rank **195.3329 s**, fastest 191.1224 s, load imbalance (max/min) **1.022**
- gather: 261.9 MB in 1.2733 s (206 MB/s)
- stage wall 197.9618 s; time outside the slowest rank's compute (listing images, bcast, barrier, gather, assembly): 2.63 s

| rank | host | images | seconds | img/s | load wait s | descriptor s | peak RSS MB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | node1 | 82 | 195.057 | 0.42 | 25.66 | 169.004 | 555.0 |
| 1 | node2 | 82 | 195.333 | 0.42 | 26.052 | 168.988 | 349.4 |
| 2 | node3 | 81 | 192.467 | 0.42 | 24.342 | 167.837 | 352.5 |
| 3 | node4 | 81 | 191.122 | 0.42 | 25.21 | 165.484 | 353.5 |

## MPI: extract.test

- **4 ranks** on node1, node2, node3, node4
- slowest rank **35.6144 s**, fastest 34.5707 s, load imbalance (max/min) **1.03**
- gather: 51.4 MB in 1.2042 s (43 MB/s)
- stage wall 36.0408 s; time outside the slowest rank's compute (listing images, bcast, barrier, gather, assembly): 0.43 s

| rank | host | images | seconds | img/s | load wait s | descriptor s | peak RSS MB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | node1 | 16 | 34.571 | 0.46 | 5.012 | 29.526 | 555.0 |
| 1 | node2 | 16 | 35.614 | 0.45 | 4.905 | 30.667 | 349.4 |
| 2 | node3 | 16 | 35.595 | 0.45 | 5.306 | 30.256 | 352.5 |
| 3 | node4 | 16 | 35.03 | 0.46 | 4.976 | 30.02 | 353.5 |

## Containers (docker stats)

Samples from 01:58:34 to 02:02:56. CPU % is of one core (100 % = 1 CPU busy); 'mean busy' averages the samples above 1 %. Network and disk are the change during the run.

| container | samples | peak CPU % | mean busy CPU % | peak mem MiB | limit MiB | net RX MiB | net TX MiB | disk read MiB | disk write MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cricket-mpi-node1-1 | 76 | 101 | 93 | 539 | 1,200 | 235 | 0 | 0 | 8 |
| cricket-mpi-node2-1 | 76 | 101 | 94 | 288 | 700 | 0 | 79 | 0 | 8 |
| cricket-mpi-node3-1 | 76 | 100 | 94 | 289 | 700 | 0 | 78 | 1 | 8 |
| cricket-mpi-node4-1 | 76 | 101 | 96 | 298 | 700 | 0 | 77 | 0 | 8 |

