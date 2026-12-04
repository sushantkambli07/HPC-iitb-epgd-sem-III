# MPI run profile: 20261203-192504-run-all-aedc74

- command: `cricket-detector run-all --stages extract -o paths.processed=results/mpi_docker/processed -o paths.artifacts=results/mpi_docker/artifacts -o paths.results=results/mpi_docker -o runtime.final_report=false -o features.opencv_threads=0 -o storage.dtype=float32 -o features.storage=npz`
- status: **success**, started 2026-12-03T19:25:04+00:00 UTC
- rank 0 environment: Python 3.12.16, Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.36, 4 logical CPU(s) visible to rank 0's container

## Time

| measure | seconds |
| --- | --- |
| end to end, measured on the host (docker exec + mpirun + all ranks) | 809.02 |
| mpirun job (launch, all ranks, gather, write) | 807.88 |
| rank 0 process, start to finish (run.json total_wall_s) | 787.8006 |
| rank 0 peak memory MB | 529.5 |

## Stages (rank 0 process)

| stage | backend | wall s | CPU s | peak RSS MB | images | img/s |
| --- | --- | --- | --- | --- | --- | --- |
| extract.train | serial | 651.7337 | 637.2509 | 529.5 | 326 | 0.5017 |
| extract.train.write |  | 7.6013 | 3.8773 | 529.5 |  |  |
| extract.test | serial | 127.3678 | 124.3667 | 529.5 | 64 | 0.5041 |
| extract.test.write |  | 0.9412 | 0.1685 | 529.5 |  |  |

## Containers (docker stats)

Samples from 00:54:45 to 01:08:15. CPU % is of one core (100 % = 1 CPU busy); 'mean busy' averages the samples above 1 %. Network and disk are the change during the run.

| container | samples | peak CPU % | mean busy CPU % | peak mem MiB | limit MiB | net RX MiB | net TX MiB | disk read MiB | disk write MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cricket-mpi-node1-1 | 242 | 102 | 96 | 508 | 1,200 | 0 | 0 | 374 | 0 |
| cricket-mpi-node2-1 | 242 | 0 | 0 | 6 | 700 | 0 | 0 | 0 | 0 |
| cricket-mpi-node3-1 | 242 | 0 | 0 | 5 | 700 | 0 | 0 | 0 | 0 |
| cricket-mpi-node4-1 | 242 | 0 | 0 | 12 | 700 | 0 | 0 | 0 | 0 |

