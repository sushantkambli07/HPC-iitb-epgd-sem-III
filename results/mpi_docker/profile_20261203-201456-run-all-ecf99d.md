# MPI run profile: 20261203-201456-run-all-ecf99d

- command: `cricket-detector run-all --stages extract -o paths.processed=results/mpi_docker/processed -o paths.artifacts=results/mpi_docker/artifacts -o paths.results=results/mpi_docker -o runtime.final_report=false -o features.opencv_threads=0 -o storage.dtype=float32 -o features.storage=npz`
- status: **success**, started 2026-12-03T20:14:56+00:00 UTC
- rank 0 environment: Python 3.12.16, Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.36, 4 logical CPU(s) visible to rank 0's container

## Time

| measure | seconds |
| --- | --- |
| end to end, measured on the host (docker exec + mpirun + all ranks) | 696.50 |
| mpirun job (launch, all ranks, gather, write) | 695.49 |
| rank 0 process, start to finish (run.json total_wall_s) | 679.9258 |
| rank 0 peak memory MB | 529.3 |

## Stages (rank 0 process)

| stage | backend | wall s | CPU s | peak RSS MB | images | img/s |
| --- | --- | --- | --- | --- | --- | --- |
| extract.train | serial | 556.5902 | 541.0704 | 529.3 | 326 | 0.587 |
| extract.train.write |  | 8.0701 | 3.6356 | 529.3 |  |  |
| extract.test | serial | 113.9645 | 109.9729 | 529.3 | 64 | 0.5645 |
| extract.test.write |  | 1.1452 | 0.245 | 529.3 |  |  |

## Containers (docker stats)

Samples from 01:44:41 to 01:56:19. CPU % is of one core (100 % = 1 CPU busy); 'mean busy' averages the samples above 1 %. Network and disk are the change during the run.

| container | samples | peak CPU % | mean busy CPU % | peak mem MiB | limit MiB | net RX MiB | net TX MiB | disk read MiB | disk write MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cricket-mpi-node1-1 | 207 | 104 | 96 | 503 | 1,200 | 0 | 0 | 362 | 0 |
| cricket-mpi-node2-1 | 207 | 0 | 0 | 7 | 700 | 0 | 0 | 0 | 0 |
| cricket-mpi-node3-1 | 207 | 0 | 0 | 7 | 700 | 0 | 0 | 0 | 0 |
| cricket-mpi-node4-1 | 207 | 0 | 0 | 12 | 700 | 0 | 0 | 0 | 0 |

