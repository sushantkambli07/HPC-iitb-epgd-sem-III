/* Hello world for the Docker MPI cluster (C version).
 *
 * Build and run inside node1 (the binary sits on the shared /work mount, so every node sees it):
 *   docker compose exec -u mpiuser node1 mpicc -O2 -o docker/mpi/hello_mpi docker/mpi/hello_mpi.c
 *   docker compose exec -u mpiuser node1 \
 *       mpirun --hostfile docker/mpi/hostfile -np 4 --map-by node docker/mpi/hello_mpi
 */
#include <mpi.h>
#include <stdio.h>

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);

    int rank, size, len;
    char host[MPI_MAX_PROCESSOR_NAME];
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Get_processor_name(host, &len);       /* container name: node1, node2, ... */

    printf("Hello from rank %d of %d on %s\n", rank, size, host);
    fflush(stdout);

    /* rank 0 broadcasts a number; every rank adds its rank; rank 0 receives the sum */
    int value = (rank == 0) ? 100 : 0;
    MPI_Bcast(&value, 1, MPI_INT, 0, MPI_COMM_WORLD);

    int mine = value + rank, total = 0;
    MPI_Reduce(&mine, &total, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);

    if (rank == 0)
        printf("\nbroadcast value %d reached all ranks; reduce sum = %d (expected %d)\n",
               value, total, size * value + size * (size - 1) / 2);

    MPI_Finalize();
    return 0;
}
