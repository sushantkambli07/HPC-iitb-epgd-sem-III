#!/bin/bash
# Run INSIDE node1 as mpiuser:
#   docker compose exec -u mpiuser node1 bash docker/mpi/run_experiments.sh
# Same program, same number of ranks, different placement:
#   ranks in ONE container  -> shared-memory transport (vader)
#   ranks across containers -> TCP over the Docker network
# The difference in t_gather / t_total is the measured cost of distributed memory.
set -euo pipefail
cd /work
N=${N:-64}                        # images; N=326 for the full training set
OUT=results/mpi_docker
mkdir -p "$OUT"
MCA="--mca btl self,vader,tcp --mca btl_tcp_if_include eth0 --mca oob_tcp_if_include eth0"

run () {
  local label=$1; shift
  echo "===== $label"
  mpirun $MCA "$@" python3 tools/mpi/mpi_extract.py --limit "$N" --out "$OUT/$label"
}

mpirun $MCA --hostfile docker/mpi/hostfile -np 4 --map-by node hostname   # sanity: 4 different nodes

run p1_1node   -np 1 --host node1:1
run p2_1node   -np 2 --host node1:2
run p2_2nodes  -np 2 --host node1:1,node2:1
run p4_2nodes  -np 4 --host node1:2,node2:2
run p4_4nodes  -np 4 --host node1:1,node2:1,node3:1,node4:1
run p8_4nodes  -np 8 --hostfile docker/mpi/hostfile --map-by node

echo "JSON timings in $OUT/<label>/mpi_extract_p*.json"
