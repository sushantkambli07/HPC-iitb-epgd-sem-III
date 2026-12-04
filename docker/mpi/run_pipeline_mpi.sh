#!/bin/bash
# Run the project's own pipeline with the extract stage distributed over the Docker nodes (E6a).
# Rank 0 (node1) lists the images, gathers the features, writes them and runs any later stages.
#
#   docker compose exec -u mpiuser node1 bash docker/mpi/run_pipeline_mpi.sh
#   docker compose exec -u mpiuser -e NP=4 -e SUBSET=32 node1 bash docker/mpi/run_pipeline_mpi.sh
#   docker compose exec -u mpiuser -e SUBSET=all node1 bash docker/mpi/run_pipeline_mpi.sh \
#       -o storage.dtype=float32 -o features.storage=npz      # all images on an 8 GB laptop
#   docker compose exec -u mpiuser -e STAGES=extract,label,train,predict node1 bash docker/mpi/run_pipeline_mpi.sh
#
# Outputs go to results/mpi_docker/ (features, runs, artifacts), never over the main results;
# OUT=<folder> sends them elsewhere.
# Extra arguments are passed to cricket-detector, e.g. -o features.backend=cpp (hybrid MPI x OpenMP).
# SERIAL=1 runs the plain serial pipeline on node1 (the baseline for speedup).
# PROFILE=1 runs every rank under cProfile (results/mpi_docker/profiles/rank<r>.prof);
# for timings run without it. docker/mpi/profile_run.ps1 wraps all of this (host side).
set -euo pipefail
cd /work
NP=${NP:-4}                 # MPI ranks (one per node with --map-by node)
SUBSET=${SUBSET:-16}        # train images (and test images); SUBSET=all = all 326 + 64
STAGES=${STAGES:-extract}   # run-all stages; extract is the distributed one
PROFILE=${PROFILE:-0}       # 1 = cProfile on every rank
SERIAL=${SERIAL:-0}         # 1 = serial baseline: normal pipeline on node1, no MPI at all
TRAIN_IMAGES=${TRAIN_IMAGES:-}  # training-image folder, relative to the repo; empty = data/raw/train
OUT=${OUT:-results/mpi_docker}  # output folder, relative to the repo (the presenter's live demo uses results/mpi_live)

ENTRY=(python3 -m cricket_detector)
rm -rf "$OUT/profiles"            # profiles always belong to the latest run only
if [ "$PROFILE" = "1" ]; then ENTRY=(python3 tools/mpi/profile_rank.py); fi

SUB=()
if [ "$SUBSET" != "all" ]; then SUB=(-o "data.train_subset=$SUBSET" -o "data.test_subset=$SUBSET"); fi

# MCA flags on the command line reach every rank (env set in the image does not cross SSH).
MCA=(--mca btl self,vader,tcp --mca btl_tcp_if_include eth0 --mca oob_tcp_if_include eth0
     --mca btl_vader_single_copy_mechanism none)

mkdir -p "$OUT"
# one thread per process everywhere (BLAS and OpenCV), so ranks never compete with hidden helper
# threads; applied to the serial baseline too, so the comparison stays fair
COMMON=(-o "paths.processed=$OUT/processed" -o "paths.artifacts=$OUT/artifacts"
        -o "paths.results=$OUT" -o runtime.final_report=false -o features.opencv_threads=0)
if [ -n "$TRAIN_IMAGES" ]; then
  TRAIN_IMAGES=${TRAIN_IMAGES%/}; TRAIN_IMAGES=${TRAIN_IMAGES#./}
  COMMON+=(-o "paths.train_images=$TRAIN_IMAGES")
  # The augmented set has its own labels (rebuilt from data/annotations) and its own test split.
  # Without these two, the pipeline writes augmented.csv into data/annotations, next to the
  # originals it derives from, and every later run fails with "Image ... is annotated twice".
  if [ "$TRAIN_IMAGES" = "data/raw/augmented/train" ]; then
    COMMON+=(-o "paths.annotations=data/raw/augmented/annotations"
             -o "paths.test_images=data/raw/augmented/test")
  fi
fi
THREADS=(OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1)
T0=$(date +%s.%N)
set -x
if [ "$SERIAL" = "1" ]; then
  # serial baseline: same container (1 CPU), same images, same code, one process, no MPI
  env "${THREADS[@]}" PYTHONPATH=/work/src PROFILE_DIR="$OUT/profiles" \
    "${ENTRY[@]}" run-all --stages "$STAGES" "${SUB[@]}" "${COMMON[@]}" "$@"
else
  mpirun "${MCA[@]}" --hostfile docker/mpi/hostfile -np "$NP" --map-by node \
    -x PYTHONPATH=/work/src -x OMP_NUM_THREADS=1 -x OPENBLAS_NUM_THREADS=1 -x MKL_NUM_THREADS=1 \
    -x PROFILE_DIR="$OUT/profiles" \
    "${ENTRY[@]}" run-all --stages "$STAGES" \
        -o features.distributed=mpi "${SUB[@]}" "${COMMON[@]}" "$@"
fi
set +x
T1=$(date +%s.%N)
# end-to-end time of the whole MPI job (launch + all ranks + gather + write), for the summary
python3 -c "import sys; print(f'{float(sys.argv[2]) - float(sys.argv[1]):.2f}')" "$T0" "$T1" > "$OUT/last_mpirun_wall_s.txt"
echo "mpirun wall time: $(cat "$OUT/last_mpirun_wall_s.txt") s"
