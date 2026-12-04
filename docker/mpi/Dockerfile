# One image for every "node" of the local MPI cluster (see docker/mpi/README.md).
# Build context = repo root; Dockerfile.dockerignore keeps the context tiny.
FROM python:3.12-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends \
        openmpi-bin libopenmpi-dev openssh-server openssh-client \
        build-essential libgl1 libglib2.0-0 procps iproute2 \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /run/sshd && ssh-keygen -A

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt mpi4py

# Non-root MPI user with a key shared by all containers (same image) -> passwordless SSH.
# Local lab use only: never push this image to a registry.
RUN useradd -m -s /bin/bash mpiuser
USER mpiuser
RUN mkdir -p ~/.ssh && ssh-keygen -q -t ed25519 -N "" -f ~/.ssh/id_ed25519 \
    && cp ~/.ssh/id_ed25519.pub ~/.ssh/authorized_keys \
    && printf 'Host *\n  StrictHostKeyChecking no\n  UserKnownHostsFile /dev/null\n  LogLevel ERROR\n' > ~/.ssh/config \
    && chmod 700 ~/.ssh && chmod 600 ~/.ssh/*
USER root

COPY docker/mpi/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

# vader single-copy needs ptrace, which containers block; one BLAS/OpenCV thread per rank
ENV OMPI_MCA_btl_vader_single_copy_mechanism=none \
    OMP_NUM_THREADS=1 \
    PYTHONUNBUFFERED=1
WORKDIR /work
ENTRYPOINT ["/entrypoint.sh"]
