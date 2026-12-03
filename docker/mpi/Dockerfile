# One image for every MPI "node" (container) of the Docker lab.
# Guide: runbook/09_mpi_docker_desktop.md. Build from the repository folder:
#   $env:COMPOSE_FILE = "docker/mpi/compose.yaml"; docker compose build
FROM python:3.13.5-slim-bookworm

LABEL org.opencontainers.image.title="cricket-mpi" \
      org.opencontainers.image.description="Cricket tile detector + Open MPI 4.1 + mpi4py, one image per MPI node (local lab only)"

ENV PYTHONUNBUFFERED=1

# Open MPI 4.1 (Debian 12), compilers for mpi4py and the C++ library, ssh for mpirun, network tools
RUN apt-get update && apt-get install -y --no-install-recommends \
        openmpi-bin libopenmpi-dev build-essential \
        openssh-server openssh-client \
        libglib2.0-0 iputils-ping iproute2 procps \
    && rm -rf /var/lib/apt/lists/*

# Open MPI settings for every MPI process, including the ones mpirun starts over ssh
# (ssh sessions do not see the container's ENV, so they go into Open MPI's system-wide file):
#   pml ob1 + btl self,vader,tcp : shared memory inside a container, TCP between containers
#   *_if_include                 : only the compose network (must match the subnet in compose.yaml)
#   single_copy_mechanism none   : vader's cross-process copy (CMA) is blocked in containers
#   binding none                 : a rank may run several OpenMP threads; the container's CPU set limits them
RUN printf '%s\n' \
      '# --- cricket-mpi lab (docker/mpi/Dockerfile) ---' \
      'pml = ob1' \
      'btl = self,vader,tcp' \
      'btl_tcp_if_include = 172.28.0.0/16' \
      'oob_tcp_if_include = 172.28.0.0/16' \
      'btl_vader_single_copy_mechanism = none' \
      'hwloc_base_binding_policy = none' \
    >> /etc/openmpi/openmpi-mca-params.conf

# User "mpi" with a passwordless ssh key that every container trusts (same image = same key).
# LOCAL LAB ONLY: never push this image to a registry; the key inside it opens every container built from it.
RUN useradd -m -s /bin/bash mpi && usermod -p '*' mpi \
 && mkdir -p /run/sshd /home/mpi/.ssh \
 && ssh-keygen -q -t ed25519 -N "" -f /home/mpi/.ssh/id_ed25519 \
 && cp /home/mpi/.ssh/id_ed25519.pub /home/mpi/.ssh/authorized_keys \
 && printf 'Host *\n  StrictHostKeyChecking no\n  UserKnownHostsFile /dev/null\n  LogLevel ERROR\n' > /home/mpi/.ssh/config \
 && chmod 700 /home/mpi/.ssh && chmod 600 /home/mpi/.ssh/* && chown -R mpi:mpi /home/mpi/.ssh \
 && sed -i 's/^session\s*required\s*pam_loginuid.so/session optional pam_loginuid.so/' /etc/pam.d/sshd \
 && ssh-keygen -A

# The exact package versions of the Windows environment; mpi4py is compiled against this Open MPI
WORKDIR /work/repo
COPY requirements-lock.txt .
RUN pip install --no-cache-dir --no-binary=mpi4py -r requirements-lock.txt

# The project: code, configs, annotations, manifest. The images come from the "raw" volume (guide step 3).
# sed: a Windows checkout may have turned LF into CRLF, which breaks shell scripts and the host file.
COPY . .
RUN sed -i 's/\r$//' cpp/build.sh docker/mpi/hostfile \
 && pip install --no-cache-dir --no-deps -e . \
 && bash cpp/build.sh \
 && mkdir -p data/raw data/processed artifacts results \
 && chown -R mpi:mpi /work/repo

# Each node runs only the ssh server; work starts with "docker compose exec -u mpi node1 ...".
CMD ["/usr/sbin/sshd", "-D", "-e"]
