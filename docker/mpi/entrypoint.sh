#!/bin/sh
# Every node runs an SSH server so mpirun on node1 can start ranks on the others.
/usr/sbin/sshd
exec sleep infinity
