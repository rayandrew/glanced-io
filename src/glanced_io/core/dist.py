"""MPI ranks and the PyTorch process group.

MPI is imported on first use, because data loader workers must never start it.
"""

import os
import socket
from collections.abc import Callable
from functools import cache
from typing import TYPE_CHECKING, TypeVar

if TYPE_CHECKING:
    import torch

T = TypeVar("T")


@cache
def world():
    from mpi4py import MPI

    return MPI.COMM_WORLD


@cache
def node():
    from mpi4py import MPI

    return world().Split_type(MPI.COMM_TYPE_SHARED)


def rank() -> int:
    return world().Get_rank()


def size() -> int:
    return world().Get_size()


def ranks_per_node() -> int:
    return node().Get_size()


def num_nodes() -> int:
    return size() // ranks_per_node()


def devices(kind: str) -> list["torch.device"]:
    """Return the device of each rank on this node, also when the launcher shows a rank only one GPU."""
    import torch

    count = torch.cuda.device_count() if kind == "cuda" else 1
    return [torch.device(kind, index % count) for index in range(ranks_per_node())]


def device(kind: str) -> "torch.device":
    return devices(kind)[node().Get_rank()]


def once_per_node(load: Callable[[], T]) -> T:
    """Call ``load`` on one rank of each node and send the result to the others."""
    return node().bcast(load() if node().Get_rank() == 0 else None)


def init_process_group(kind: str, hostname_suffix: str = "") -> None:
    import torch.distributed

    if rank() == 0:
        with socket.socket() as probe:
            probe.bind(("", 0))
            host = socket.gethostname().removesuffix(hostname_suffix) + hostname_suffix
            address = (host, probe.getsockname()[1])
    else:
        address = None
    host, port = world().bcast(address)
    os.environ |= {"MASTER_ADDR": host, "MASTER_PORT": str(port)}
    if kind == "cuda":
        torch.cuda.set_device(device(kind))
    torch.distributed.init_process_group(
        backend="nccl" if kind == "cuda" else "gloo", world_size=size(), rank=rank()
    )
