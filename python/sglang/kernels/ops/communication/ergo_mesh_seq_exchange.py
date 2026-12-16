from __future__ import annotations

import contextlib
import ctypes
import logging
from dataclasses import dataclass

import torch

from sglang.kernels.jit.utils.hipcc import check_hip, hip_lib
from sglang.kernels.ops.communication.ergo_tp4_mesh_sp import (
    ErgoTp4MeshSequenceCollective,
)

WORLD_SIZE = 4
_EVENT_RING = 1024
logger = logging.getLogger(__name__)


def _masked_stream(device: torch.device, selected_cus: list[int]):
    device_index = (
        device.index if device.index is not None else torch.cuda.current_device()
    )
    num_cus = torch.cuda.get_device_properties(device_index).multi_processor_count
    words = (num_cus + 31) // 32
    mask = (ctypes.c_uint32 * words)()
    for cu in selected_cus:
        mask[cu // 32] |= 1 << (cu % 32)
    hip = hip_lib()
    hip.hipExtStreamCreateWithCUMask.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    hip.hipExtStreamCreateWithCUMask.restype = ctypes.c_int
    handle = ctypes.c_void_p()
    with torch.cuda.device(device_index):
        check_hip(
            hip.hipExtStreamCreateWithCUMask(ctypes.byref(handle), words, mask),
            "hipExtStreamCreateWithCUMask",
        )
    return torch.cuda.ExternalStream(handle.value, device=device)


@dataclass
class Pending:
    event: torch.cuda.Event
    result: torch.Tensor
    source: torch.Tensor


class ErgoMeshSeqExchange:
    """Run split Ergo sequence collectives on the TP4 32-CU mesh."""

    def __init__(self, group, max_tokens: int, hidden: int):
        if group.world_size != WORLD_SIZE:
            raise ValueError(f"the mesh sequence exchange runs on TP{WORLD_SIZE}")
        if max_tokens % WORLD_SIZE:
            raise ValueError("max_tokens must be a multiple of four")
        self.max_tokens = max_tokens
        self.hidden = hidden
        self.mesh = ErgoTp4MeshSequenceCollective(
            group.cpu_group,
            max_full_elems=max_tokens * hidden,
            workgroups=32,
        )
        device = torch.device("cuda", torch.cuda.current_device())
        num_cus = torch.cuda.get_device_properties(device).multi_processor_count
        comm_cus = {int(index * num_cus / 32) for index in range(32)}
        compute_cus = [cu for cu in range(num_cus) if cu not in comm_cus]
        self.stream = _masked_stream(device, sorted(comm_cus))
        self.compute_stream = _masked_stream(device, compute_cus)
        self.events = [
            (torch.cuda.Event(), torch.cuda.Event()) for _ in range(_EVENT_RING)
        ]
        self.event_index = 0
        self.compute_events = [
            (torch.cuda.Event(), torch.cuda.Event()) for _ in range(64)
        ]
        self.compute_event_index = 0
        if group.rank_in_group == 0:
            logger.info(
                "Ergo TP4 mesh micro-batch exchange: max_tokens=%d",
                max_tokens,
            )

    @contextlib.contextmanager
    def compute_region(self):
        caller = torch.cuda.current_stream()
        start, done = self.compute_events[self.compute_event_index]
        self.compute_event_index = (self.compute_event_index + 1) % len(
            self.compute_events
        )
        start.record(caller)
        self.compute_stream.wait_event(start)
        with torch.cuda.stream(self.compute_stream):
            yield
            done.record(self.compute_stream)
        caller.wait_event(done)

    def _events(self):
        events = self.events[self.event_index]
        self.event_index = (self.event_index + 1) % len(self.events)
        return events

    def _check_rows(self, rows: torch.Tensor, tokens: int) -> int:
        if tokens % WORLD_SIZE or tokens > self.max_tokens:
            raise ValueError(
                f"{tokens} rows: need a multiple of four up to {self.max_tokens}"
            )
        if rows.dtype != torch.bfloat16 or rows.shape[-1] != self.hidden:
            raise ValueError(
                f"need bf16 rows of {self.hidden}, got {rows.dtype} {tuple(rows.shape)}"
            )
        return tokens // WORLD_SIZE

    def _issue(self, source: torch.Tensor, result: torch.Tensor, operation):
        caller = torch.cuda.current_stream(source.device)
        ready, done = self._events()
        ready.record(caller)
        self.stream.wait_event(ready)
        with torch.cuda.stream(self.stream):
            operation()
            done.record(self.stream)
        source.record_stream(self.stream)
        result.record_stream(self.stream)
        return Pending(done, result, source)

    @staticmethod
    def _wait(pending: Pending) -> torch.Tensor:
        caller = torch.cuda.current_stream(pending.result.device)
        caller.wait_event(pending.event)
        pending.result.record_stream(caller)
        return pending.result

    def issue_reduce_scatter(self, partial: torch.Tensor) -> Pending:
        partial = partial.contiguous()
        rows = self._check_rows(partial, partial.shape[0])
        output = partial.new_empty((rows, self.hidden))
        return self._issue(
            partial,
            output,
            lambda: self.mesh.reduce_scatter(partial, output),
        )

    def wait_reduce_scatter_blocks(self, pending: Pending) -> torch.Tensor:
        return self._wait(pending)

    def wait_reduce_scatter(self, pending: Pending) -> torch.Tensor:
        return self._wait(pending)

    def build_sum(self, rows: int) -> None:
        _ = rows

    def gather_rows(self, rows: int) -> torch.Tensor:
        if rows * WORLD_SIZE > self.max_tokens:
            raise ValueError("all-gather rows exceed max_tokens")
        return torch.empty((rows, self.hidden), dtype=torch.bfloat16, device="cuda")

    def issue_all_gather(self, rows: torch.Tensor) -> Pending:
        local_rows = rows.contiguous()
        count = local_rows.shape[0]
        self._check_rows(local_rows, WORLD_SIZE * count)
        output = local_rows.new_empty((WORLD_SIZE * count, self.hidden))
        return self._issue(
            local_rows,
            output,
            lambda: self.mesh.all_gather(local_rows, output),
        )

    def wait_all_gather(self, pending: Pending) -> torch.Tensor:
        return self._wait(pending)
