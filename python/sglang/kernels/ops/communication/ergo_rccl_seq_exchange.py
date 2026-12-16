from __future__ import annotations

import contextlib
import ctypes
import logging
from dataclasses import dataclass

import torch

from sglang.kernels.jit.utils.hipcc import check_hip, hip_lib

WORLD_SIZE = 4
_EVENT_RING = 1024
logger = logging.getLogger(__name__)
_ordered_events = {}
_ordering_enabled = False


@contextlib.contextmanager
def rccl_ordered(device: torch.device):
    if not _ordering_enabled:
        yield
        return
    index = device.index if device.index is not None else torch.cuda.current_device()
    state = _ordered_events.get(index)
    if state is None:
        with torch.cuda.device(index):
            state = _ordered_events[index] = {
                "events": [torch.cuda.Event() for _ in range(_EVENT_RING)],
                "index": 0,
                "last": None,
                "stream": None,
            }
    stream = torch.cuda.current_stream(device)
    if state["last"] is not None and state["stream"] != stream.cuda_stream:
        stream.wait_event(state["last"])
    try:
        yield
    finally:
        event = state["events"][state["index"]]
        state["index"] = (state["index"] + 1) % len(state["events"])
        event.record(stream)
        state["last"] = event
        state["stream"] = stream.cuda_stream


@dataclass
class Pending:
    event: torch.cuda.Event
    result: torch.Tensor
    source: torch.Tensor


def _masked_stream(device: torch.device, requested_cus: int) -> torch.cuda.Stream:
    if requested_cus <= 0 or torch.version.hip is None:
        return torch.cuda.Stream(device=device, priority=-1)
    device_index = (
        device.index if device.index is not None else torch.cuda.current_device()
    )
    num_cus = torch.cuda.get_device_properties(device_index).multi_processor_count
    requested_cus = min(requested_cus, num_cus)
    selected = {int(index * num_cus / requested_cus) for index in range(requested_cus)}
    words = (num_cus + 31) // 32
    mask = (ctypes.c_uint32 * words)()
    for cu in selected:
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


class ErgoRCCLSeqExchange:
    """Run split Ergo sequence collectives on one CU-limited RCCL stream."""

    def __init__(
        self,
        group,
        max_tokens: int,
        hidden: int,
        comm_cus: int = 32,
    ):
        global _ordering_enabled
        if group.world_size != WORLD_SIZE:
            raise ValueError(f"the RCCL sequence exchange runs on TP{WORLD_SIZE}")
        if max_tokens % WORLD_SIZE:
            raise ValueError("max_tokens must be a multiple of four")
        self.group = group
        _ordering_enabled = True
        self.max_tokens = max_tokens
        self.hidden = hidden
        device = torch.device("cuda", torch.cuda.current_device())
        self.stream = _masked_stream(device, comm_cus)
        self.events = [
            (torch.cuda.Event(), torch.cuda.Event()) for _ in range(_EVENT_RING)
        ]
        self.event_index = 0
        if group.rank_in_group == 0:
            logger.info(
                "Ergo RCCL micro-batch exchange: max_tokens=%d, comm_cus=%d",
                max_tokens,
                comm_cus,
            )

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
            lambda: self.group.reduce_scatter_tensor(output, partial),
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
            lambda: self.group.all_gather_into_tensor(output, local_rows),
        )

    def wait_all_gather(self, pending: Pending) -> torch.Tensor:
        return self._wait(pending)
