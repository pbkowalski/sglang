from __future__ import annotations

import ctypes
import os

import torch
import torch.distributed as dist

from sglang.kernels.jit.utils.hipcc import (
    HipKernel,
    build_gfx950_module,
    check_hip,
    hip_lib,
)

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ergo_tp4_mesh_sp.hip")
_MAX_WORKGROUPS = 256
_WORLD_SIZE = 4
_kernels = None


class _IpcHandle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_ubyte * 64)]


class _Args(ctypes.Structure):
    _fields_ = [
        ("src", ctypes.c_void_p),
        ("out", ctypes.c_void_p),
        ("inbox", ctypes.c_void_p * _WORLD_SIZE),
        ("flags", ctypes.c_void_p * _WORLD_SIZE),
        ("rank", ctypes.c_int32),
        ("elems", ctypes.c_int32),
        ("seq", ctypes.c_uint32),
    ]


def _load_kernels():
    global _kernels
    if _kernels is None:
        module = build_gfx950_module(_SRC, "sglang_ergo_tp4_mesh_sp_")
        _kernels = (
            HipKernel(module, "mesh_reduce_scatter_bf16_tp4"),
            HipKernel(module, "mesh_all_gather_bf16_tp4"),
        )
    return _kernels


def _bind_hip():
    hip = hip_lib()
    void_ptr = ctypes.c_void_p
    for name, args in (
        ("hipMalloc", [ctypes.POINTER(void_ptr), ctypes.c_size_t]),
        ("hipFree", [void_ptr]),
        ("hipMemset", [void_ptr, ctypes.c_int, ctypes.c_size_t]),
        ("hipIpcGetMemHandle", [ctypes.POINTER(_IpcHandle), void_ptr]),
        ("hipIpcOpenMemHandle", [ctypes.POINTER(void_ptr), _IpcHandle, ctypes.c_uint]),
        ("hipIpcCloseMemHandle", [void_ptr]),
    ):
        fn = getattr(hip, name)
        fn.argtypes = args
        fn.restype = ctypes.c_int
    return hip


class ErgoTp4MeshSequenceCollective:
    """Experimental TP4 BF16 reduce-scatter and all-gather for Ergo row shards."""

    def __init__(self, cpu_group, max_full_elems: int, workgroups: int = 32):
        world_size = dist.get_world_size(cpu_group)
        if world_size != _WORLD_SIZE:
            raise ValueError(f"TP4 mesh needs world size 4, got {world_size}")
        if max_full_elems <= 0 or max_full_elems % (_WORLD_SIZE * 8):
            raise ValueError("max_full_elems must be positive and divisible by 32")
        if not 1 <= workgroups <= _MAX_WORKGROUPS:
            raise ValueError(f"workgroups must be between 1 and {_MAX_WORKGROUPS}")

        self.rank = dist.get_rank(cpu_group)
        self.cpu_group = cpu_group
        self.workgroups = workgroups
        self.max_full_elems = max_full_elems
        self.max_shard_elems = max_full_elems // _WORLD_SIZE
        self._hip = _bind_hip()
        self._reduce_scatter, self._all_gather = _load_kernels()
        self._rs_seq = 1
        self._ag_seq = 1
        self._closed = False

        self._rs_bytes = max_full_elems * torch.bfloat16.itemsize
        self._ag_bytes = self.max_shard_elems * torch.bfloat16.itemsize
        self._flag_bytes = (
            _MAX_WORKGROUPS * _WORLD_SIZE * ctypes.sizeof(ctypes.c_uint32)
        )
        total_bytes = self._rs_bytes + self._ag_bytes + 2 * self._flag_bytes

        base = ctypes.c_void_p()
        check_hip(self._hip.hipMalloc(ctypes.byref(base), total_bytes), "hipMalloc")
        check_hip(self._hip.hipMemset(base, 0, total_bytes), "hipMemset")
        self._base = base.value

        handle = _IpcHandle()
        check_hip(
            self._hip.hipIpcGetMemHandle(ctypes.byref(handle), base),
            "hipIpcGetMemHandle",
        )
        handles = [None] * _WORLD_SIZE
        dist.all_gather_object(handles, bytes(handle.reserved), group=cpu_group)
        self._bases = []
        self._peer_bases = []
        for peer, raw in enumerate(handles):
            if peer == self.rank:
                self._bases.append(self._base)
                continue
            peer_handle = _IpcHandle()
            ctypes.memmove(ctypes.byref(peer_handle), raw, ctypes.sizeof(peer_handle))
            peer_base = ctypes.c_void_p()
            check_hip(
                self._hip.hipIpcOpenMemHandle(ctypes.byref(peer_base), peer_handle, 1),
                f"hipIpcOpenMemHandle peer {peer}",
            )
            self._bases.append(peer_base.value)
            self._peer_bases.append(peer_base.value)
        torch.cuda.synchronize()

    def _pointers(self, offset: int):
        return (ctypes.c_void_p * _WORLD_SIZE)(*(base + offset for base in self._bases))

    def _next_seq(self, kind: str) -> int:
        attr = "_rs_seq" if kind == "rs" else "_ag_seq"
        seq = getattr(self, attr)
        if seq >= 0x7FFFFFFF:
            torch.cuda.synchronize()
            seq = 1
        setattr(self, attr, seq + 1)
        return seq

    @staticmethod
    def _check_tensor(tensor: torch.Tensor, name: str):
        if (
            tensor.dtype != torch.bfloat16
            or not tensor.is_cuda
            or not tensor.is_contiguous()
            or tensor.ndim != 2
        ):
            raise ValueError(f"{name} must be a contiguous CUDA BF16 matrix")

    def reduce_scatter(
        self, full_partial: torch.Tensor, output: torch.Tensor
    ) -> torch.Tensor:
        self._check_tensor(full_partial, "full_partial")
        self._check_tensor(output, "output")
        elems = full_partial.numel()
        if elems > self.max_full_elems or elems % (_WORLD_SIZE * 8):
            raise ValueError("unsupported reduce-scatter element count")
        if output.numel() * _WORLD_SIZE != elems:
            raise ValueError("reduce-scatter output has the wrong size")
        args = _Args(
            full_partial.data_ptr(),
            output.data_ptr(),
            self._pointers(0),
            self._pointers(self._rs_bytes + self._ag_bytes),
            self.rank,
            elems,
            self._next_seq("rs"),
        )
        self._reduce_scatter.launch(
            self.workgroups,
            args,
            torch.cuda.current_stream(full_partial.device).cuda_stream,
            block=512,
        )
        return output

    def all_gather(
        self, local_rows: torch.Tensor, output: torch.Tensor
    ) -> torch.Tensor:
        self._check_tensor(local_rows, "local_rows")
        self._check_tensor(output, "output")
        elems = local_rows.numel()
        if elems > self.max_shard_elems or elems % 8:
            raise ValueError("unsupported all-gather element count")
        if output.numel() != elems * _WORLD_SIZE:
            raise ValueError("all-gather output has the wrong size")
        args = _Args(
            local_rows.data_ptr(),
            output.data_ptr(),
            self._pointers(self._rs_bytes),
            self._pointers(self._rs_bytes + self._ag_bytes + self._flag_bytes),
            self.rank,
            elems,
            self._next_seq("ag"),
        )
        self._all_gather.launch(
            self.workgroups,
            args,
            torch.cuda.current_stream(local_rows.device).cuda_stream,
            block=512,
        )
        return output

    def close(self):
        if self._closed:
            return
        torch.cuda.synchronize()
        dist.barrier(group=self.cpu_group)
        for peer_base in self._peer_bases:
            check_hip(
                self._hip.hipIpcCloseMemHandle(ctypes.c_void_p(peer_base)),
                "hipIpcCloseMemHandle",
            )
        check_hip(self._hip.hipFree(ctypes.c_void_p(self._base)), "hipFree")
        self._closed = True
