"""Canonical native bias receipts for independent continual-adaptation audits."""
import hashlib
import math

import torch

DTYPES = {str(t): t for t in (torch.float16, torch.bfloat16, torch.float32, torch.float64)}


def raw(t):
    return t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()


def tensor_hash(t):
    return hashlib.sha256(raw(t)).hexdigest()


def encode_base(t):
    if str(t.dtype) not in DTYPES or t.ndim not in (1, 2) or not t.numel() or not torch.isfinite(t).all():
        raise ValueError("Invalid native bias")
    return dict(shape=list(t.shape), dtype=str(t.dtype), base=tensor_hash(t), base_hex=raw(t).hex())


def decode_base(record):
    dtype = DTYPES[record["dtype"]]
    shape = record["shape"]
    if len(shape) not in (1, 2) or any(type(d) is not int or d < 1 for d in shape):
        raise ValueError("Invalid bias shape")
    payload = bytes.fromhex(record["base_hex"])
    if len(payload) != math.prod(shape) * torch.empty((), dtype=dtype).element_size():
        raise ValueError("Incorrect bias byte count")
    if hashlib.sha256(payload).hexdigest() != record["base"]:
        raise ValueError("Native base hash mismatch")
    t = torch.frombuffer(bytearray(payload), dtype=dtype).clone().reshape(shape)
    if not torch.isfinite(t).all():
        raise ValueError("Nonfinite native bias")
    return t


def adapted_bias(base, offset):
    # Construct on CPU for identical byte-level arithmetic in run and audit.
    base = base.detach().cpu()
    work = torch.float64 if base.dtype == torch.float64 else torch.float32
    v = torch.as_tensor(offset, dtype=work, device="cpu")
    if v.shape != (base.shape[-1],) or not torch.isfinite(v).all():
        raise ValueError("Invalid bias offset")
    result = base.clone() if not torch.count_nonzero(v) else (base.to(work) + v).to(base.dtype)
    if not torch.isfinite(result).all():
        raise ValueError("Nonfinite adapted bias")
    return result.contiguous()


def verify_hashes(base, offsets, hashes):
    expected = [tensor_hash(adapted_bias(base, v)) for v in offsets]
    if expected != list(hashes):
        raise ValueError("Adapted bias receipt mismatch")
    return expected
