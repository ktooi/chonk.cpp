#!/usr/bin/env python3
"""Probe a 64 MiB prefix of a regular GGUF on Linux x86-64.

CPU by default. With --cuda, use idle visible CUDA ordinals. Each child creates
its own context, registers the same read-only pages and verifies three transfers.
A pass does not establish full-model pin capacity or graph performance.
"""
import argparse
import ctypes as C
import stat
import mmap
import multiprocessing as mp
import os
import re
import sys
from contextlib import ExitStack
from threading import BrokenBarrierError

SIZE = 64 * 1024**2
PTR, NUM, SIZE_T = C.c_void_p, C.c_int, C.c_size_t
libc = C.CDLL(None, use_errno=True)
libc.mmap.argtypes = [PTR, SIZE_T, NUM, NUM, NUM, C.c_long]
libc.mmap.restype = PTR
libc.munmap.argtypes = [PTR, SIZE_T]


def pss_kib(address):
    inside = False
    with open("/proc/self/smaps") as f:
        for line in f:
            m = re.match(r'^([0-9a-f]+)-([0-9a-f]+) ', line)
            if m:
                inside = int(m[1], 16) <= address < int(m[2], 16)
            elif inside and line.startswith("Pss:"):
                return int(line.split()[1])
    raise RuntimeError("smaps Pss unavailable")


def register(stack, index, addr):
    # CUDA Driver API 12.8. cuInit runs only in a new worker, never in the parent.
    lib = C.CDLL("libcuda.so.1")

    def call(name, *args):
        rc = getattr(lib, name)(*args)
        if rc:
            label = C.c_char_p()
            lib.cuGetErrorName(rc, C.byref(label))
            raise RuntimeError(f"{name}: {rc} {label.value!r}")

    call("cuInit", 0)
    dev, ctx = NUM(), PTR()
    call("cuDeviceGet", C.byref(dev), index)
    attrs = {}
    for name, key in (("register", 99), ("read_only", 113), ("same_addr_capable", 91)):
        value = NUM()
        call("cuDeviceGetAttribute", C.byref(value), key, dev)
        attrs[name] = value.value
    print(f"GPU {index} {attrs}", flush=True)
    call("cuCtxCreate_v2", C.byref(ctx), 8, dev)  # CU_CTX_MAP_HOST
    stack.callback(call, "cuCtxDestroy_v2", ctx)
    flags = 1 | 2 | 8  # PORTABLE | DEVICEMAP | READ_ONLY
    call("cuMemHostRegister_v2", PTR(addr), SIZE_T(SIZE), flags)
    stack.callback(call, "cuMemHostUnregister", PTR(addr))
    alias = C.c_uint64()
    call("cuMemHostGetDevicePointer_v2", C.byref(alias), PTR(addr), 0)
    if alias.value != addr:
        raise RuntimeError("device pointer differs from host address")
    # Match chonk's cache fill criteria at both ends of the weight range.
    for endpoint in (addr, addr + SIZE - 1):
        kind = NUM()
        call("cuPointerGetAttribute", C.byref(kind), 2, C.c_uint64(endpoint))
        call("cuPointerGetAttribute", C.byref(alias), 3, C.c_uint64(endpoint))
        if kind.value != 1 or alias.value != endpoint:  # CU_MEMORYTYPE_HOST
            raise RuntimeError("mapped host range is not fully visible at its host address")
    buf = C.c_uint64()
    call("cuMemAlloc_v2", C.byref(buf), SIZE_T(4096))
    stack.callback(call, "cuMemFree_v2", buf)
    sample = C.create_string_buffer(4096)
    for n in (0, 31, 63):
        call("cuMemcpyHtoD_v2", buf, PTR(addr + (n << 20)), SIZE_T(4096))
        call("cuMemcpyDtoH_v2", sample, buf, SIZE_T(4096))
        if sample.raw != C.string_at(addr + (n << 20), 4096):
            raise RuntimeError("CUDA copy mismatch")


def worker(slot, device, fd, gate, results):
    try:
        with ExitStack() as stack:
            addr = libc.mmap(None, SIZE, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
            if addr == PTR(-1).value:
                raise OSError(C.get_errno(), "mmap")
            stack.callback(libc.munmap, PTR(addr), SIZE)
            os.close(fd)
            data = (C.c_ubyte * SIZE).from_address(addr)
            sum(data[i] for i in range(0, SIZE, mmap.PAGESIZE))  # fault in every page
            if device is not None:
                register(stack, device, addr)
            gate.wait(90)
            results[slot] = pss_kib(addr)
            gate.wait(90)
    except BrokenBarrierError:
        sys.exit(2)
    except Exception as exc:
        print(f"worker {slot}: {exc}", file=sys.stderr, flush=True)
        gate.abort()
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gguf", type=argparse.FileType("rb"))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--cuda", type=int, nargs="+", help="one visible CUDA ordinal per worker")
    group.add_argument("--workers", type=int, default=2, help="CPU worker count (default 2)")
    args = parser.parse_args()
    if args.cuda and any(x < 0 for x in args.cuda):
        parser.error("CUDA ordinals must be nonnegative")
    count = len(args.cuda) if args.cuda else args.workers
    if not 1 <= count <= 32:
        parser.error("expected 1 to 32 workers")
    devices = args.cuda or [None] * count
    ctx = mp.get_context("fork")
    gate, results = ctx.Barrier(count), ctx.RawArray("q", count)
    procs = []
    try:
        with args.gguf as f:
            st = os.fstat(f.fileno())
            if not stat.S_ISREG(st.st_mode) or st.st_size < SIZE or f.read(4) != b"GGUF":
                parser.error("expected a regular GGUF of at least 64 MiB")
            for slot, device in enumerate(devices):
                proc = ctx.Process(target=worker, args=(slot, device, f.fileno(), gate, results))
                proc.start()
                procs.append(proc)
        for proc in procs:
            proc.join(120)
            if proc.exitcode != 0:
                return 1
        print(f"Mapped MiB per worker: {SIZE >> 20}, combined PSS MiB: {sum(results) / 1024:.2f}")
        return 0
    finally:
        for proc in procs:
            if proc.is_alive():
                proc.kill()
            proc.join()


if __name__ == "__main__":
    sys.exit(main())
