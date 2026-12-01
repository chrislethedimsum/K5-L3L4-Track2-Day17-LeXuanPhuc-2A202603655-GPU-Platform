"""Bonus S2: PyTorch gloo all-reduce on CPU vs ring formula 2*(N-1)/N * S / B."""
from __future__ import annotations

import os
import platform
import socket
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lab.common import RESULTS, write_json


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _worker(rank: int, world_size: int, port: int, sizes_mb: list[int], warmup: int, iters: int, q) -> None:
    if platform.system() == "Darwin" and "GLOO_SOCKET_IFNAME" not in os.environ:
        os.environ["GLOO_SOCKET_IFNAME"] = "lo0"
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    rows = {}
    try:
        for s_mb in sizes_mb:
            numel = (s_mb * 1024 * 1024) // 4
            buf = torch.empty(numel, dtype=torch.float32)
            for _ in range(warmup):
                buf.fill_(float(rank + 1))
                dist.all_reduce(buf, op=dist.ReduceOp.SUM)
            expected = float(world_size * (world_size + 1) // 2)
            if abs(float(buf[0]) - expected) > 1e-3:
                raise RuntimeError(f"all_reduce mismatch: got {float(buf[0])}, expected {expected}")

            times_s = []
            for _ in range(iters):
                buf.fill_(float(rank + 1))
                dist.barrier()
                t0 = time.perf_counter()
                dist.all_reduce(buf, op=dist.ReduceOp.SUM)
                dist.barrier()
                times_s.append(time.perf_counter() - t0)

            if rank == 0:
                times_s.sort()
                med_s = statistics.median(times_s)
                p95_s = times_s[int(0.95 * (len(times_s) - 1))]
                ring_factor = 2.0 * (world_size - 1) / world_size
                b_eff_mb_s = (ring_factor * s_mb) / med_s
                rows[s_mb] = {
                    "world_size": world_size,
                    "size_mb": s_mb,
                    "numel": numel,
                    "median_ms": med_s * 1000.0,
                    "p95_ms": p95_s * 1000.0,
                    "ring_factor": ring_factor,
                    "effective_ring_bw_mb_s": b_eff_mb_s,
                }
    finally:
        dist.destroy_process_group()

    if rank == 0:
        q.put(rows)


def main() -> None:
    world_sizes = [2, 3, 4]
    sizes_mb = [4, 16, 64]
    warmup, iters = 5, 20
    ctx = mp.get_context("spawn")
    all_rows = []
    for n in world_sizes:
        port = _free_port()
        q = ctx.Queue()
        mp.spawn(_worker, args=(n, port, sizes_mb, warmup, iters, q), nprocs=n, join=True)
        res = q.get()
        for s_mb in sizes_mb:
            all_rows.append(res[s_mb])

    # Calibrate reference link bandwidth B_ref from largest payload at N=2
    ref = next(r for r in all_rows if r["world_size"] == 2 and r["size_mb"] == 64)
    b_ref = ref["effective_ring_bw_mb_s"]
    for r in all_rows:
        pred_ms = (r["ring_factor"] * r["size_mb"] / b_ref) * 1000.0
        r["ring_pred_ms"] = pred_ms
        r["ratio_measured_vs_pred"] = r["median_ms"] / pred_ms

    out = {
        "torch": torch.__version__,
        "gloo_available": dist.is_gloo_available(),
        "os": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "b_ref_mb_s": b_ref,
        "b_ref_source": "world_size=2, size_mb=64",
        "rows": all_rows,
    }
    write_json(RESULTS / "bonus" / "gloo_allreduce.json", out)
    print(f"Calibrated B_ref = {b_ref:.1f} MB/s (from N=2, S=64 MB)")
    for r in all_rows:
        print(
            f"N={r['world_size']}  S={r['size_mb']:2d} MB  "
            f"measured={r['median_ms']:6.2f} ms  ring_pred={r['ring_pred_ms']:6.2f} ms  "
            f"ratio={r['ratio_measured_vs_pred']:.2f}x  B_eff={r['effective_ring_bw_mb_s']:7.1f} MB/s"
        )


if __name__ == "__main__":
    main()
