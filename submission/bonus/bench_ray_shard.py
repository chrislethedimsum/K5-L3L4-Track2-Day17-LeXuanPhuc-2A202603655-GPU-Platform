"""Bonus S2: Stage 5b parcel sharding with Ray local vs multiprocessing spawn."""
from __future__ import annotations

import os
import platform
import statistics
import sys
import time
from pathlib import Path

import ray

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lab.common import RESULTS, write_json
from lab.s2.distdata import parcels, run as mp_run
from lab.s2.shard import shard_key, shard_of
from lab.s2.workloads import w2_checksum


@ray.remote
def _ray_worker(rank: int, n: int, ids: list[str]):
    t0 = time.perf_counter()
    mine = [p for p in ids if shard_of(shard_key(p), n) == rank]
    for p in mine:
        w2_checksum(len(p), blocks=1)
    return rank, mine, time.perf_counter() - t0


def _run_ray_once(n: int = 4) -> dict:
    ids = parcels()
    t0 = time.perf_counter()
    ids_ref = ray.put(ids)
    got = ray.get([_ray_worker.remote(r, n, ids_ref) for r in range(n)])
    wall = time.perf_counter() - t0
    seen: dict[str, int] = {}
    for _, mine, _ in got:
        for p in mine:
            seen[p] = seen.get(p, 0) + 1
    counts = {str(r): len(m) for r, m, _ in got}
    secs = {str(r): s for r, _, s in got}
    return {
        "n": n,
        "total": len(ids),
        "processed_once": sum(1 for v in seen.values() if v == 1),
        "duplicates": sum(1 for v in seen.values() if v > 1),
        "missing": len(ids) - len(seen),
        "per_worker": counts,
        "per_worker_s": secs,
        "wall_s": wall,
        "imbalance": max(counts.values()) / max(1, (len(ids) / n)),
    }


def main() -> None:
    n = 4
    mp_runs = [mp_run(n) for _ in range(3)]
    mp_walls = [r["wall_s"] for r in mp_runs]

    t_init0 = time.perf_counter()
    ray.init(num_cpus=n, include_dashboard=False, logging_level="ERROR")
    ray_init_s = time.perf_counter() - t_init0

    ray_cold = _run_ray_once(n)
    ray_cold_total_s = ray_init_s + ray_cold["wall_s"]
    ray_warm_runs = [_run_ray_once(n) for _ in range(3)]
    ray_warm_walls = [r["wall_s"] for r in ray_warm_runs]
    ray.shutdown()

    out = {
        "ray_version": ray.__version__,
        "os": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "multiprocessing_spawn": {
            "runs_wall_s": mp_walls,
            "median_wall_s": statistics.median(mp_walls),
            "sample": mp_runs[0],
        },
        "ray_local": {
            "init_s": ray_init_s,
            "cold_first_task_wall_s": ray_cold["wall_s"],
            "cold_total_s": ray_cold_total_s,
            "warm_runs_wall_s": ray_warm_walls,
            "warm_median_wall_s": statistics.median(ray_warm_walls),
            "sample": ray_warm_runs[0],
        },
    }
    write_json(RESULTS / "bonus" / "ray_shard.json", out)
    print(f"mp (spawn) median wall: {out['multiprocessing_spawn']['median_wall_s']:.3f}s")
    print(
        f"ray init={ray_init_s:.3f}s  cold_total={ray_cold_total_s:.3f}s  "
        f"warm_median={out['ray_local']['warm_median_wall_s']:.3f}s  "
        f"imbalance={ray_warm_runs[0]['imbalance']:.2f}x  "
        f"processed_once={ray_warm_runs[0]['processed_once']}"
    )


if __name__ == "__main__":
    main()
