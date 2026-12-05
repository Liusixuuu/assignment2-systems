"""Benchmark all-reduce in the single-node, multi-process setup.

Sweeps float32 tensor sizes (1MB .. 1GB) and number of processes (2, 4, 6). Each process owns one
GPU and uses the NCCL backend. Without GPUs it falls back to Gloo on CPU, which is only useful
for checking that the script runs, not for the deliverable numbers.

Example (on the GPU box):
    uv run python -m cs336_systems.benchmark_allreduce \
        --out-md results/allreduce.md --out-jsonl results/allreduce.jsonl --plot results/allreduce.png
"""

import argparse
import json
import os
import statistics
import timeit

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

SIZES_MB = [1, 10, 100, 1024]  # 1MB, 10MB, 100MB, 1GB (MB = 2**20 bytes)
WORLD_SIZES = [2, 4, 6]
BYTES_PER_FLOAT32 = 4


def setup(rank, world_size, backend, port):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(port)
    if backend == "nccl":
        # One GPU per process. Must be set before any CUDA work so NCCL binds to the right device.
        torch.cuda.set_device(rank)
    dist.init_process_group(backend, rank=rank, world_size=world_size)


def sync(device):
    # NCCL collectives are launched asynchronously on a CUDA stream; wait for them to finish
    # so the timer measures the communication itself, not just the launch.
    if device.type == "cuda":
        torch.cuda.synchronize()


def worker(rank, world_size, backend, port, sizes_mb, num_warmups, num_iters, queue):
    setup(rank, world_size, backend, port)
    device = torch.device(f"cuda:{rank}" if backend == "nccl" else "cpu")

    for size_mb in sizes_mb:
        numel = size_mb * 2**20 // BYTES_PER_FLOAT32
        data = torch.rand(numel, dtype=torch.float32, device=device)

        # Warmup: the first collectives set up NCCL communicators and buffers, which is slow
        # and not what we want to measure.
        for _ in range(num_warmups):
            dist.all_reduce(data, async_op=False)
        sync(device)

        times_ms = []
        for _ in range(num_iters):
            # Line all ranks up first, so one rank arriving late doesn't show up as
            # communication time on the others.
            dist.barrier()
            sync(device)
            t0 = timeit.default_timer()
            dist.all_reduce(data, async_op=False)
            sync(device)
            times_ms.append((timeit.default_timer() - t0) * 1e3)

        # Each rank measured its own view of the collective. Gather every rank's mean to rank 0;
        # the collective is only done when the slowest rank is done, so report the max as well.
        rank_mean = torch.tensor([statistics.mean(times_ms)], device=device)
        all_means = [torch.zeros_like(rank_mean) for _ in range(world_size)]
        dist.all_gather(all_means, rank_mean)

        if rank == 0:
            means = [t.item() for t in all_means]
            slowest_ms = max(means)
            size_bytes = numel * BYTES_PER_FLOAT32
            # Bus bandwidth (as reported by nccl-tests): a ring all-reduce moves 2*(n-1)/n of the
            # data over each link, so this normalizes away the world size and is comparable to
            # the hardware link bandwidth.
            busbw_gbps = size_bytes * 2 * (world_size - 1) / world_size / (slowest_ms / 1e3) / 1e9
            queue.put(dict(
                backend=backend, world_size=world_size, size_mb=size_mb,
                mean_ms=statistics.mean(means), max_rank_mean_ms=slowest_ms,
                std_ms_rank0=statistics.stdev(times_ms) if len(times_ms) > 1 else 0.0,
                busbw_GBps=busbw_gbps,
            ))

        del data
        if device.type == "cuda":
            torch.cuda.empty_cache()

    dist.destroy_process_group()


def write_md(rows, path):
    cols = ["world_size", "size_mb", "mean_ms", "max_rank_mean_ms", "std_ms_rank0", "busbw_GBps"]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        f.write(f"#### All-reduce latency (float32, backend={rows[0]['backend']})\n\n")
        f.write("| " + " | ".join(cols) + " |\n")
        f.write("|" + "|".join("---" for _ in cols) + "|\n")
        for r in rows:
            f.write("| " + " | ".join(f"{r[c]:.3f}" if isinstance(r[c], float) else str(r[c]) for c in cols) + " |\n")


def plot(rows, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Fixed color per world size (categorical slots 1-3), so a series keeps its color across runs.
    colors = {2: "#2a78d6", 4: "#eb6834", 6: "#1baf7a"}
    fig, (ax_lat, ax_bw) = plt.subplots(1, 2, figsize=(11, 4))
    for ws in sorted({r["world_size"] for r in rows}):
        rs = sorted((r for r in rows if r["world_size"] == ws), key=lambda r: r["size_mb"])
        x = [r["size_mb"] for r in rs]
        kw = dict(color=colors.get(ws), linewidth=2, marker="o", markersize=6, label=f"{ws} processes")
        ax_lat.plot(x, [r["max_rank_mean_ms"] for r in rs], **kw)
        ax_bw.plot(x, [r["busbw_GBps"] for r in rs], **kw)

    ax_lat.set(xscale="log", yscale="log", xlabel="tensor size (MB)", ylabel="latency (ms)",
               title="All-reduce latency")
    ax_bw.set(xscale="log", xlabel="tensor size (MB)", ylabel="bus bandwidth (GB/s)",
              title="All-reduce bus bandwidth")
    for ax in (ax_lat, ax_bw):
        ax.set_xticks(SIZES_MB, [f"{s}" for s in SIZES_MB])
        ax.grid(True, which="major", color="#e0e0e0", linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, dpi=150)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--world-sizes", type=int, nargs="+", default=WORLD_SIZES)
    p.add_argument("--sizes-mb", type=int, nargs="+", default=SIZES_MB)
    p.add_argument("--backend", choices=["nccl", "gloo"], default=None,
                   help="default: nccl if CUDA is available, else gloo (CPU)")
    p.add_argument("--num-warmups", type=int, default=5)
    p.add_argument("--num-iters", type=int, default=20)
    p.add_argument("--port", type=int, default=29500)
    p.add_argument("--out-jsonl", type=str, default=None)
    p.add_argument("--out-md", type=str, default=None)
    p.add_argument("--plot", type=str, default=None)
    args = p.parse_args()

    backend = args.backend or ("nccl" if torch.cuda.is_available() else "gloo")
    num_gpus = torch.cuda.device_count()
    print(f"[backend={backend}, gpus={num_gpus}] world_sizes={args.world_sizes} sizes_mb={args.sizes_mb}")

    # mp.spawn starts processes with the "spawn" method; the queue must come from the same context.
    queue = mp.get_context("spawn").SimpleQueue()
    rows = []
    for i, world_size in enumerate(args.world_sizes):
        if backend == "nccl" and world_size > num_gpus:
            print(f"skip world_size={world_size}: only {num_gpus} GPUs")
            continue
        # A fresh port per run, so a socket still closing from the previous run can't collide.
        mp.spawn(worker, nprocs=world_size, join=True,
                 args=(world_size, backend, args.port + i, args.sizes_mb, args.num_warmups, args.num_iters, queue))
        while not queue.empty():
            row = queue.get()
            rows.append(row)
            print(f"n={row['world_size']} size={row['size_mb']:>5} MB: {row['max_rank_mean_ms']:.3f} ms "
                  f"(busbw {row['busbw_GBps']:.1f} GB/s)")
            if args.out_jsonl:
                os.makedirs(os.path.dirname(os.path.abspath(args.out_jsonl)), exist_ok=True)
                with open(args.out_jsonl, "a") as f:
                    f.write(json.dumps(row) + "\n")

    if rows and args.out_md:
        write_md(rows, args.out_md)
    if rows and args.plot:
        plot(rows, args.plot)


if __name__ == "__main__":
    main()
