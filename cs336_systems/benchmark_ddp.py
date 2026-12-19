"""Benchmark DDP training steps: time per step and time spent communicating gradients.

One process per GPU (NCCL). The global batch is split evenly across ranks, so the work per step
matches single-GPU training on the full batch. Implementations:
    naive    one blocking all-reduce per parameter after backward  (NaiveDDP)
    flat     one blocking all-reduce over all gradients flattened  (NaiveDDPFlat)
    overlap  async per-parameter all-reduce launched during backward (DDPIndividualParameters)

For naive/flat, communication happens entirely inside finish_gradient_synchronization, so we time
that call directly. For overlap, most communication is hidden inside backward and can't be timed
separately; "comm_ms" is then only the leftover wait after backward (the part NOT hidden).

Example (on the GPU box, 1 node x 2 GPUs, xl):
    uv run python -m cs336_systems.benchmark_ddp --impl naive --out-jsonl results/ddp.jsonl
    uv run python -m cs336_systems.benchmark_ddp --impl flat  --out-jsonl results/ddp.jsonl
    uv run python -m cs336_systems.benchmark_ddp --impl overlap --out-jsonl results/ddp.jsonl

Profiling with Nsight Systems (few iterations keep the trace small):
    uv run nsys profile -t cuda,nvtx,osrt -o results/ddp_naive \
        python -m cs336_systems.benchmark_ddp --impl naive --nvtx --num-warmups 2 --num-iters 3
"""

import argparse
import json
import os
import statistics
import timeit

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from cs336_basics.optimizer import AdamW
from cs336_systems.benchmark import MODEL_SPECS
from cs336_basics.model import BasicsTransformerLM
from cs336_systems.ddp import DDPIndividualParameters, NaiveDDP, NaiveDDPFlat
from cs336_systems.utils import nvtx_range

IMPLS = {"naive": NaiveDDP, "flat": NaiveDDPFlat, "overlap": DDPIndividualParameters}


def setup(rank, world_size, backend, port):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(port)
    if backend == "nccl":
        torch.cuda.set_device(rank)
    dist.init_process_group(backend, rank=rank, world_size=world_size)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def worker(rank, world_size, backend, args, queue):
    setup(rank, world_size, backend, args.port)
    device = torch.device(f"cuda:{rank}" if backend == "nccl" else "cpu")

    # Same seed everywhere is not required (DDP broadcasts rank 0's weights), but keeps init cheap
    # to reason about. Data is seeded per rank so each rank gets a different shard.
    torch.manual_seed(0)
    spec = MODEL_SPECS[args.model_size]
    model = BasicsTransformerLM(vocab_size=args.vocab_size, context_length=args.context_length,
                                d_model=spec["d_model"], num_layers=spec["num_layers"],
                                num_heads=spec["num_heads"], d_ff=spec["d_ff"],
                                rope_theta=10_000.0).to(device)
    ddp_model = IMPLS[args.impl](model)
    optimizer = AdamW(ddp_model.parameters())

    assert args.global_batch_size % world_size == 0, "global batch must split evenly across ranks"
    local_bs = args.global_batch_size // world_size
    g = torch.Generator(device=device).manual_seed(1000 + rank)
    x = torch.randint(0, args.vocab_size, (local_bs, args.context_length), device=device, generator=g)
    y = torch.randint(0, args.vocab_size, (local_bs, args.context_length), device=device, generator=g)

    def step():
        """One training step. Returns (step_ms, comm_ms) measured on this rank."""
        sync(device)
        t0 = timeit.default_timer()

        optimizer.zero_grad(set_to_none=True)
        with nvtx_range("forward", args.nvtx):
            logits = ddp_model(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        with nvtx_range("backward", args.nvtx):
            loss.backward()
        # For naive/flat nothing is in flight here, so this sync only waits for backward kernels.
        # For overlap, synchronize() would also wait for the in-flight all-reduces and fold them
        # into "backward", so we skip it and let finish_gradient_synchronization do the waiting.
        if args.impl != "overlap":
            sync(device)
        t1 = timeit.default_timer()

        with nvtx_range("finish_gradient_synchronization", args.nvtx):
            ddp_model.finish_gradient_synchronization()
            sync(device)
        t2 = timeit.default_timer()

        with nvtx_range("optimizer", args.nvtx):
            optimizer.step()
            sync(device)
        t3 = timeit.default_timer()
        return (t3 - t0) * 1e3, (t2 - t1) * 1e3

    with nvtx_range("warmup", args.nvtx):
        for _ in range(args.num_warmups):
            step()

    step_times, comm_times = [], []
    for _ in range(args.num_iters):
        dist.barrier()  # start every step together, so one late rank doesn't look like comm time
        with nvtx_range("step", args.nvtx):
            s, c = step()
        step_times.append(s)
        comm_times.append(c)

    # A step is only done when the slowest rank is done: report the max of the per-rank means.
    means = torch.tensor([statistics.mean(step_times), statistics.mean(comm_times)], device=device)
    dist.all_reduce(means, op=dist.ReduceOp.MAX)
    if rank == 0:
        step_ms, comm_ms = means.tolist()
        queue.put(dict(
            impl=args.impl, backend=backend, world_size=world_size, model_size=args.model_size,
            global_batch_size=args.global_batch_size, context_length=args.context_length,
            step_ms=step_ms, comm_ms=comm_ms, comm_frac=comm_ms / step_ms,
            step_std_ms_rank0=statistics.stdev(step_times) if len(step_times) > 1 else 0.0,
            num_warmups=args.num_warmups, num_iters=args.num_iters,
        ))

    dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--impl", choices=list(IMPLS), required=True)
    p.add_argument("--world-size", type=int, default=2)
    p.add_argument("--model-size", choices=list(MODEL_SPECS), default="xl")
    p.add_argument("--global-batch-size", type=int, default=4)
    p.add_argument("--context-length", type=int, default=512)
    p.add_argument("--vocab-size", type=int, default=10_000)
    p.add_argument("--backend", choices=["nccl", "gloo"], default=None,
                   help="default: nccl if CUDA is available, else gloo (CPU, only for checking it runs)")
    p.add_argument("--num-warmups", type=int, default=5)
    p.add_argument("--num-iters", type=int, default=10)
    p.add_argument("--port", type=int, default=29510)
    p.add_argument("--out-jsonl", type=str, default=None)
    # Label forward/backward/sync/optimizer with NVTX ranges, for viewing the trace in Nsight Systems
    p.add_argument("--nvtx", action="store_true")
    args = p.parse_args()

    backend = args.backend or ("nccl" if torch.cuda.is_available() else "gloo")
    if backend == "nccl" and args.world_size > torch.cuda.device_count():
        raise SystemExit(f"world_size={args.world_size} but only {torch.cuda.device_count()} GPUs")

    queue = mp.get_context("spawn").SimpleQueue()
    mp.spawn(worker, nprocs=args.world_size, join=True, args=(args.world_size, backend, args, queue))
    row = queue.get()

    label = "comm wait after backward" if args.impl == "overlap" else "comm"
    print(f"[{row['impl']}, backend={backend}, n={row['world_size']}, {row['model_size']}, "
          f"B={row['global_batch_size']}, S={row['context_length']}]")
    print(f"step: {row['step_ms']:.1f} ms | {label}: {row['comm_ms']:.1f} ms "
          f"({100 * row['comm_frac']:.1f}% of step)")
    if args.out_jsonl:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_jsonl)), exist_ok=True)
        with open(args.out_jsonl, "a") as f:
            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
