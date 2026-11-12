"""Benchmark FlashAttention-2 (Triton) against regular PyTorch attention with triton.testing.do_bench.

Always batch size 1 and causal masking. Sweeps seq_len x d_model x dtype and reports forward,
backward, and end-to-end (forward + backward) latency for each implementation.

Example (on the GPU box):
    uv run python -m cs336_systems.benchmark_flash --out-md results/flash_benchmark.md
"""

import argparse
import itertools
import json
import os

import torch
import triton
from cs336_basics.model import scaled_dot_product_attention
from cs336_systems.flash_attention_triton import FlashAttentionTriton

SEQ_LENS = [2**i for i in range(7, 17)]  # 128 .. 65536
D_MODELS = [16, 32, 64, 128]
DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32}
IMPLS = ["triton", "pytorch"]
PHASES = ["fwd", "bwd", "fwd_bwd"]


def make_attn(impl, seq_len, device):
    """Returns a function (q, k, v) -> out with causal masking."""
    if impl == "triton":
        return lambda q, k, v: FlashAttentionTriton.apply(q, k, v, True)
    # Regular attention materializes the full (seq_len, seq_len) score matrix. Build the boolean
    # causal mask once here so its construction isn't part of the timed region.
    mask = torch.ones(seq_len, seq_len, dtype=torch.bool, device=device).tril()
    return lambda q, k, v: scaled_dot_product_attention(q, k, v, mask)


def guarded(fn):
    """Run one measurement; turn failures into a short status string instead of aborting the sweep."""
    try:
        return fn(), "ok"
    except torch.OutOfMemoryError:
        return None, "OOM"
    except NotImplementedError:
        return None, "not implemented"
    except Exception as e:  # e.g. Triton OutOfResources (tile too large for shared memory)
        print(f"    {type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}")
        return None, type(e).__name__


def benchmark_config(impl, seq_len, d_model, dtype, device, args):
    row = dict(impl=impl, seq_len=seq_len, d_model=d_model, dtype=str(dtype).removeprefix("torch."))

    attn, status = guarded(lambda: make_attn(impl, seq_len, device))
    if attn is None:
        row.update({f"{p}_ms": None for p in PHASES}, **{f"{p}_status": status for p in PHASES})
        return row

    # Inputs are generated once, before any timing. Batch size is always 1.
    shape = (1, seq_len, d_model)
    q, k, v = (torch.randn(shape, device=device, dtype=dtype, requires_grad=True) for _ in range(3))
    dO = torch.randn(shape, device=device, dtype=dtype)

    bench = lambda fn: triton.testing.do_bench(  # noqa: E731
        fn, warmup=args.warmup_ms, rep=args.rep_ms, grad_to_none=[q, k, v]
    )

    # Forward only. no_grad isn't used: we want the same forward that training would run,
    # including saving tensors for backward.
    row["fwd_ms"], row["fwd_status"] = guarded(lambda: bench(lambda: attn(q, k, v)))

    # Backward only: run forward once outside the timed region, then replay backward on the same
    # graph. retain_graph=True keeps the saved tensors alive so backward can run repeatedly.
    def bwd_only():
        out = attn(q, k, v)
        return bench(lambda: out.backward(dO, retain_graph=True))

    row["bwd_ms"], row["bwd_status"] = guarded(bwd_only)

    # End to end: forward + backward together, as in a training step.
    row["fwd_bwd_ms"], row["fwd_bwd_status"] = guarded(lambda: bench(lambda: attn(q, k, v).backward(dO)))

    return row


def cell(row):
    """Format one (impl, phase) cell: latency in ms, or the failure status."""
    return lambda p: f"{row[f'{p}_ms']:.3f}" if row[f"{p}_ms"] is not None else row[f"{p}_status"]


def write_md(rows, path):
    # Pivot: one line per (dtype, d_model, seq_len), with triton and pytorch side by side.
    by_key = {}
    for r in rows:
        by_key.setdefault((r["dtype"], r["d_model"], r["seq_len"]), {})[r["impl"]] = r

    cols = ["dtype", "d_model", "seq_len"] + [f"{impl} {p} (ms)" for impl in IMPLS for p in PHASES]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        f.write("#### FlashAttention-2 (Triton) vs PyTorch attention, batch=1, causal\n\n")
        f.write("| " + " | ".join(cols) + " |\n")
        f.write("|" + "|".join("---" for _ in cols) + "|\n")
        for (dtype, d, s), impls in by_key.items():
            cells = [dtype, str(d), str(s)]
            for impl in IMPLS:
                cells += [cell(impls[impl])(p) if impl in impls else "-" for p in PHASES]
            f.write("| " + " | ".join(cells) + " |\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--impls", choices=IMPLS, nargs="+", default=IMPLS)
    p.add_argument("--seq-lens", type=int, nargs="+", default=SEQ_LENS)
    p.add_argument("--d-models", type=int, nargs="+", default=D_MODELS)
    p.add_argument("--dtypes", choices=list(DTYPES), nargs="+", default=list(DTYPES))
    # do_bench picks the number of repetitions to fill these time budgets (in ms).
    p.add_argument("--warmup-ms", type=int, default=25)
    p.add_argument("--rep-ms", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-jsonl", type=str, default=None)
    p.add_argument("--out-md", type=str, default=None)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    print(f"[device={torch.cuda.get_device_name()}] impls={args.impls} batch=1 causal=True")

    rows = []
    for dtype_name, d_model, seq_len, impl in itertools.product(args.dtypes, args.d_models, args.seq_lens, args.impls):
        row = benchmark_config(impl, seq_len, d_model, DTYPES[dtype_name], device, args)
        rows.append(row)
        print(f"{impl:<8} {dtype_name:<5} d={d_model:<4} S={seq_len:<6}: "
              + ", ".join(f"{p}={cell(row)(p)}" for p in PHASES))

        if args.out_jsonl:
            os.makedirs(os.path.dirname(os.path.abspath(args.out_jsonl)), exist_ok=True)
            with open(args.out_jsonl, "a") as f:
                f.write(json.dumps(row) + "\n")

        # Free this config's tensors (incl. pytorch's S x S mask/scores) before the next one.
        torch.cuda.empty_cache()

    if args.out_md:
        write_md(rows, args.out_md)


if __name__ == "__main__":
    main()
