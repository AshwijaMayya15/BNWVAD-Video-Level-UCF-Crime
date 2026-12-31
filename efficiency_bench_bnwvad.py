"""
efficiency_bench_bnwvad.py

Same as efficiency_bench.py but for BN-WVAD's WSAD(input_size, flag, args)
constructor, which needs an args-like object (ratios, kernel_sizes must
match what the checkpoint was trained with -- they set layer dimensions).

Usage:
    python efficiency_bench_bnwvad.py \
        --model_path runs/bnwvad_headline/models/ --model_file ucf_trans_0.pkl \
        --seq_len 32 --gpu_name "A100-40GB" --out efficiency_report.json
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from models import WSAD


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", type=str, default="models/")
    p.add_argument("--model_file", type=str, required=True)
    p.add_argument("--seq_len", type=int, default=32)
    p.add_argument("--feat_dim", type=int, default=1024)
    p.add_argument("--n_warmup", type=int, default=20)
    p.add_argument("--n_iters", type=int, default=200)
    p.add_argument("--gpu_name", type=str, required=True)
    p.add_argument("--out", type=str, default="efficiency_report.json")
    # Must match training config exactly -- these set layer dimensions.
    p.add_argument("--ratios", type=int, nargs="+", default=[16, 32])
    p.add_argument("--kernel_sizes", type=int, nargs="+", default=[1, 1, 1])
    p.add_argument("--ratio_sample", type=float, default=0.2)
    p.add_argument("--ratio_batch", type=float, default=0.4)
    return p.parse_args()


def count_params(net):
    return sum(p.numel() for p in net.parameters()) / 1e6


def model_size_mb(ckpt_path):
    return os.path.getsize(ckpt_path) / (1024 ** 2)


def try_gflops(net, dummy_input):
    try:
        from torchinfo import summary
        s = summary(net, input_data=dummy_input, verbose=0)
        return s.total_mult_adds / 1e9, "torchinfo (mult-adds)"
    except Exception as e_torchinfo:
        try:
            from thop import profile
            macs, _ = profile(net, inputs=(dummy_input,), verbose=False)
            return macs / 1e9, "thop (mult-adds)"
        except Exception as e_thop:
            return None, f"unavailable (torchinfo: {e_torchinfo}; thop: {e_thop})"


def measure_latency(net, dummy_input, n_warmup, n_iters):
    net.eval()
    with torch.no_grad():
        for _ in range(n_warmup):
            net(dummy_input)
        torch.cuda.synchronize()

        times_ms = []
        for _ in range(n_iters):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            net(dummy_input)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            times_ms.append((t1 - t0) * 1000.0)
    times_ms = np.array(times_ms)
    return {"mean_ms": float(times_ms.mean()), "std_ms": float(times_ms.std()),
            "median_ms": float(np.median(times_ms)), "n_iters": n_iters}


def measure_peak_memory(net, dummy_input):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    net.eval()
    with torch.no_grad():
        net(dummy_input)
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / (1024 ** 2)


def main():
    args = parse_args()
    ckpt_path = os.path.join(args.model_path, args.model_file)

    net = WSAD(args.feat_dim, flag="Test", args=args).cuda()
    net.load_state_dict(torch.load(ckpt_path, map_location="cuda:0"))
    net.eval()

    dummy_input = torch.randn(1, args.seq_len, args.feat_dim).cuda()

    params_m = count_params(net)
    size_mb = model_size_mb(ckpt_path)
    gflops, gflops_source = try_gflops(net, dummy_input)

    peak_mem_mb = measure_peak_memory(net, dummy_input)
    latency = measure_latency(net, dummy_input, args.n_warmup, args.n_iters)
    fps = 1000.0 / latency["mean_ms"]

    report = {
        "gpu": args.gpu_name,
        "checkpoint": args.model_file,
        "seq_len": args.seq_len,
        "params_M": params_m,
        "gflops_mult_adds": gflops,
        "gflops_source": gflops_source,
        "model_size_MB": size_mb,
        "latency_ms_batch1": latency,
        "throughput_videos_per_sec": fps,
        "peak_gpu_memory_MB": peak_mem_mb,
    }

    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))
    print(f"\nSaved: {args.out}")


if __name__ == "__main__":
    main()