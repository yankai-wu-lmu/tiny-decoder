"""Environment self-check: MPS availability, memory ceiling, bf16 matmul speed.

Usage:
    .venv/bin/python check_env.py
"""

import platform
import time

import torch


def gb(n: float) -> str:
    return f"{n / 1e9:.2f} GB"


def main() -> None:
    print("=" * 56)
    print(f"python      : {platform.python_version()}")
    print(f"machine     : {platform.machine()} / {platform.system()} {platform.release()}")
    print(f"torch       : {torch.__version__}")
    print(f"mps built   : {torch.backends.mps.is_built()}")
    print(f"mps avail   : {torch.backends.mps.is_available()}")

    if not torch.backends.mps.is_available():
        print("!! MPS is not available -- check that PyTorch is the arm64 build")
        return

    dev = torch.device("mps")
    torch.mps.empty_cache()
    print(f"mps ceiling : {gb(torch.mps.recommended_max_memory())} (max recommended working set)")

    # bf16 smoke test: this is the precision the training actually uses
    a = torch.randn(2048, 2048, device=dev, dtype=torch.bfloat16)
    b = torch.randn(2048, 2048, device=dev, dtype=torch.bfloat16)
    for _ in range(3):
        _ = a @ b  # warmup
    torch.mps.synchronize()

    t0 = time.perf_counter()
    iters = 10
    for _ in range(iters):
        _ = a @ b
    torch.mps.synchronize()
    dt = (time.perf_counter() - t0) / iters
    tflops = 2 * 2048**3 / dt / 1e12

    print(f"bf16 matmul : {dt * 1e3:.2f} ms/call  ->  {tflops:.2f} TFLOPS")
    print(f"allocated   : {gb(torch.mps.driver_allocated_memory())}")
    print("=" * 56)
    print("Environment OK. Hint: plug in before long runs; use `caffeinate -i` to prevent sleep.")


if __name__ == "__main__":
    main()
