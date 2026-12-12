import os
import time
import copy
import statistics
import importlib.util
import torch

from pathlib import Path
ROOT = str(Path(__file__).resolve().parents[2])

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

original = load(
    "original",
    ROOT + "/benchmarks/shared_cnn/original_cnn_agent.py",
)
optimized = load(
    "optimized",
    ROOT + "/agent_code/agents/agent_action_input.py",
)

def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()

def test(device, batch, actions, mask, threads):
    torch.set_num_threads(threads)
    torch.manual_seed(42)

    if device == "cuda":
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False

    ref = original.Pooled(
        128, 3, 8, 24, 1, mask
    ).to(device)

    opt = optimized.Pooled(
        128, 3, 8, 24, 1, mask
    ).to(device)

    opt.load_state_dict(ref.state_dict())

    x1 = torch.randn(
        batch, 3, 128, 128,
        device=device, requires_grad=True
    )
    a1 = torch.randn(
        batch, actions, 8,
        device=device, requires_grad=True
    )

    x2 = x1.detach().clone().requires_grad_(True)
    a2 = a1.detach().clone().requires_grad_(True)

    def baseline(x, a):
        expanded = x.unsqueeze(1).expand(
            batch, actions, 3, 128, 128
        ).reshape(batch * actions, 3, 128, 128)

        return ref(
            expanded,
            a.reshape(batch * actions, 8)
        )

    def fast(x, a):
        return opt.forward_actions(x, a)

    y1, p1 = baseline(x1, a1)
    y2, p2 = fast(x2, a2)

    torch.testing.assert_close(
        y1, y2, rtol=1e-3, atol=1e-5
    )
    torch.testing.assert_close(
        p1, p2, rtol=1e-3, atol=1e-5
    )

    (y1.square().mean() + p1.square().mean()).backward()
    (y2.square().mean() + p2.square().mean()).backward()

    torch.testing.assert_close(
        x1.grad, x2.grad, rtol=1e-3, atol=1e-5
    )
    torch.testing.assert_close(
        a1.grad, a2.grad, rtol=1e-3, atol=1e-5
    )

    for p, q in zip(ref.parameters(), opt.parameters()):
        torch.testing.assert_close(
            p.grad, q.grad, rtol=1e-3, atol=1e-5
        )

    print(
        f"CORRECTNESS PASS: device={device} "
        f"batch={batch} actions={actions} mask={mask}",
        flush=True
    )

    def measure(fn, x, a):
        times = []

        with torch.no_grad():
            for _ in range(3):
                fn(x, a)

            sync(device)

            for _ in range(5):
                start = time.perf_counter()
                fn(x, a)
                sync(device)
                times.append(time.perf_counter() - start)

        return statistics.median(times)

    ref_time = measure(baseline, x1.detach(), a1.detach())
    opt_time = measure(fast, x2.detach(), a2.detach())

    print(
        f"BENCHMARK {device} batch={batch} "
        f"actions={actions} mask={mask} "
        f"original={ref_time*1000:.3f}ms "
        f"optimized={opt_time*1000:.3f}ms "
        f"speedup={ref_time/opt_time:.3f}x",
        flush=True
    )

    return ref_time / opt_time

print("========== CPU TESTS ==========", flush=True)

for mask in [0, 1, 2, 4, 6, 8]:
    test("cpu", 2, 6, mask, 4)

for actions in [6, 18]:
    for batch in [1, 4]:
        test("cpu", batch, actions, 2, 18)

if torch.cuda.is_available():
    print("========== CUDA TESTS ==========", flush=True)

    for mask in [0, 1, 2, 4, 6, 8]:
        test("cuda", 1, 6, mask, 4)

    for actions in [6, 18]:
        for batch in [1, 4, 8]:
            test("cuda", batch, actions, 2, 4)

print("ALL TESTS PASSED", flush=True)
