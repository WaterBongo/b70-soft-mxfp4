"""Opt-in B70 capacity smoke. Keeps 14 full pinned layers live at the same time."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import random
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mxfp4_offload import Engine, pack_host_bank
from verifier import m2_moe_verifier as v

E, H, I, LAYERS = 256, 4096, 1536, 14
SEED = 450191


def expert(layer, index):
    rng = np.random.default_rng(SEED + E*layer + index)

    def matrix(n, k):
        return (torch.from_numpy(rng.integers(256, size=(n, k//2), dtype=np.uint8)),
                torch.from_numpy(rng.integers(116, 121, (n, k//32), dtype=np.uint8)))

    return matrix(2*I, H), matrix(H, I)


def build(layer):
    return pack_host_bank((expert(layer, j) for j in range(E)), E, H, I)


@torch.no_grad()
def main():
    if not __debug__:
        raise RuntimeError("enable checks")
    available = int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0])*1024
    if available < 80 * 2**30:
        raise RuntimeError("insufficient available memory for the 14-layer test")
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    torch.xpu.init()
    capacity = torch.xpu.get_device_properties(0).total_memory
    print("available host bytes", available, "XPU capacity bytes", capacity)
    with ThreadPoolExecutor(max_workers=4) as executor:
        hosts = []
        for layer, bank in enumerate(executor.map(build, range(LAYERS))):
            assert bank.is_pinned() and bank.is_contiguous()
            hosts.append(bank)
            print("pinned layer", layer, "bytes", bank.nbytes, flush=True)
    size = sum(host.nbytes for host in hosts)
    assert size > capacity
    before = torch.xpu.memory_allocated()
    engines = [Engine(host, H, I) for host in hosts]
    allocated = torch.xpu.memory_allocated() - before
    assert 0 < allocated <= LAYERS * (24*hosts[0].size(1) + 2**20)
    print("total pinned bytes", size, "XPU arena bytes", allocated)
    errors = []
    for layer, engine in enumerate(engines):
        ids = rng.sample(range(E), 8)
        # Regenerate raw bytes only for the selected experts, independently
        # of the packed host bank. The reference never sees packed bytes.
        selected = [expert(layer, j) for j in ids]
        raw = [(torch.stack([pair[k][0] for pair in selected]).to(v.DEVICE),
                torch.stack([pair[k][1] for pair in selected]).to(v.DEVICE), None)
               for k in range(2)]
        for step in range(2):
            x = torch.randn((1, H), device=v.DEVICE, dtype=torch.bfloat16)
            c = torch.randn((1, 8), device=v.DEVICE).softmax(-1)
            perm = list(range(8))
            rng.shuffle(perm)
            live = torch.tensor([[ids[j] for j in perm]], device=v.DEVICE)
            y = engine(x, live, c)
            assert engine.misses == (0 if step else 8)
            _, _, d = v.oracle(x.expand(8, H), raw, [1]*8)
            expected = (d[perm] * c.T).sum(0, keepdim=True)
            errors.append(v.check(y, expected, f"layer {layer} step {step}"))
        print("verified cold and warm layer", layer, "max rel_l2", max(errors[-2:]))
    print("PASS outputs", len(errors), "max rel_l2", max(errors),
          "peak XPU allocator bytes including reference", torch.xpu.max_memory_allocated())


if __name__ == "__main__":
    main()
