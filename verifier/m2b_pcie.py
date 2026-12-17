"""Independent host-to-XPU payload bandwidth and PCIe topology measurement."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verifier.mxfp4_verifier import L2_FLUSH_BYTES

CARD = Path("/sys/class/drm/card0/device")
WARMUP, REPEAT = 8, 30
SUSTAINED = 256 * 1024**2


def topology():
    # On a multi-bridge GPU the internal endpoint and physical host link
    # can report different negotiated speeds even during a sustained copy.
    endpoint = CARD.resolve(strict=True)
    result = []
    for path in (endpoint, *endpoint.parents):
        if not (path / "current_link_speed").is_file():
            continue
        props = {key: (path / key).read_text().strip() for key in (
            "vendor", "device", "class", "current_link_speed", "current_link_width",
            "max_link_speed", "max_link_width",
        )}
        result.append(dict(bdf=path.name, **props))
    if not result or result[0]["bdf"] != endpoint.name:
        raise RuntimeError("Missing DRM endpoint link state")
    return result


def active_links(host, device):
    # Keep sysfs reads entirely out of the timing loop. An incomplete event
    # after each sample confirms the queued transfer burst had not finished.
    samples = []
    for _ in range(3):
        for _ in range(8):
            device.copy_(host, non_blocking=True)
        done = torch.xpu.Event()
        done.record()
        links = topology()
        pending = not done.query()
        torch.xpu.synchronize()
        samples.append(dict(copy_pending=pending, links=links))
    if not any(r["copy_pending"] for r in samples):
        raise RuntimeError("No PCIe link sample overlapped the H2D burst")
    return samples


def measure(label, size, pinned, flush, rng):
    src = torch.empty(size, dtype=torch.uint8, pin_memory=pinned, device="cpu")
    dst = torch.empty(size, dtype=torch.uint8, device="xpu")
    if src.is_pinned() != pinned or dst.nbytes != size:
        raise RuntimeError("Unexpected buffer allocation")
    host = src.numpy()

    def refresh():
        host[:] = rng.integers(0, 256, size=size, dtype=np.uint8)

    refresh()
    for _ in range(WARMUP):
        dst.copy_(src, non_blocking=True)
    torch.xpu.synchronize()
    links = active_links(src, dst) if pinned and size == SUSTAINED else None

    times = []
    for _ in range(REPEAT):
        # Change every payload before eviction. Only copy and wait are timed.
        refresh()
        flush.zero_()
        torch.xpu.synchronize()
        start = time.perf_counter_ns()
        dst.copy_(src, non_blocking=True)
        torch.xpu.synchronize()
        times.append(time.perf_counter_ns() - start)
        # Independent blocking readback checks every byte of each timed DMA.
        if not np.array_equal(dst.cpu().numpy(), host):
            raise RuntimeError(f"H2D payload mismatch for {label}, trial {len(times)}")

    # Same upper median and synchronization boundaries as the M1 timer.
    ns = sorted(times)[len(times) // 2]
    row = dict(label=label, pinned=pinned, bytes=size, us=ns / 1000,
               gbps=size / ns, verified_copies=len(times), samples_ns=times)
    print(f"{label} pinned={pinned} {size} bytes {ns/1000:.3f} us {size/ns:.3f} GB/s",
          flush=True)
    return row, links


def main(args):
    report = dict(sysfs=str(CARD), endpoint=str(CARD.resolve(strict=True)),
                  driver=(CARD / "driver").resolve(strict=True).name,
                  before=topology(), warmup=WARMUP, repeat=REPEAT,
                  flush_bytes=L2_FLUSH_BYTES, direction="H2D", seed=args.seed, results=[])
    torch.xpu.set_device(0)
    report.update(xpu=torch.xpu.get_device_name(0), torch_version=torch.__version__)
    rng = np.random.default_rng(args.seed)
    flush = torch.empty(L2_FLUSH_BYTES, device="xpu", dtype=torch.uint8)
    sizes = []
    for name, hidden, inter in [("small", 2048, 512), ("large", 4096, 1536)]:
        # Three matrices per expert, each 32 weights occupy 16+1 bytes.
        expert = 3 * hidden * inter // 32 * 17
        sizes.extend([(name + "_expert", expert), (name + "_top8", expert * 8)])
    sizes.append(("sustained", SUSTAINED))
    for pinned in ([True, False] if args.pageable else [True]):
        for label, size in sizes:
            row, links = measure(label, size, pinned, flush, rng)
            report["results"].append(row)
            if links:
                report["active"] = links
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--pageable", action="store_true", help="also test unpinned host buffers")
    parser.add_argument("--seed", type=int, default=20261217)
    main(parser.parse_args())
