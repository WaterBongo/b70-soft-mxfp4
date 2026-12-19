"""Build a profiling-only replica. Never instrument the production extension."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def instrument(filename, source):
    def scope(name, stmt, size=0):
        return f'{{ xray::Scope trace{{"{name}", size_t({size})}}; {stmt} }}'

    def wrap(pattern, name, size=0):
        nonlocal source
        source, n = re.subn(pattern, lambda m: scope(name, m[0], size), source)
        if not n:
            raise ValueError(f"missing scope {name} in {filename}")

    def weight(w):
        return f"size_t({w}.n) * {w}.k * ({w}.scale ? 1025 : 2048) / 1024"

    if filename == "engine":
        wrap(r"q\.memcpy\(choices\.data\(\),[^;]+;", "router_readback")
        wrap(
            r"(?:a8\(q, reduced, xq, rows \* h\);\s*fp8_linear\(q, xq,|linear\(q, reduced,) l\.w1,[^;]+;[^{}]*?linear\(q, sg, l\.w2,[^;]+;",
            "shared_moe",
            " + ".join(weight("l.w" + i) for i in "123"),
        )
        wrap(r"routed\(q,[^;]+;", "routed_moe", "entries.size() * h * inter * 51 / 32")
        wrap(r"head\(q,[^;]+;", "lm_head", "size_t(vocab) * h * 2")
        wrap(r"bank->ready_warm\(\);", "wait_warm")
        if "bank->ready_prefix" in source:
            wrap(r"bank->ready_prefix\([^;]+;", "wait_warm")
        wrap(r"bank->ready_cold\(\);", "wait_cold")
        wrap(r"q\.memcpy\(out\.mutable_data\(\),[^;]+;", "result_readback")
        if "greedy_token(" in source:
            wrap(r"q\.memcpy\(&token,[^;]+;", "argmax_readback")
        source = source.replace(
            "auto plan = bank->begin(",
            'auto plan = [&]() { xray::Scope trace{"plan", 0}; return bank->begin(',
        )
        source = re.sub(r"(return bank->begin\([^;]+;)", r"\1 }();", source)
        source = source.replace(
            "auto &l = layers[i];",
            'auto &l = layers[i]; xray::Scope layer_span{"layer", size_t(i)};',
        )
    elif filename == "attn":
        for op in ("wq_a", "wq_b", "wkv", "wo_a", "wo_b"):
            wrap(
                r"(?:fp8_)?linear\(q, [^,]+, w\." + op + ", [^;]+;",
                op,
                weight("w." + op),
            )
    elif filename == "store":
        wrap(r"(?<!\.)ring\.read\(batch\);", "expert_read", "batch.size()")
        wrap(r"p\.ring\.read\(batch\);", "engram_read", "batch.size()")
        segmented = "const size_t bytes = stride / segments" in source
        width = "bytes" if segmented else "stride"
        wrap(r"pack\.run\([^;]+;", "pack", f"part.size() * {width}")
        wrap(r"copy\.wait\(\);", "bcs_wait")
        wrap(r"copy\.put\([^;]+;", "bcs_put", width)
    elif filename == "direct":
        source, n = re.subn(
            r"int sent = enter\(count, 0\);",
            'int sent; { xray::Scope trace{"io_submit", count}; '
            "sent = enter(count, 0); }",
            source,
        )
        if not n:
            raise ValueError("io_uring submission marker unavailable")
    return '#include "dsv41_profile.hpp"\n' + source


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, default=ROOT)
    ap.add_argument("--build", type=Path, required=True)
    ap.add_argument("--pti", type=Path, default=Path("/opt/intel/oneapi/pti/1.2"))
    ap.add_argument("--device", default="bmg_g31")
    args = ap.parse_args()
    dest = args.build.resolve()
    orig = args.source.resolve()
    if dest == orig or not dest.is_relative_to(ROOT / "build"):
        raise ValueError("use a separate directory under build/")
    dest.mkdir(parents=True, exist_ok=False)
    out = dest / "mxfp4_infer/dsv41"
    out.mkdir(parents=True)
    paths = [
        *(orig / "csrc").glob("dsv41*"),
        orig / "csrc/dpas.hpp",
        *(orig / "mxfp4_infer/dsv41").glob("*.py"),
        orig / "mxfp4_infer/__init__.py",
    ]
    hashes = {}
    for f in paths:
        if f.stem.startswith("dsv41_profile"):
            continue
        hashes[str(f.relative_to(orig))] = hashlib.sha256(f.read_bytes()).hexdigest()
        target = dest / f.relative_to(orig)
        target.parent.mkdir(exist_ok=True, parents=True)
        unit = f.stem.removeprefix("dsv41_")
        if f.name in (
            "dsv41_attn.cpp",
            "dsv41_store.cpp",
            "dsv41_engine.cpp",
            "dsv41_direct.hpp",
        ):
            target.write_text(instrument(unit, f.read_text()))
        else:
            shutil.copyfile(f, target)
    for f in (ROOT / "csrc").glob("dsv41_profile.*"):
        shutil.copyfile(f, dest / "csrc" / f.name)
    (dest / "source.json").write_text(json.dumps(hashes, indent=2))
    env = dict(os.environ, XRAY_PTI=str(args.pti), XRAY_DEVICE=args.device)
    subprocess.run(
        [
            "bash",
            "-e",
            "-c",
            r"""
flags=(-std=c++20 -O3 -ffp-contract=off -fPIC -fsycl -fsycl-targets=spir64_gen)
includes=($(python -m pybind11 --includes))
pids=()
for unit in linear blocks moe attn store engine; do
    extra=()
    case "$unit" in blocks|moe|attn) extra=(-fno-fast-math -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt);; esac
    icpx "${flags[@]}" "${includes[@]}" "${extra[@]}" -c csrc/dsv41_$unit.cpp -o "$unit.o" &
    pids+=("$!")
done
g++ -std=c++20 -O3 -fPIC -ffp-contract=off -fopenmp -march=native -c csrc/dsv41_cpu.cc -o cpu.o
g++ -std=c++20 -O2 -fPIC -shared -I"$XRAY_PTI/include" -L"$XRAY_PTI/lib" \
    -Wl,-rpath,"$XRAY_PTI/lib" csrc/dsv41_profile.cc -lpti_view -o profile.so
for pid in "${pids[@]}"; do wait "$pid"; done
icpx "${flags[@]}" -shared -Xs "-device $XRAY_DEVICE -options -cl-fp32-correctly-rounded-divide-sqrt" \
    {linear,blocks,moe,attn,store,engine,cpu}.o -lze_loader -lgomp -pthread -o mxfp4_infer/dsv41/_engine.so
""",
        ],
        cwd=dest,
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
