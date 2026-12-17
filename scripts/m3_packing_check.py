"""CPU-only byte-order check. Run from the repo root with local Intel shards.

python compare_checkpoint.py [path/to/intel/checkpoint] > compare_checkpoint.json

Python standard library only. Downloads the upstream BF16 header and two small
byte ranges into memory. All offsets in the report are absolute file offsets.
"""
import argparse
import hashlib
import json
import math
import struct
from pathlib import Path
from urllib.request import Request, urlopen


BASE = "Qwen/Qwen3-30B-A3B-Instruct-2507"
BASE_REV = "0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe"
BASE_SHARD = "model-00001-of-00016.safetensors"
BASE_URL = f"https://huggingface.co/{BASE}/resolve/{BASE_REV}/{BASE_SHARD}"
INTEL = "intel-ai/Qwen3-30B-A3B-Instruct-2507-MXFP4-Mixed-CT-AutoRound"
INTEL_REV = "c4b3dbe18eeff69eebc02b243b190ab44cbcb3fd"
INTEL_SHARD = "model-00002-of-00016.safetensors"
COUNT = 4096


def read_range(offset, size):
    stop = offset + size - 1
    # Distinguish ranges in intermediary HTTP caches.
    request = Request(
        f"{BASE_URL}?download=true&sample={offset}",
        headers={"Range": f"bytes={offset}-{stop}", "Accept-Encoding": "identity"},
    )
    with urlopen(request, timeout=30) as response:
        content_range = response.headers.get("Content-Range", "")
        if response.status != 206 or not content_range.startswith(f"bytes {offset}-{stop}/"):
            raise ValueError("BF16 endpoint returned the wrong byte range")
        sample = response.read(size)
    if len(sample) != size:
        raise ValueError("Incomplete BF16 sample")
    return sample


def header(blob):
    data_start = 8 + struct.unpack_from("<Q", blob)[0]
    if data_start > len(blob):
        raise ValueError("Incomplete safetensors header")
    return data_start, json.loads(blob[8:data_start])


def describe(info, start, data):
    return {
        "dtype": info["dtype"],
        "shape": info["shape"],
        "offset": start + info["data_offsets"][0],
        "sample_bytes": len(data),
        "sample_sha256": hashlib.sha256(data).hexdigest(),
    }


def e2m1(bits):
    value = (0., .5, 1., 1.5, 2., 3., 4., 6.)[bits & 7]
    return -value if bits & 8 else value


def e4m3fn(bits):
    exponent, mantissa = (bits >> 3) & 15, bits & 7
    if exponent == 15 and mantissa == 7:
        return math.nan
    value = math.ldexp(int(exponent != 0) + mantissa / 8, max(1, exponent) - 7)
    return -value if bits & 128 else value


def e8m0(bits):
    return math.nan if bits == 255 else math.ldexp(1., bits - 127)


def norm(x):
    return math.sqrt(math.fsum(v * v for v in x))


def cosine(x, y):
    return math.fsum(a * b for a, b in zip(x, y)) / (norm(x) * norm(y))


def compare(checkpoint):
    base_start, base = header(read_range(0, 256 * 1024))
    report = {
        "bf16_url": BASE_URL,
        "intel_expected_url": f"https://huggingface.co/{INTEL}/resolve/{INTEL_REV}/{INTEL_SHARD}",
        "sample": f"First {COUNT} consecutive weights per projection in row-major order",
        "scale": "2**(uint8 - 127) per 32 consecutive weights, 255 is NaN",
        "results": {},
    }
    with (checkpoint / INTEL_SHARD).open("rb") as local:
        local_start, intel = header(local.read(1024 * 1024))

        def local_sample(key, size, dtype, shape):
            info = intel[key]
            if info["dtype"] != dtype or info["shape"] != shape:
                raise ValueError(f"Unexpected dtype or shape for {key}")
            local.seek(local_start + info["data_offsets"][0])
            data = local.read(size)
            if len(data) != size:
                raise ValueError(f"Short local sample for {key}")
            return data, describe(info, local_start, data)

        for projection, fp4 in (
            ("model.layers.0.mlp.experts.0.gate_proj.weight", True),
            ("model.layers.0.self_attn.q_proj.weight", False),
        ):
            info = base[projection]
            n, k = info["shape"]
            if info["dtype"] != "BF16" or k % 32 or COUNT > n * k:
                raise ValueError(f"Unexpected reference metadata for {projection}")
            data = read_range(base_start + info["data_offsets"][0], COUNT * 2)
            ref = [struct.unpack("<f", b"\0\0" + pair)[0] for pair, in struct.iter_unpack("2s", data)]
            scale, scale_info = local_sample(projection + "_scale", COUNT // 32, "U8", [n, k // 32])
            if fp4:
                raw, weight_info = local_sample(projection + "_packed", COUNT // 2, "U8", [n, k // 2])
                values = [e2m1(bits) for byte in raw for bits in (byte & 15, byte >> 4)]
            else:
                raw, weight_info = local_sample(projection, COUNT, "F8_E4M3", [n, k])
                values = [e4m3fn(byte) for byte in raw]
            decoded = [v * e8m0(scale[i // 32]) for i, v in enumerate(values)]
            result = {
                "bf16": describe(info, base_start, data),
                "weight": weight_info,
                "weight_scale": scale_info,
                "format": "MXFP4, even K low" if fp4 else "MXFP8 E4M3FN",
                "cosine": cosine(decoded, ref),
                "norm_ratio_decoded_over_bf16": norm(decoded) / norm(ref),
            }
            if fp4:
                result["cosine_even_k_high"] = cosine([decoded[i ^ 1] for i in range(COUNT)], ref)
            report["results"][projection] = result
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", nargs="?", type=Path, default=Path("models") / INTEL.split("/")[1])
    print(json.dumps(compare(parser.parse_args().checkpoint), indent=2, allow_nan=False))
