"""Count tensor payloads directly, without mapping the large weights."""
from collections import Counter
import argparse
import json
from pathlib import Path

def headers(path):
    for f in sorted(path.glob('model-*.safetensors')):
        with f.open('rb') as src:
            n = int.from_bytes(src.read(8), 'little')
            if not 0 < n < 64 << 20:
                raise ValueError(f)
            for key, item in json.loads(src.read(n)).items():
                if key != '__metadata__':
                    yield key, item

def account(path):
    result = Counter()
    layers = [Counter() for _ in range(40)]
    for name,t in headers(path):
        a,b = t["data_offsets"]
        n = b-a
        if not name.startswith("layers."):
            group = name if name in ("head.weight","embed.weight","norm.weight") else "excluded"
        else:
            _,layer,k = name.split(".",2)
            group = next((group for prefix,group in (
                ("ffn.experts.", "expert"),("engram.embed.","table"),
                ("ffn.shared_experts.","shared"),("ffn.gate.","gate"),
                ("engram.","engram"),("attn.","attention"),("hc_","hc")
            ) if k.startswith(prefix)), "norm")
            layers[int(layer)][group] += n
        result[group] += n
    assert all(row["expert"] == 384*18800640 for row in layers)
    assert result.total() == 510286023000
    return {"bytes": result, "layers": layers,
            "device_dense":result.total()-sum(result[g] for g in ("expert","table","excluded"))}

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('path',type=Path)
    print(json.dumps(account(p.parse_args().path),indent=2))
