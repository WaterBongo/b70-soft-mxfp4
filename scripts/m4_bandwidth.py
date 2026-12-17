"""Replay fixed M4 cases without timing and count logical matrix weight bytes.

From the repository root:
    python -m scripts.m4_bandwidth MODEL benchmarks/m4_results/spec.json \
        --output benchmarks/m4_results/bandwidth.json

The locked verifier performs all target calls and checks the detailed transcript.
The resident wrapper only retains router IDs. All durations come from spec.json.
"""
import argparse
from functools import wraps
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median
import subprocess
from unittest.mock import patch


MANIFESTS = ("verifier/M4_VERIFIER.sha256", "scripts/M4_BANDWIDTH.sha256")
# Runtime geometry of the resident Qwen3-30B-A3B model. Q, KV are projection widths.
L, H, I, E, Q, KV, V, TOP = 48, 2048, 768, 128, 4096, 512, 151936, 8
EXPERT = 3*H*I*17//32
DENSE = 2*L*H*(2*Q + 2*KV)
ROUTER = 2*L*H*E
HEAD = 2*H*V
FIXED_WEIGHT = DENSE + ROUTER + HEAD
KS = (0, 4, 8)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def geometry(model):
    """Validate byte counts against the actual resident matrix storage."""
    c = model.config
    dims = (len(model.layers), c["hidden_size"], c["moe_intermediate_size"],
            c["num_experts"], c["head_dim"]*c["num_attention_heads"],
            c["head_dim"]*c["num_key_value_heads"], c["vocab_size"], c["num_experts_per_tok"])
    require(dims == (L, H, I, E, Q, KV, V, TOP), "unexpected model dimensions")
    require(model.lm_head.nbytes == HEAD, "unexpected language head")
    for layer in model.layers:
        require(layer.fused and layer.engine is None and not layer.o.packed,
                "expected fused resident inference")
        require((layer.qkv.nbytes + layer.o.w.nbytes)*L == DENSE
                and layer.router.nbytes*L == ROUTER, "unexpected dense matrix bytes")
        packed = (*layer.bank.gate_up, *layer.bank.down)
        require(sum(t.nbytes for t in packed) == EXPERT*E, "unexpected packed expert bytes")


def fixed_cases(spec, gate):
    require(spec["mode"] == "spec" and spec["complete"] and spec["passed"]
            and not spec["audit"] and not spec["mismatches"], "need a passing timed spec run")
    require(spec["steps_after_first"] == gate.STEPS == 48 and gate.KS == KS[1:]
            and spec["measured_reps"] == gate.REPS and spec["warmups"] == gate.WARM
            and spec["suffix_probe"] == gate.SUFFIX and spec["continue_after_eos"],
            "wrong speculative protocol")
    cases = [c for c in spec["cases"] if c["novel"] is False]
    require(len(cases) == len(gate.FIXED) == 6, "expected six measured prompts")
    for j, (case, fixed) in enumerate(zip(cases, gate.FIXED, strict=True)):
        require(case["index"] == j and (case["category"], case["prompt"]) == fixed,
                "wrong fixed case")
        require(0 < len(case["prompt_ids"]) <= 1024 and gate.integers(case["prompt_ids"], V),
                "invalid prompt IDs")
        trials = case["trials"]
        want = {(k, rep) for k in KS for rep in range(-gate.WARM, gate.REPS)}
        require(len(trials) == len(want) and {(r["k"], r["rep"]) for r in trials} == want,
                "incomplete trial set")
        baseline = next(t for t in trials if t["k"] == 0)
        for row in trials:
            require(all(row[key] == baseline[key] for key in ("first", "token_ids", "suffix")),
                    "input file violates greedy parity")
        for k in KS:
            times = [t["decode_s"] for t in trials if t["k"] == k and t["rep"] >= 0]
            require(all(0 < s < math.inf for s in times)
                    and median(times) == case["summary"][str(k)]["median_s"],
                    "inconsistent measured median")
    return cases


def forward_steps(replay):
    """Yield (kind, processed inputs, committed outputs) for each actual call."""
    if replay["k"] == 0:
        for _ in replay["token_ids"]:
            yield "greedy", 1, 1
        return
    for step in replay["transcript"]:
        p, r = step["proposed"], step["replayed"]
        if p:
            yield "verify", 1 + len(p), 0 if r else len(step["emitted"])
        for _ in range(r):
            yield "replay" if p else "single", 1, 1


def replay_case(model, case, k, flush, gate, decode):
    import torch
    import mxfp4_infer.model as target

    captured = []
    original = target.resident

    @wraps(original)
    def capture(*args, **kwargs):
        ids = args[1] if len(args) > 1 else kwargs["ids"]
        bank = args[3] if len(args) > 3 else kwargs["bank"]
        index = len(captured) % L
        require(bank is model.layers[index].bank and ids.ndim == 2 and ids.shape[1] == TOP
                and ids.dtype == torch.long and ids.device == model.device,
                "unexpected layer or routing geometry")
        captured.append(ids.clone())
        return original(*args, **kwargs)

    # Use the verifier's exact allocation, prefill, call-order checks, token
    # reconciliation and continuation probe. The diagnostic never starts a timer.
    with patch.object(target, "resident", capture):
        replay = gate.trial(model, case["prompt_ids"], k, flush, decode, timed=False)
    for trial in case["trials"]:
        if trial["k"] == k:
            for key in ("first", "token_ids", "suffix", "transcript", "metrics"):
                require(trial[key] == replay[key], f"case {case['index']} k={k} changed {key}")

    steps = list(forward_steps(replay))
    widths = [len(case["prompt_ids"])] + [n for _, n, _ in steps] + [1]*gate.SUFFIX
    require([len(ids) for ids in captured] == [n for n in widths for _ in range(L)],
            "missing layer, wrong token count or extra target forward")
    # Exclude the entire prefill and both continuation probes. Only the
    # intervening model calls correspond to the timed interval in spec.json.
    active = captured[L:L*(1+len(steps))]
    ids = iter(torch.cat(active).cpu().tolist())
    calls = []
    for kind, n, emitted in steps:
        counts = []
        for _ in range(L):
            distinct = set()
            for _ in range(n):
                row = next(ids)
                require(len(set(row)) == TOP and min(row) >= 0 and max(row) < E, "invalid top-k")
                distinct.update(row)
            counts.append(len(distinct))
        calls.append(dict(kind=kind, processed=n, emitted=emitted,
                          unique_experts_per_layer=counts,
                          logical_weight_bytes=FIXED_WEIGHT + EXPERT*sum(counts)))
    require(next(ids, None) is None and sum(c["emitted"] for c in calls) == gate.STEPS,
            "incomplete decode accounting")
    return dict(index=case["index"], category=case["category"], k=k,
                prompt_tokens=len(case["prompt_ids"]), median_s=case["summary"][str(k)]["median_s"],
                matched_trials=sum(t["k"] == k for t in case["trials"]),
                metrics=replay["metrics"], calls=calls)


def totals(rows):
    calls = [c for row in rows for c in row["calls"]]
    n = len(calls)
    emitted = sum(c["emitted"] for c in calls)
    processed = sum(c["processed"] for c in calls)
    unique = sum(sum(c["unique_experts_per_layer"]) for c in calls)
    total = sum(c["logical_weight_bytes"] for c in calls)
    require(total == n*FIXED_WEIGHT + EXPERT*unique, "inconsistent weight accounting")
    seconds = math.fsum(row["median_s"] for row in rows)
    proposed = sum(row["metrics"].get("proposed", 0) for row in rows)
    accepted = sum(row["metrics"].get("accepted", 0) for row in rows)
    return dict(prompts=len(rows), forwards=n, emitted_tokens=emitted, processed_tokens=processed,
                emitted_per_forward=emitted/n, processed_per_forward=processed/n,
                proposed=proposed, accepted=accepted, acceptance=accepted/proposed if proposed else None,
                unique_expert_count_sum=unique, unique_experts_per_layer_forward=unique/(L*n),
                packed_expert_bytes=EXPERT*unique, dense_bytes=DENSE*n, router_bytes=ROUTER*n,
                head_bytes=HEAD*n, logical_weight_bytes=total, sum_median_s=seconds,
                tokens_per_s=emitted/seconds, logical_weight_gbps=total/seconds/1e9)


def main(args):
    for manifest in MANIFESTS:
        subprocess.run(["sha256sum", "-c", manifest], check=True)
    require(args.spec.resolve() != args.output.resolve(), "refusing to overwrite timing source")
    import torch
    from verifier import m4_spec_eval as gate
    from mxfp4_infer import Model
    from mxfp4_infer.speculate import decode

    raw = args.spec.read_bytes()
    spec = json.loads(raw)
    fixed = fixed_cases(spec, gate)
    torch.set_num_threads(4)
    torch.manual_seed(spec["seed"])
    rows = []
    with torch.inference_mode(), torch.xpu.stream(torch.xpu.Stream()):
        model = Model(args.model, offload=False, cache_slots=16)
        geometry(model)
        flush = torch.empty(64*1024**2, dtype=torch.uint8, device=model.device)
        for case in fixed:
            for k in KS:
                row = replay_case(model, case, k, flush, gate, decode)
                row.update(totals([row]))
                rows.append(row)
                print(case["category"], case["index"], k, row["forwards"],
                      f'{row["logical_weight_gbps"]:.3f} logical GB/s', flush=True)
        torch.xpu.synchronize()

    summary = []
    for category in ("code", "rag", "general", "all"):
        for k in KS:
            group = [r for r in rows if r["k"] == k and category in (r["category"], "all")]
            summary.append(dict(category=category, k=k, **totals(group)))
    result = dict(
        passed=True, timed=False, model=str(args.model), spec=str(args.spec),
        spec_sha256=sha256(raw).hexdigest(), seed=spec["seed"],
        manifests={p: sha256(Path(p).read_bytes()).hexdigest() for p in MANIFESTS},
        dimensions=dict(layers=L, hidden=H, intermediate=I, experts=E, top_k=TOP,
                        query_width=Q, kv_width=KV, vocabulary=V),
        bytes=dict(per_distinct_layer_expert=EXPERT, attention_per_forward=DENSE,
                   router_per_forward=ROUTER, lm_head_per_forward=HEAD),
        method=[
            "An untimed replay checks first token, all 48 outputs, both continuation IDs, "
            "metrics and transcript against every archived trial including warmup.",
            "For each decode forward, U is the sum over layers of distinct experts in "
            "that layer across all processed rows, including rejected draft inputs.",
            "Packed bytes = U * 3 * H * I * 17/32, including E8M0 scales. "
            "BF16 matrix bytes per forward = 2*L*H*(2*Q + 2*KV + E) + 2*H*V.",
            "Logical weight GB/s = total matrix bytes / sum of archived per-prompt "
            "median decode seconds / 1e9. Each matrix is counted once per forward.",
            "Excludes prefill, continuation probes, embedding lookups, normalization, "
            "KV and activations. This estimate does not measure physical DRAM traffic.",
        ], summary=summary, cases=rows)
    args.output.write_text(json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("spec", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())
