"""Supplemental, untimed full-context and cached-suffix parity for M3.

Run from the checkout root with python -m scripts.m3_context MODEL_DIR --output FILE.
Use the locked independent BF16 reference with expanded checkpoint weights.
The two shapes share each streamed layer, but never the activations or KV.
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from verifier.m3_model_verifier import (
    BF, D, Checkpoint, Qwen3MoeRotaryEmbedding, Reference, metrics,
)
from verifier.m3_timing import check, prompts

CASES = ((8, 128), (1, 2048))
TRIAL = 37
MIN_COSINE = 0.98


def forward(model, ids, position, states=None):
    y = model.forward(ids, trace=states)
    check(y.shape == (len(ids), 151936) and y.dtype == torch.float32 and y.device == D,
          "expected FP32 XPU logits for every row")
    check(model.position == position and torch.isfinite(y).all().item(),
          "invalid cache position or nonfinite logits")
    if states is not None:
        check(len(states) == 48 and all(
            x.shape == (*ids.shape, 2048) and x.dtype == BF and x.device == D
            for x in states), "missing or malformed layer trace")
    return y


def candidate(model, input_cpu):
    b, s = input_cpu.shape
    ids = input_cpu.to(D)
    model.allocate(b, s)
    full = []
    logits = forward(model, ids, s, full)
    # Use a different capacity and fresh KV for the split pass. Keep unused
    # slots after the live prefix to expose unmasked reads past the end.
    model.allocate(b, s + 7)
    four, one = [], []
    prefix = forward(model, ids[:, :-5].contiguous(), s - 5)
    penultimate = forward(model, ids[:, -5:-1].contiguous(), s - 1, four)
    last = forward(model, ids[:, -1:].contiguous(), s, one)
    check(torch.equal(input_cpu, ids.cpu()), "candidate changed token IDs")
    return dict(full=full, four=four, one=one, logits=logits,
                prefix=prefix, penultimate=penultimate, last=last)


def compare_layers(states, index, target):
    check(target.shape == states["full"][index].shape and target.dtype == BF
          and target.device == D, "reference hidden state shape or type")
    full = states["full"][index]
    suffix = torch.cat([states["four"][index], states["one"][index]], dim=1)
    full_cos = F.cosine_similarity(full.float(), target.float(), dim=-1)
    suffix_cos = F.cosine_similarity(suffix.float(), target[:, -5:].float(), dim=-1)
    values = torch.stack([full_cos.mean(), full_cos.min(), suffix_cos.mean(),
                          suffix_cos.min()]).cpu()
    check(torch.isfinite(values).all().item(), "nonfinite hidden-state cosine")
    return dict(layer=index, hidden_cos=values[0].item(), min_token_cos=values[1].item(),
                cached_last5_cos=values[2].item(), cached_last5_min=values[3].item())


def compare_logits(y, ref):
    result = metrics(y, ref)
    result["per_row_cosine"] = F.cosine_similarity(y.cpu().double(), ref.cpu().double(),
                                                    dim=-1).tolist()
    return result


@torch.inference_mode()
def run(args, report):
    from mxfp4_infer import Model

    src = Checkpoint(args.root)
    tok = AutoTokenizer.from_pretrained(str(args.root), local_files_only=True,
                                        trust_remote_code=False)
    model = Model(args.root, offload=args.offload, cache_slots=16, variant="auto")
    check(len(model.layers) == 48, "layer count")
    inputs, observations = [], []
    for batch, size in CASES:
        ids = prompts(tok, batch, size, TRIAL)
        inputs.append(ids)
        observations.append(candidate(model, ids))
        report["cases"].append(dict(batch=batch, prompt_tokens=size,
            split_lengths=[size-5, 4, 1], layers=[],
            prompt_sha256=hashlib.sha256(ids.numpy().tobytes()).hexdigest()))
        print("Candidate complete", batch, size, flush=True)

    # Rebuild the inputs and use only reference hidden states and routes.
    embed = src.weight("model.embed_tokens")
    rotary = Qwen3MoeRotaryEmbedding(src.cfg, device=D)
    hidden = [F.embedding(ids.to(D), embed) for ids in inputs]
    ropes = [rotary(x, torch.arange(x.size(1), device=D)[None]) for x in hidden]
    del embed
    for j in range(48):
        layer = Reference(src, j)
        for i, case in enumerate(report["cases"]):
            hidden[i] = layer.block(hidden[i], ropes[i])
            stats = compare_layers(observations[i], j, hidden[i])
            case["layers"].append(stats)
            if (j + 1) % 8 == 0:
                print(case["batch"], case["prompt_tokens"], stats, flush=True)
        del layer

    norm, head = src.norm("model.norm"), src.weight("lm_head")
    for case, states, x in zip(report["cases"], observations, hidden):
        # Reference is causal, so earlier positions also serve as independent
        # last-token logits for the short prefix and the cached four-token step.
        def lens(index):
            return F.linear(norm(x[:, index]), head).float()

        reference = lens(-1)
        case["comparisons"] = {
            "full_vs_reference": compare_logits(states["logits"], reference),
            "prefix_vs_reference": compare_logits(states["prefix"], lens(-6)),
            "cached4_vs_reference": compare_logits(states["penultimate"], lens(-2)),
            "cached1_vs_reference": compare_logits(states["last"], reference),
            "cached1_vs_full": compare_logits(states["last"], states["logits"]),
        }
        for name, result in case["comparisons"].items():
            print(case["batch"], case["prompt_tokens"], name,
                  {k: result[k] for k in ("cosine", "top1", "top5_overlap", "kl")},
                  flush=True)

    torch.xpu.synchronize()
    for case in report["cases"]:
        for name, result in case["comparisons"].items():
            check(result["cosine"] > MIN_COSINE,
                  f"{case['batch']}x{case['prompt_tokens']} failed {name}")


def main():
    if not __debug__:
        raise RuntimeError("reference assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--offload", action="store_true")
    args = parser.parse_args()
    args.root = args.root.expanduser().resolve()
    torch.set_num_threads(4)
    report = dict(model=str(args.root), offload=args.offload, variant="auto",
                  trial=TRIAL, min_mean_cosine_exclusive=MIN_COSINE, cases=[], passed=False)
    try:
        with torch.xpu.stream(torch.xpu.Stream()):
            run(args, report)
        report["passed"] = True
    finally:
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("PASS context", args.offload)


if __name__ == "__main__":
    main()
