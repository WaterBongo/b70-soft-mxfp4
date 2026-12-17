"""M4 locked Qwen3 evaluation. BF16 means dequantization of this same checkpoint."""
import argparse
import gc
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from verifier import m4_reference, m4_tasks, m4_spec_eval

N, WINDOW, V, BUDGET = 8192, 512, 151936, 96
TEXT_HASH = "696cca6b65a171b0a358a4be6732cdfdf2dd6164a32e20fd70e3c13fc4dfae83"


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(4 << 20), b""):
            h.update(data)
    return h.hexdigest()


def write(path, result):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(result, allow_nan=False, indent=1) + "\n")
    tmp.replace(path)


def corpus(args, tok, model):
    assert digest(args.corpus) == TEXT_HASH
    ids = tok.encode(args.corpus.read_text(encoding="utf8"), add_special_tokens=False)
    assert len(ids) == 299078
    ids = torch.tensor(ids[:N+1], dtype=torch.long)
    prompts = ids[:-1].view(-1, WINDOW).to("xpu:0")
    sha = sha256(ids.numpy().astype("<i8").tobytes()).hexdigest()
    compare = model is not None
    if compare:
        baseline = json.loads(args.reference.read_text())
        assert baseline["mode"] == "reference" and baseline["complete"]
        assert baseline["corpus"]["token_hash"] == sha
        assert digest(args.logits) == baseline["corpus"]["logit_hash"]
    raw = np.memmap(args.logits, dtype="<u2", mode="c" if compare else "w+", shape=(N, V))
    stats = {}
    count = 0
    h = sha256()

    def emit(logits):
        nonlocal count
        assert logits.shape == (WINDOW, V) and logits.dtype == torch.float32
        assert logits.device == prompts.device
        for t in logits.split(64):
            end = count + len(t)
            y = t.cpu()
            assert torch.isfinite(y).all()
            bits = y.bfloat16()
            assert torch.equal(y, bits.float())
            h.update(bits.view(torch.uint16).numpy().tobytes())
            y = y.double()
            logp = y.log_softmax(-1)
            labels = ids[1+count:1+end]
            row = dict(nll=-logp.gather(1, labels[:, None]).flatten())
            if compare:
                ref = torch.from_numpy(raw[count:end]).view(torch.bfloat16).double()
                r = ref.log_softmax(-1)
                a, b = y.topk(5).indices, ref.topk(5).indices
                overlap = (a.unsqueeze(-1) == b.unsqueeze(-2)).any(-1)
                diff = (y-ref).abs()
                row.update(cosine=F.cosine_similarity(y, ref), kl=(r.exp()*(r-logp)).sum(-1),
                           top1=y.argmax(-1) == ref.argmax(-1), top5_set=overlap.all(-1),
                           top5_overlap=overlap.double().mean(-1), max_abs=diff.amax(-1),
                           mean_abs=diff.mean(-1))
            else:
                raw[count:end] = bits.view(torch.uint16).numpy()
            for name, values in row.items():
                stats.setdefault(name, []).extend(values.tolist())
            count = end
        print("teacher forced", count, flush=True)

    if compare:
        model.allocate(1, WINDOW)
        for seq in prompts:
            model.reset()
            emit(model.forward(seq[None], all_logits=True)[0])
    else:
        m4_reference.corpus_pass(args.path, prompts, emit)
        raw.flush()
        assert digest(args.logits) == h.hexdigest()
    assert count == N and all(len(x) == N for x in stats.values())
    summary = {name: math.fsum(values)/N for name, values in stats.items()}
    if compare:
        summary["worst_abs"] = max(stats["max_abs"])
        summary["worst_kl"] = max(stats["kl"])
    summary["perplexity"] = math.exp(summary["nll"])
    print(summary, flush=True)
    return dict(summary=summary, text_hash=TEXT_HASH, token_hash=sha, logit_hash=h.hexdigest(),
                predictions=N, context=WINDOW, per_token=stats)


def tasks(root, tok, model):
    suite = m4_tasks.tasks()
    prompts = [tok.apply_chat_template([dict(role="user", content=t["prompt"])], tools=t["tools"],
                                       tokenize=True, add_generation_prompt=True) for t in suite]
    eos = json.loads((root/"generation_config.json").read_text())["eos_token_id"]
    stops = set(eos if isinstance(eos, list) else [eos]) | {tok.eos_token_id}
    if model is None:
        answers = m4_reference.Decoder(root).answer(prompts, stops, BUDGET)
    else:
        answers = []
        for seq in prompts:
            model.allocate(1, len(seq)+BUDGET)
            x = torch.tensor([seq], device=model.device)
            answers.append([])
            for _ in range(BUDGET):
                y = model.forward(x)
                assert y.shape == (1, V) and torch.isfinite(y).all()
                x = y.argmax(-1, keepdim=True)
                answers[-1].append(x.item())
                if answers[-1][-1] in stops:
                    break
    records = []
    for task, prompt, answer in zip(suite, prompts, answers, strict=True):
        assert 0 < len(answer) <= BUDGET and stops.isdisjoint(answer[:-1])
        stop = answer[-1] in stops
        assert stop or len(answer) == BUDGET
        text = tok.decode(answer[:-1] if stop else answer, skip_special_tokens=False,
                          clean_up_tokenization_spaces=False)
        grade = m4_tasks.score(task, text)
        print(task["id"], grade, flush=True)
        records.append(dict(id=task["id"], kind=task["kind"], prompt_ids=prompt, ids=answer,
                            text=text, stopped=stop, **grade))
    assert len(records) == 24
    passed = {kind: sum(r["passed"] for r in records if r["kind"] == kind)
              for kind in ("math", "tool", "code")}
    passed["schema"] = sum(r.get("schema_valid", False) for r in records if r["kind"] == "tool")
    return dict(budget=BUDGET, passed=passed, records=records)


def probe(model, seed):
    from scripts.m3_diagnostics import trace
    rng = torch.Generator().manual_seed(seed)
    model.allocate(1, 1024)
    logs = []
    original = model.forward
    for n in (512, 1, 2, 3, 4, 5, 6, 7, 8, 9):
        ids = torch.randint(1, 150000, (1, n), generator=rng).to(model.device)
        model.forward = lambda x: original(x, all_logits=n > 1)
        try:
            _, data = trace(model, ids)
        finally:
            model.forward = original
        logs.append(dict(length=n, **data))
        print("trace", n, data["kernels"], data["max_spill"], flush=True)
    return dict(probes=logs, passed=all(row["kernels"] > 0 and row["max_spill"] == 0 for row in logs))


@torch.inference_mode()
def main(a):
    if not __debug__:
        raise RuntimeError("assertions required")
    for name in ("M4_", "M3_", "M2B_", "M2_", ""):
        subprocess.run(["sha256sum", "-c", f"verifier/{name}VERIFIER.sha256"], check=True)
    torch.set_num_threads(4)
    torch.manual_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(str(a.path), local_files_only=True)
    out = dict(mode=a.mode, seed=a.seed, complete=False, passed=True,
               torch=torch.__version__, device=torch.xpu.get_device_name(0))
    model = None
    if a.mode != "reference":
        from mxfp4_infer import Model
        model = Model(a.path, offload=a.mode.endswith("offload"), cache_slots=16)
        assert len(model.layers) == 48 and model.config["vocab_size"] == V
    if a.mode in ("reference", "resident", "offload"):
        out["corpus"] = corpus(a, tok, model)
        write(a.output, out)
        gc.collect()
        torch.xpu.empty_cache()
        out["tasks"] = tasks(a.path, tok, model)
        if model is not None:
            ref = json.loads(a.reference.read_text())["tasks"]["records"]
            for base, candidate in zip(ref, out["tasks"]["records"], strict=True):
                assert base["id"] == candidate["id"] and base["prompt_ids"] == candidate["prompt_ids"]
    elif a.mode.startswith("probe"):
        out.update(probe(model, a.seed))
    else:
        out.update(m4_spec_eval.run(model, tok, a.seed, a.mode == "audit"))
    torch.xpu.synchronize()
    out.update(complete=True, peak_allocated=torch.xpu.max_memory_allocated(),
               peak_reserved=torch.xpu.max_memory_reserved())
    write(a.output, out)
    assert out["passed"], "quality metrics are descriptive, spill and exactness checks are mandatory"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("mode", choices=("reference", "resident", "offload", "spec", "audit",
                                    "probe", "probe-offload"))
    p.add_argument("--corpus", type=Path, default=Path("models/m4-corpus/test.txt"))
    p.add_argument("--logits", type=Path, default=Path("build/m4/reference.bin"))
    p.add_argument("--reference", type=Path, default=Path("benchmarks/m4_results/reference.json"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42317)
    with torch.xpu.stream(torch.xpu.Stream()):
        main(p.parse_args())
