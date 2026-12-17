"""Independent M4 speculative replay. Wall decode excludes model load, prompt
tokenization, KV allocation and prefill including the first greedy token.
Each trial emits exactly 48 more tokens, continuing after EOS for repeatability.
The extra greedy suffix tests the committed KV and is outside the timing.
"""
from random import Random
from statistics import median
from time import perf_counter_ns

import torch

STEPS, KS = 48, (4, 8)
WARM, REPS = 1, 3
SUFFIX = 2
FIXED = (
    ("code", """Edit this Python function. Rename the variable subtotal to amount
everywhere, keeping the rest of the code unchanged. Return only the edited code.

def invoice_total(entries, tax_rate, discount):
    subtotal = sum(item.price * item.quantity for item in entries)
    if subtotal > 100:
        subtotal -= discount
    tax = round(subtotal * tax_rate, 2)
    return subtotal + tax"""),
    ("code", """Change the JavaScript below to skip records with missing email
addresses. Retain the existing API and return only the revised function.

function groupUsersByDomain(users) {
  const groups = new Map();
  for (const user of users) {
    const domain = user.email.split('@')[1];
    if (!groups.has(domain)) groups.set(domain, []);
    groups.get(domain).push(user.name);
  }
  return groups;
}"""),
    ("rag", """Use only these notes to summarize the revised schedule for the
project team. Include the new date, who is responsible and the reason for the delay.

Operations memo, May 3. The original plan was to start bridge inspections on June 4.
Operations memo, May 9. The eastern access road will be closed for resurfacing.
A crane cannot reach the bridge until the road reopens. The North District
inspection team will start bridge inspections on June 12 instead. The deadline
for submitting the final inspection report remains July 1."""),
    ("rag", """Write a two-sentence answer citing the document labels. What can
a visitor borrow, how long can they keep it and where must they return it?

[Handbook A] Residents may check out six items for three weeks at any branch.
[Handbook B] Visitors may borrow two books for seven days from the central
library. They must return the books to the central library circulation desk.
[Handbook C] Residents may renew an item once if nobody else has requested it."""),
    ("general", "Why is the sky blue during the day but red at sunset? Explain "
                "to a curious twelve-year-old using one everyday analogy."),
    ("general", "A community garden has 72 square meters. One third is reserved "
                "for herbs and the rest is divided among six families equally. "
                "How much area does each family receive? Explain each calculation."),
)


def novel(seed):
    rng = Random(seed)
    a, b, c = rng.sample(range(1000, 9999), 3)
    return [
        ("code", f"""Rewrite the following code to replace only the factor {a}
with {b} in the second function. Print both functions, without commentary.

def first_price(units, fee):
    return units * {a} + fee

def second_price(units, fee):
    return units * {a} + fee"""),
        ("rag", f"Note A says parcel {a} left warehouse {b} on Tuesday. "
                f"Note B says parcel {a} arrived at warehouse {c} on Thursday. "
                "Summarize the journey in order and quote both notes verbatim."),
        ("general", f"A factory made {a} pens on Monday and {c} pens on Tuesday. "
                    f"It shipped {b} on Wednesday. Calculate the net change in "
                    "inventory over these three days and explain the arithmetic."),
    ]


def require(ok, why):
    if not ok:
        raise RuntimeError(why)


def greedy(model, first, count):
    """Only the previous XPU argmax enters the next single-token forward."""
    tokens = []
    for _ in range(count):
        first = model.forward(first).argmax(-1, keepdim=True)
        tokens.append(first)
    return torch.cat(tokens, dim=1)


def integers(xs, vocab):
    return type(xs) is list and all(type(i) is int and 0 <= i < vocab for i in xs)


def check_calls(calls, steps, first, ids, k, start, vocab, detailed):
    # Capture during the real invocation. Timed runs record call geometry
    # only. Untimed runs also compare actual input IDs and target argmaxes.
    offset = cursor = 0
    pending = first
    proposed = accepted = blocks = rejected = replayed = 0

    def consume(position, inputs, multi):
        nonlocal cursor
        require(cursor < len(calls), "missing target forward")
        pos, length, all_logits, before, predicted = calls[cursor]
        cursor += 1
        require((pos, length, all_logits) == (position, len(inputs), multi),
                "target call, rollback or verification length mismatch")
        if detailed:
            require(before.cpu().tolist() == [inputs], "wrong verification or feedback IDs")
            return predicted.cpu().reshape(-1).tolist()
        return None

    if not k:
        for i, token in enumerate(ids):
            pred = consume(start+i, [pending], False)
            require(not detailed or pred == [token], "greedy feedback mismatch")
            pending = token
        require(cursor == len(calls) == STEPS, "invalid greedy forward count")
        return {}

    require(type(steps) is list and 1 <= len(steps) <= STEPS, "missing transcript")
    for step in steps:
        p, a, out = step["proposed"], step["accepted"], step["emitted"]
        r, pos = step["replayed"], step["position"]
        require(integers(p, vocab) and len(p) <= k and integers(out, vocab) and out,
                "invalid proposed or emitted IDs")
        require(type(a) is int and 0 <= a <= min(len(p), len(out))
                and type(r) is int and r in (0, len(out)) and (p or r == len(out)) and type(pos) is int,
                "invalid acceptance or replay count")
        require(ids[offset:offset+len(out)] == out and p[:a] == out[:a],
                "transcript disagrees with output or accepted prefix")
        require(len(out) == a + 1 or (len(out) == a and offset + a == STEPS),
                "expected one bonus or correction unless at generation limit")
        if p:
            batch = consume(start+offset, [pending] + p, True)
            blocks += 1
            if detailed:
                # A tentative rejection may agree after exact reconciliation.
                # The last correction then remains uncounted as an acceptance.
                matched = 0
                for draft, tentative, actual in zip(p, batch, out):
                    if draft != tentative or draft != actual:
                        break
                    matched += 1
                require(matched == a, "incorrect batched or reconciled acceptance")
            if detailed and not r:
                require(batch[:len(out)] == out, "unverified output from chunk")
        if not r:
            offset += len(out)
            pending = out[-1]
        for token in out[:r]:
            pred = consume(start+offset, [pending], False)
            require(not detailed or pred == [token], "incorrect single-token reconciliation")
            pending = token
            offset += 1
        require(pos == start+offset, "incorrect committed KV position")
        proposed += len(p)
        accepted += a
        rejected += int(a < len(p) and a < len(out))
        replayed += r
    require(offset == STEPS and cursor == len(calls), "incomplete transcript or extra forward")
    return dict(proposed=proposed, accepted=accepted, verification_calls=blocks,
                rejected_blocks=rejected, replayed=replayed, iterations=len(steps),
                acceptance=accepted/proposed if proposed else None)


def trial(model, prompt, k, flush, decode, timed):
    device, vocab = model.device, model.config["vocab_size"]
    start = len(prompt)
    model.allocate(1, start + STEPS + k + 2)
    require(model.position == 0, "KV not reset")
    cpu_prompt = prompt.copy()
    x = torch.tensor([prompt], dtype=torch.long, device=device)
    flush.zero_()
    torch.xpu.synchronize()
    initial = model.forward(x)
    require(initial.shape == (1, vocab) and initial.dtype == torch.float32
            and initial.device == device and model.position == start, "prefill failed")
    first = initial.argmax(-1, keepdim=True)
    original_first = first.clone()
    calls = []
    forward = model.forward

    def record(ids, *args, **kwargs):
        pos = model.position
        multi = kwargs.get("all_logits", False)
        n = ids.size(1)
        before = None if timed else ids.clone()
        y = forward(ids, *args, **kwargs)
        require(ids.shape == (1, n) and ids.dtype == torch.long and ids.device == device
                and model.position == pos+n and type(multi) is bool
                and y.shape == ((1, n, vocab) if multi else (1, vocab))
                and y.device == device and y.dtype == torch.float32, "target forward contract")
        prediction = None if timed else y.argmax(-1)
        if not timed:
            require(torch.isfinite(y).all().item(), "nonfinite target logits")
        calls.append((pos, n, multi, before, prediction))
        return y

    model.forward = record
    try:
        torch.xpu.synchronize()
        if timed:
            t0 = perf_counter_ns()
        if k:
            output, steps = decode(model, cpu_prompt, first, STEPS, k)
        else:
            output, steps = greedy(model, first, STEPS), []
        torch.xpu.synchronize()
        elapsed = (perf_counter_ns()-t0)/1e9 if timed else None
    finally:
        model.forward = forward

    require(cpu_prompt == prompt and torch.equal(first, original_first)
            and x.cpu().tolist() == [prompt], "prompt or first token modified")
    require(torch.isfinite(initial).all().item() and output.shape == (1, STEPS)
            and output.dtype == torch.long and output.device == device
            and model.position == start+STEPS, "invalid decode result or KV position")
    ids = output.cpu()[0].tolist()
    require(integers(ids, vocab), "invalid token ID")
    initial_id = first.item()
    stats = check_calls(calls, steps, initial_id, ids, k, start, vocab, not timed)
    suffix = greedy(model, output[:, -1:], SUFFIX).cpu()[0].tolist()
    require(model.position == start+STEPS+SUFFIX, "continuation KV position")
    result = dict(k=k, first=initial_id, token_ids=ids, suffix=suffix, metrics=stats,
                  transcript=steps)
    if timed:
        result.update(decode_s=elapsed, tokens_per_s=STEPS/elapsed)
    return result


def compare(ref, row, label, errors):
    for key in ("first", "token_ids", "suffix"):
        target = [ref[key]] if key == "first" else ref[key]
        got = [row[key]] if key == "first" else row[key]
        for index, (a, b) in enumerate(zip(target, got, strict=True)):
            if a != b:
                errors.append(dict(**label, k=row["k"], field=key, index=index,
                                   expected=a, actual=b))


@torch.inference_mode()
def run(model, tokenizer, seed, audit=False):
    from mxfp4_infer.speculate import decode

    require(model.device.type == "xpu", "expected XPU model")
    flush = torch.empty(64 * 1024**2, dtype=torch.uint8, device=model.device)
    errors, cases = [], []
    coverage = {k: dict(verification_calls=0, rejected_blocks=0) for k in KS}
    for novel_case, prompts in ((True, novel(seed)), (False, FIXED)):
        for index, (category, text) in enumerate(prompts):
            prompt = tokenizer.apply_chat_template([dict(role="user", content=text)],
                                                   tokenize=True, add_generation_prompt=True)
            require(integers(prompt, model.config["vocab_size"]) and prompt, "invalid chat IDs")
            case = dict(category=category, novel=novel_case, index=index,
                        prompt=text, prompt_ids=prompt, trials=[], summary={})
            cases.append(case)
            measured = 0 if novel_case or audit else REPS
            reference = None
            for rep in range(-WARM, measured):
                # Rotate the measured order to share first/last position across modes.
                order = [0, *KS]
                if rep >= 0:
                    order = order[rep:] + order[:rep]
                for k in order:
                    row = trial(model, prompt, k, flush, decode, timed=rep >= 0)
                    row["rep"] = rep
                    if reference is None:
                        require(k == 0, "expected independent greedy reference")
                        reference = row
                    compare(reference, row, dict(novel=novel_case, index=index, rep=rep), errors)
                    if k and rep < 0:
                        for field in coverage[k]:
                            coverage[k][field] += row["metrics"][field]
                    case["trials"].append(row)
            if measured:
                for k in (0, *KS):
                    runs = [r for r in case["trials"] if r["k"] == k and r["rep"] >= 0]
                    sec = median(r["decode_s"] for r in runs)
                    case["summary"][str(k)] = dict(median_s=sec, tokens_per_s=STEPS/sec,
                        speedup_vs_greedy=case["summary"]["0"]["median_s"]/sec if k else 1.)
            print(category, index, "novel" if novel_case else "fixed",
                  case["summary"], "mismatches", len(errors), flush=True)

    covered = all(all(count > 0 for count in totals.values()) for totals in coverage.values())
    return dict(seed=seed, audit=audit, steps_after_first=STEPS, suffix_probe=SUFFIX,
                continue_after_eos=True, warmups=WARM, measured_reps=0 if audit else REPS,
                coverage=coverage, mismatches=errors, cases=cases, passed=covered and not errors)
