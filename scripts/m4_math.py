"""Supplemental math evaluation, separate from the original 96-token suite."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from random import Random
import re
import subprocess

BUDGET = 512
INSTRUCTIONS = (
    " Show concise work. End with exactly one final line in the form #### <integer>. "
    "Replace <integer> with your answer. Use no commas, units or other text on that line."
)


def seeded(seed):
    pick = Random(seed).randint
    rows = []

    def add(kind, question, label, check):
        if not check or type(label) is not int:
            raise ValueError(f"invalid generated answer for {kind}")
        rows.append(dict(id=f"seeded-{len(rows)+1:02}", group="seeded", scenario=kind,
                         prompt=question + INSTRUCTIONS, label=label))

    groups, size, drivers, seats = pick(5, 11), pick(13, 26), pick(3, 9), pick(12, 23)
    passengers = groups * size + drivers
    vans = (passengers + seats - 1) // seats
    add("capacity", f"{groups} clubs send {size} students each plus {drivers} teachers in total. "
        f"Each van seats {seats} passengers. What is the minimum number of vans for one trip?",
        vans, (vans - 1) * seats < passengers <= vans * seats)

    limit, extra, price, fee = pick(12, 30), pick(7, 25), pick(3, 9), pick(5, 22)
    total = fee + limit * price + extra * (price - 2)
    add("tiered_cost", f"A rental costs a flat ${fee}, plus ${price} per hour for the first "
        f"{limit} hours and ${price-2} per additional hour. Total dollars for {limit+extra} hours?",
        total, total == fee + sum(price if j < limit else price-2 for j in range(limit+extra)))

    small, large = pick(8, 35), pick(7, 24)
    n, cents = small + large, small * 5 + large * 25
    add("coins", f"A jar contains {n} coins worth {cents} cents total. Each coin is worth "
        "5 or 25 cents. How many are worth 25 cents?", large, (cents - 5*n) == 20*large)

    first, step, days = pick(7, 24), pick(2, 7), pick(8, 18)
    total = days * (2*first + (days-1)*step) // 2
    add("progression", f"On day 1 I read {first} pages. Each day thereafter I read {step} more "
        f"pages than the day before. Total pages read over the first {days} days?", total,
        total == sum(range(first, first+days*step, step)))

    a, b, both, neither = pick(14, 33), pick(11, 26), pick(5, 13), pick(4, 17)
    n = a + b + both + neither
    add("overlap", f"Of {n} people, {a+both} play tennis, {b+both} play soccer and {both} play "
        "both. How many play neither?", neither, n - (a+both) - (b+both) + both == neither)

    a, b = 2*pick(3, 8), 2*pick(9, 16)+1
    minutes = math.lcm(a, b)
    add("periods", f"Two alarms sound together now. They repeat every {a} and {b} minutes "
        "respectively. In how many minutes will they next sound together?", minutes,
        minutes == next(j for j in range(a, a*b+1, a) if j % b == 0))

    c, drop = pick(2, 9), pick(3, 12)
    f = 32 + 9*c
    final = 5*c - drop
    add("temperature", f"It is {f} degrees Fahrenheit. The temperature falls by {drop} Celsius "
        "degrees. What is the final temperature in Celsius? Use C = (F - 32) * 5 / 9.",
        final, 9*(final+drop) == 5*(f-32))

    gross, tare, boxes = pick(15, 30), pick(1, 4), pick(3, 8)
    grams = (gross-tare) * boxes * 1000
    add("unit_conversion", f"Each of {boxes} full crates weighs {gross} kg including the empty "
        f"crate weighing {tare} kg. What is the total weight of the contents in grams?", grams, grams + 1000*tare*boxes == gross*1000*boxes)
    return rows


def questions(seed):
    from verifier.m4_tasks import tasks

    suffix = " Respond with just the integer, no units."
    rows = []
    for task in tasks():
        if task["kind"] == "math":
            if not task["prompt"].endswith(suffix):
                raise ValueError("unexpected original instructions")
            rows.append(dict(id=task["id"], group="original", label=task["answer"],
                             prompt=task["prompt"].removesuffix(suffix) + INSTRUCTIONS))
    if len(rows) != 8 or [r["label"] for r in rows] != [100, 24, 720, 132, 82, 200, 48, 176]:
        raise ValueError("original task set changed")
    return rows + seeded(seed)


def grade(text, label):
    # No fallback to the last number in the reasoning. Reject multiple markers.
    line = text.rstrip("\r\n").split("\n")[-1]
    match = re.fullmatch(r"#### (-?[0-9]+)", line)
    value = int(match[1]) if match and text.count("####") == 1 else None
    return dict(parsed=value, format_valid=value is not None, passed=value == label)


def candidate(model, prompt, stops):
    import torch

    model.allocate(1, len(prompt) + BUDGET)
    x = torch.tensor([prompt], device=model.device, dtype=torch.long)
    answer = []
    for _ in range(BUDGET):
        logits = model.forward(x)
        if logits.shape != (1, 151936) or not torch.isfinite(logits).all():
            raise ValueError("invalid candidate logits")
        x = logits.argmax(-1, keepdim=True)
        answer.append(x.item())
        if answer[-1] in stops:
            break
    return answer


def summary(rows):
    return dict(total=len(rows), correct=sum(r["passed"] for r in rows),
                accuracy=sum(r["passed"] for r in rows)/len(rows),
                format_valid=sum(r["format_valid"] for r in rows),
                truncated=sum(not r["stopped"] for r in rows))


def evaluate(args, locks):
    import torch
    from transformers import AutoTokenizer

    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    suite = questions(args.seed)
    tok = AutoTokenizer.from_pretrained(str(args.path), local_files_only=True)
    eos = json.loads((args.path/"generation_config.json").read_text())["eos_token_id"]
    stops = set(eos if isinstance(eos, list) else [eos]) | {tok.eos_token_id}
    prompts = [tok.apply_chat_template([dict(role="user", content=t["prompt"])],
               tokenize=True, add_generation_prompt=True) for t in suite]
    if args.mode == "reference":
        from verifier.m4_reference import Decoder

        answers = Decoder(args.path).answer(prompts, stops, BUDGET)
    else:
        from mxfp4_infer import Model

        model = Model(args.path, offload=args.mode == "offload", cache_slots=16)
        answers = (candidate(model, seq, stops) for seq in prompts)
    records = []
    for task, prompt, answer in zip(suite, prompts, answers, strict=True):
        if not 0 < len(answer) <= BUDGET or not stops.isdisjoint(answer[:-1]):
            raise ValueError("invalid generation length or early EOS")
        stopped = answer[-1] in stops
        if not stopped and len(answer) != BUDGET:
            raise ValueError("completion ended before EOS or token budget")
        text = tok.decode(answer[:-1] if stopped else answer, skip_special_tokens=False,
                          clean_up_tokenization_spaces=False)
        result = grade(text, task["label"])
        records.append(dict(**task, prompt_ids=prompt, ids=answer, text=text,
                            stopped=stopped, **result))
        print(task["id"], result, flush=True)
    torch.xpu.synchronize()
    stats = {g: summary([r for r in records if g == "all" or r["group"] == g])
             for g in ("original", "seeded", "all")}
    data = dict(suite="supplemental_math", seed=args.seed, mode=args.mode,
                budget=BUDGET, eos_ids=sorted(stops), hashes=locks,
                device=torch.xpu.get_device_name(0), torch=torch.__version__,
                complete=True, records=records, summary=stats)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(stats, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("mode", choices=("reference", "resident", "offload"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("reference requires assertions")
    locks = {}
    for name in ("scripts/M4_MATH.sha256", "verifier/M4_VERIFIER.sha256",
                 "verifier/M3_VERIFIER.sha256", "verifier/M2B_VERIFIER.sha256",
                 "verifier/M2_VERIFIER.sha256", "verifier/VERIFIER.sha256"):
        subprocess.run(["sha256sum", "-c", name], check=True)
        locks[name] = hashlib.sha256(Path(name).read_bytes()).hexdigest()

    import torch
    with torch.inference_mode(), torch.xpu.stream(torch.xpu.Stream()):
        evaluate(args, locks)


if __name__ == "__main__":
    main()
