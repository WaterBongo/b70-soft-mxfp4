"""Greedy prompt lookup with one grouped target forward per draft."""

import torch


class Lookup:
    """Index prompt and generated n-grams, retaining the latest observed successor."""

    def __init__(self, ids, width=8):
        self.history = []
        self.after = {}
        self.width = width
        self.extend(ids)

    def extend(self, ids):
        for token in ids:
            end = len(self.history)
            for n in range(1, min(self.width, end) + 1):
                self.after[tuple(self.history[end-n:])] = end
            self.history.append(token)

    def draft(self, limit):
        if limit:
            for n in range(min(self.width, len(self.history)), 0, -1):
                start = self.after.get(tuple(self.history[-n:]))
                if start is not None:
                    # Avoid long guesses on weak unigram matches.
                    return self.history[start:start + (limit if n > 1 else 1)]
        return []


@torch.inference_mode()
def decode(model, prompt_ids, first_token, steps, k, *, on_tokens=None, stops=()):
    """Consume the pending token after prefill and return up to steps new tokens.

    On return the last emitted token is still pending, as for greedy decoding.
    Only accepted inputs enter the live KV range. A rejected draft token is
    replaced with the target's prediction, never with another draft token.
    """
    model._check_stream()
    if (k not in (4, 8) or steps < 0 or first_token.shape != (1, 1)
            or first_token.dtype != torch.long or first_token.device != model.device
            or model.position != len(prompt_ids) or model.position + steps > model.capacity):
        raise ValueError("expected one prefilled sequence, available KV space and k=4 or 8")
    if any(layer.engine is not None or not layer.fused for layer in model.layers):
        raise ValueError("speculation requires the fused resident Qwen3 target")
    pending = first_token
    first = pending.item()
    index = Lookup([*prompt_ids, first])
    output, transcript = [], []
    while first not in stops and len(output) < steps:
        start = model.position
        draft = index.draft(min(k, steps-len(output)-1))
        if draft:
            inputs = pending.new_tensor([[index.history[-1], *draft]])
            y = model.forward(inputs, all_logits=True)
            preds = y.argmax(-1)[0].tolist()
        else:
            preds = [model.forward(pending).argmax(-1).item()]
        accepted = 0
        emitted = []
        for i, token in enumerate(preds):
            emitted.append(token)
            hit = i < len(draft) and token == draft[i]
            accepted += int(hit)
            if not hit or token in stops:
                break
        if model.position != start + len(emitted):
            model.rewind(start + len(emitted))
        output.extend(emitted)
        index.extend(emitted)
        transcript.append(dict(proposed=draft, accepted=accepted, emitted=emitted,
                               position=model.position, replayed=0 if draft else 1))
        if on_tokens is not None:
            on_tokens(emitted)
        if emitted[-1] in stops:
            break
        pending = pending.new_tensor([[emitted[-1]]])
    return first_token.new_tensor([output]), transcript
