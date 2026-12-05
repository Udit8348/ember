#!/usr/bin/env python3
"""Train a tiny decoder on original synthetic completions for the Ember demo."""

import argparse
import json
from pathlib import Path
import struct

import torch
from torch import nn
from torch.nn import functional as F

BOS, EOS = 256, 257
CONTEXT, WIDTH, HEADS, HIDDEN, LAYERS = 128, 32, 4, 64, 2
PIECES = (
    "Tools:", "Tool:", "User:", "Assistant:", "arguments", "isError",
    "result", "false", "Hello", "The", "sum",
)


def make_merges():
    ranks = {}
    for piece in PIECES:
        left, *remaining = piece.encode("utf-8")
        for right in remaining:
            pair = (left, right)
            left = ranks.setdefault(pair, EOS + 1 + len(ranks))
    return ranks


def encode(text, merges):
    tokens = list(text.encode("utf-8"))
    while True:
        matches = {
            pair: merges[pair]
            for pair in zip(tokens, tokens[1:])
            if pair in merges
        }
        if not matches:
            return tokens
        pair = min(matches, key=matches.__getitem__)
        merged = []
        i = 0
        while i < len(tokens):
            if tuple(tokens[i:i + 2]) == pair:
                merged.append(matches[pair])
                i += 2
            else:
                merged.append(tokens[i])
                i += 1
        tokens = merged


def examples():
    yield ("say hello",), "Hello!"
    yield ("Tools: add\nUser: say hello\nAssistant: ",), "Hello!"
    for a, b in ((2, 3), (7, 4), (1, 8), (6, 6)):
        prompt = f"Tools: add\nUser: add {a} and {b}\nAssistant: "
        call = json.dumps({"tool": "add", "arguments": {"a": a, "b": b}}, separators=(",", ":"))
        result = json.dumps({"isError": False, "result": str(a + b)}, separators=(",", ":"))
        yield (prompt,), call
        yield (prompt, call, f"\nTool: {result}\nAssistant: "), f"The sum is {a + b}."


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention_norm = nn.RMSNorm(WIDTH, eps=1e-5)
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH, bias=False)
        self.attention_output = nn.Linear(WIDTH, WIDTH, bias=False)
        self.feed_forward_norm = nn.RMSNorm(WIDTH, eps=1e-5)
        self.up = nn.Linear(WIDTH, HIDDEN, bias=False)
        self.down = nn.Linear(HIDDEN, WIDTH, bias=False)

    def forward(self, x):
        batch, length, _ = x.shape
        q, k, v = (
            t.reshape(batch, length, HEADS, WIDTH // HEADS).transpose(1, 2)
            for t in self.qkv(self.attention_norm(x)).chunk(3, dim=-1)
        )
        output = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.attention_output(output.transpose(1, 2).reshape(batch, length, WIDTH))
        return x + self.down(F.silu(self.up(self.feed_forward_norm(x))))


class Decoder(nn.Module):
    def __init__(self, vocabulary):
        super().__init__()
        self.tokens = nn.Embedding(vocabulary, WIDTH)
        self.positions = nn.Embedding(CONTEXT, WIDTH)
        self.blocks = nn.ModuleList(Block() for _ in range(LAYERS))
        self.norm = nn.RMSNorm(WIDTH, eps=1e-5)
        nn.init.normal_(self.tokens.weight, std=0.12)
        nn.init.normal_(self.positions.weight, std=0.12)

    def forward(self, tokens):
        x = self.tokens(tokens) + self.positions(torch.arange(tokens.shape[1]))
        for block in self.blocks:
            x = block(x)
        return F.linear(self.norm(x), self.tokens.weight)

    def checkpoint_tensors(self):
        yield self.tokens.weight
        yield self.positions.weight
        for block in self.blocks:
            yield block.attention_norm.weight
            yield block.qkv.weight
            yield block.attention_output.weight
            yield block.feed_forward_norm.weight
            yield block.up.weight
            yield block.down.weight
        yield self.norm.weight


def training_batch(encoded):
    length = max(len(prefix) + len(completion) - 1 for prefix, completion in encoded)
    if length > CONTEXT:
        raise ValueError("training sequence exceeds the model context")
    inputs = torch.full((len(encoded), length), EOS, dtype=torch.long)
    targets = torch.full_like(inputs, -100)
    for i, (prefix, completion) in enumerate(encoded):
        sequence = prefix + completion
        inputs[i, :len(sequence) - 1] = torch.tensor(sequence[:-1])
        targets[i, len(prefix) - 1:len(sequence) - 1] = torch.tensor(completion)
    return inputs, targets


@torch.inference_mode()
def verify_rollouts(model, encoded):
    for prefix, completion in encoded:
        tokens = prefix.copy()
        for expected in completion:
            next_token = int(model(torch.tensor([tokens]))[0, -1].argmax())
            if next_token != expected:
                raise RuntimeError(f"greedy rollout expected token {expected}, got {next_token}")
            tokens.append(next_token)


def save_checkpoint(path, model, vocabulary):
    with path.open("wb") as checkpoint:
        checkpoint.write(b"EMBER001")
        checkpoint.write(struct.pack("<6I", vocabulary, CONTEXT, WIDTH, HEADS, HIDDEN, LAYERS))
        for tensor in model.checkpoint_tensors():
            values = tensor.detach().flatten().tolist()
            checkpoint.write(struct.pack(f"<{len(values)}f", *values))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parents[1] / "examples")
    args = parser.parse_args()

    torch.set_num_threads(1)
    torch.manual_seed(17)
    merges = make_merges()
    vocabulary = EOS + 1 + len(merges)
    encoded = []
    for prompt_segments, target in examples():
        # The runtime appends each observation to the current KV cache.
        prefix = [BOS]
        for segment in prompt_segments:
            prefix.extend(encode(segment, merges))
        encoded.append((prefix, [*encode(target, merges), EOS]))
    inputs, targets = training_batch(encoded)
    model = Decoder(vocabulary)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.01)
    for _ in range(350):
        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        loss.backward()
        optimizer.step()

    verify_rollouts(model.eval(), encoded)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    ranks = "".join(f"{left} {right}\n" for left, right in merges)
    (args.output_dir / "demo.merges").write_text("# Ranked token-ID pairs for demo.ember\n" + ranks, encoding="utf-8")
    save_checkpoint(args.output_dir / "demo.ember", model, vocabulary)
    print(f"Verified {len(encoded)} greedy completions. Final loss {loss.item():.4f}.")


if __name__ == "__main__":
    main()
