"""Train an EchoDraft-Full head for your own Qwen3-ASR checkpoint. No transcripts are needed: it learns what Qwen writes.

    MODEL=path/or/name/of/your/qwen3-asr
    qwen3-asr-draft label    --model $MODEL --audio audio --out labels
    qwen3-asr-draft features --model $MODEL --labels labels --out features
    python train.py          --model $MODEL --features features --out my-draft

The first two commands come from the echodraft package. Qwen is loaded once to copy its last layers and its embedding, and
is not in GPU memory during training: 8 GB are enough for both sizes.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ASR_TEXT, END = 151704, 151645
LAYER = 21  # the head reads what this layer of Qwen's decoder leaves at the audio positions
HERE = Path(__file__).parent


@dataclass(frozen=True)
class Recipe:
    epochs: int = 10
    blocks: int = 2
    frames: int = 2048  # padded frames in a batch at most
    pool: int = 8  # shards in memory at a time; batches are made and shuffled within them
    lr: float = 3e-4
    warmup: int = 200
    dropout: float = 0.1
    masks: int = 2  # stretches of audio states hidden in every segment, each up to 8 frames or a tenth of it
    vocab: int = 32768  # tokens the finished head can write
    seed: int = 0


class Block(nn.Module):
    """Shaped like one of Qwen's decoder layers, so it can start as a copy, but every frame sees the whole segment."""

    NAMES = {  # noqa: RUF012
        "q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj", "o": "self_attn.o_proj",
        "gate": "mlp.gate_proj", "up": "mlp.up_proj", "down": "mlp.down_proj",
        "n1": "input_layernorm", "n2": "post_attention_layernorm", "qn": "self_attn.q_norm", "kn": "self_attn.k_norm",
    }  # fmt: skip

    def __init__(self, layer: dict[str, torch.Tensor], theta: float, dropout: float) -> None:
        super().__init__()
        self.dim = layer["self_attn.q_norm.weight"].shape[0]
        self.theta, self.dropout = theta, dropout
        for name, source in self.NAMES.items():
            weight = layer[f"{source}.weight"].float()
            module = (
                nn.RMSNorm(len(weight), 1e-6) if weight.dim() == 1 else nn.Linear(*weight.T.shape, bias=False)
            )
            module.weight = nn.Parameter(weight.clone())
            setattr(self, name, module)

    def rope(self, x: torch.Tensor) -> torch.Tensor:
        turn = 1 / self.theta ** (torch.arange(0, self.dim, 2, device=x.device).float() / self.dim)
        angle = torch.arange(x.shape[2], device=x.device)[:, None].float() * turn
        angle = torch.cat([angle, angle], -1)
        a, b = x.chunk(2, -1)
        return (x * angle.cos() + torch.cat([-b, a], -1) * angle.sin()).to(x.dtype)

    def forward(self, x: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
        batch, frames, _ = x.shape
        h = self.n1(x)
        q = self.rope(self.qn(self.q(h).view(batch, frames, -1, self.dim)).transpose(1, 2))
        k = self.rope(self.kn(self.k(h).view(batch, frames, -1, self.dim)).transpose(1, 2))
        v = self.v(h).view(batch, frames, -1, self.dim).transpose(1, 2)
        repeat = q.shape[1] // k.shape[1]
        k, v = k.repeat_interleave(repeat, 1), v.repeat_interleave(repeat, 1)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=real[:, None, None])
        x = x + F.dropout(self.o(y.transpose(1, 2).reshape(batch, frames, -1)), self.dropout, self.training)
        h = self.n2(x)
        return x + F.dropout(self.down(F.silu(self.gate(h)) * self.up(h)), self.dropout, self.training)


class Head(nn.Module):
    def __init__(
        self, width: int, layers: list[dict[str, torch.Tensor]], theta: float, dropout: float
    ) -> None:
        super().__init__()
        self.dropout = dropout
        self.inp = nn.RMSNorm(width, 1e-6)
        self.blocks = nn.ModuleList(Block(layer, theta, dropout) for layer in layers)
        self.out = nn.RMSNorm(width, 1e-6)
        self.blank, self.bias = nn.Parameter(torch.zeros(width)), nn.Parameter(torch.zeros(()))

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        real = torch.arange(x.shape[1], device=x.device)[None] < lengths[:, None]
        x = F.dropout(self.inp(x), self.dropout, self.training)
        for block in self.blocks:
            x = block(x, real)
        return self.out(x)  # type: ignore[no-any-return]

    def scores(self, x: torch.Tensor, words: torch.Tensor) -> torch.Tensor:
        """Blank first, then one score per token, with Qwen's own embedding as the output matrix."""
        return torch.cat([(x @ self.blank)[..., None] + self.bias, x @ words.T], -1)


@dataclass
class Segment:
    shard: int
    first: int  # its first frame in the shard
    frames: int
    text: list[int]  # what Qwen wrote, as classes of the head


def text_of(tokens: list[int]) -> list[int]:
    """Qwen writes "language Chinese<asr_text>" first and an end token last. The head learns what is in between."""
    if ASR_TEXT in tokens:
        tokens = tokens[tokens.index(ASR_TEXT) + 1 :]
    return tokens[:-1] if tokens and tokens[-1] == END else tokens


class Shards:
    """The files `qwen3-asr-draft features` wrote. Only the states after layer 21 and the tokens are read."""

    def __init__(self, files: list[tuple[Path, str]], width: int) -> None:
        self.files, self.width = files, width

    def tokens(self, shard: int) -> list[tuple[int, list[int]]]:
        """The number of frames and the tokens of every segment."""
        folder, name = self.files[shard]
        index = json.loads((folder / f"{name}.index.json").read_text())
        flat = np.fromfile(folder / f"{name}.tokens.i64", np.int64)
        ends = np.cumsum([entry[2] for entry in index])
        return [
            (entry[1], part.tolist())
            for entry, part in zip(index, np.split(flat, ends[:-1]), strict=True)
        ]  # fmt: skip

    def states(self, shard: int) -> np.ndarray:
        folder, name = self.files[shard]
        return np.fromfile(folder / f"{name}.deep.f16", np.float16).reshape(-1, self.width)

    def segments(self, classes: dict[int, int]) -> tuple[list[list[Segment]], int]:
        """The segments of every shard, and how many were left out: no text, or too many tokens for CTC."""
        out, skipped = [], 0
        for shard in range(len(self.files)):
            first, kept = 0, []
            for frames, tokens in self.tokens(shard):
                text = [classes[t] for t in text_of(tokens) if t in classes]
                if text and len(text) + sum(a == b for a, b in pairwise(text)) <= frames:
                    kept.append(Segment(shard, first, frames, text))
                else:
                    skipped += 1
                first += frames
            out.append(kept)
        return out, skipped


def batches(segments: list[Segment], frames: int, rng: random.Random) -> list[list[int]]:
    """Segments of similar length together, up to `frames` padded frames, in random order."""
    out: list[list[int]] = []
    now: list[int] = []
    for i in sorted(range(len(segments)), key=lambda i: (segments[i].frames, rng.random())):
        if now and segments[i].frames * (len(now) + 1) > frames:
            out.append(now)
            now = []
        now.append(i)
    out.append(now)
    rng.shuffle(out)
    return out


Plan = list[tuple[list[int], list[Segment], list[list[int]]]]


def plan_epoch(segments: list[list[Segment]], recipe: Recipe, rng: random.Random) -> Plan:
    """Which shards are in memory together, their segments, and the batches."""
    order = list(range(len(segments)))
    if recipe.pool < len(order):
        rng.shuffle(order)
    out = []
    for i in range(0, len(order), recipe.pool):
        shards = order[i : i + recipe.pool]
        pooled = [s for shard in shards for s in segments[shard]]
        out.append((shards, pooled, batches(pooled, recipe.frames, rng)))
    return out


def rate(step: int, steps: int, recipe: Recipe) -> float:
    if step < recipe.warmup:
        return recipe.lr * min(1, (step + 1) / recipe.warmup)
    done = min(1, (step - recipe.warmup) / max(1, steps - recipe.warmup))
    return recipe.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * done)))


def train(
    head: Head,
    words: torch.Tensor,
    segments: list[list[Segment]],
    shards: Shards,
    recipe: Recipe,
    out: Path,
    device: str,
) -> None:
    """words (classes - 1, width): Qwen's embedding of the tokens the head is trained on. Continues from out/latest.pt."""
    hide = random.Random(recipe.seed + 7)
    steps = recipe.epochs * sum(len(b) for *_, b in plan_epoch(segments, recipe, random.Random(0)))
    optimizer = torch.optim.AdamW(head.parameters(), recipe.lr, betas=(0.9, 0.98), weight_decay=0.01)
    latest, step, first = out / "latest.pt", 0, 0
    about = {**vars(recipe), "steps": steps}
    if latest.exists():
        state = torch.load(latest, map_location=device, weights_only=True)
        if state["about"] != about:
            raise SystemExit(f"{latest} is from a run with other settings or data; use another --out")
        head.load_state_dict(state["head"])
        optimizer.load_state_dict(state["optimizer"])
        step, first = state["step"], state["epoch"]
        torch.set_rng_state(state["rng"].cpu())
        if device == "cuda":
            torch.cuda.set_rng_state(state["cuda"].cpu())
        a, b, c = state["hide"]
        hide.setstate((a, tuple(b), c))
        print(f"continuing after epoch {first}")
    begin, before = time.monotonic(), step
    with ThreadPoolExecutor(1) as reader:

        def read(names: list[int]) -> dict[int, np.ndarray]:
            return {name: shards.states(name) for name in names}

        for epoch in range(first, recipe.epochs):
            plan = plan_epoch(segments, recipe, random.Random(recipe.seed * 1000 + epoch))
            total, count, waiting = 0.0, 0, reader.submit(read, plan[0][0])
            for n, (_, pooled, groups) in enumerate(plan):
                states = waiting.result()
                if n + 1 < len(plan):
                    waiting = reader.submit(read, plan[n + 1][0])
                for group in groups:
                    for part in optimizer.param_groups:
                        part["lr"] = rate(step, steps, recipe)
                    rows = [pooled[i] for i in group]
                    x = torch.zeros(len(rows), max(r.frames for r in rows), shards.width)
                    for i, r in enumerate(rows):
                        x[i, : r.frames] = torch.from_numpy(
                            states[r.shard][r.first : r.first + r.frames]
                        ).float()
                        for _ in range(recipe.masks):
                            size = hide.randint(0, min(8, r.frames // 10))
                            at = hide.randint(0, r.frames - size)
                            x[i, at : at + size] = 0
                    lengths = torch.tensor([r.frames for r in rows], device=device)
                    sizes = torch.tensor([len(r.text) for r in rows])
                    text = torch.tensor([t for r in rows for t in r.text])
                    with torch.autocast(device, torch.bfloat16, enabled=device == "cuda"):
                        h = head(x.to(device), lengths)
                    chances = head.scores(h.float(), words).log_softmax(-1).transpose(0, 1)
                    loss = F.ctc_loss(
                        chances,
                        text.to(device),
                        lengths,
                        sizes.to(device),
                        blank=0,
                        reduction="sum",
                        zero_infinity=True,
                    ) / int(sizes.sum())
                    if not math.isfinite(value := float(loss.detach())):
                        raise SystemExit(f"the loss is {value} at step {step}")
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                    optimizer.step()
                    step, total, count = step + 1, total + value, count + 1
                    if step - before == 50 or step % 500 == 0:
                        pace = (time.monotonic() - begin) / (step - before)
                        left = pace * (steps - step) / 3600
                        print(
                            f"step {step} of {steps}, loss {value:.3f}, {1000 * pace:.0f} ms a step, {left:.1f} h left",
                            flush=True,
                        )
            print(f"epoch {epoch + 1}: average loss {total / count:.4f}", flush=True)
            a, b, c = hide.getstate()
            state = {
                "about": about, "head": head.state_dict(), "optimizer": optimizer.state_dict(), "step": step, "epoch": epoch + 1,
                "rng": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state() if device == "cuda" else None, "hide": [a, list(b), c],
            }  # fmt: skip
            torch.save(state, latest.with_suffix(".partial"))
            latest.with_suffix(".partial").replace(latest)


@torch.inference_mode()
def same_tokens(
    head: Head, words: torch.Tensor, ids: list[int], shards: Shards, device: str
) -> tuple[int, float]:
    """On segments that were not trained on: how much of Qwen's text the draft gets right, by edit distance."""
    head.eval()
    wrong = total = count = 0
    for shard in range(len(shards.files)):
        states, first = shards.states(shard), 0
        for frames, tokens in shards.tokens(shard):
            x = torch.from_numpy(states[first : first + frames].copy()).to(device).float()[None]
            first += frames
            best = head.scores(head(x, torch.tensor([frames], device=device)), words)[0].argmax(-1).tolist()
            draft = [ids[c - 1] for i, c in enumerate(best) if c and (i == 0 or best[i - 1] != c)]
            text = text_of(tokens)
            row = list(range(len(text) + 1))
            for i, a in enumerate(draft, start=1):
                last, row = row, [i]
                for j, b in enumerate(text, start=1):
                    row.append(min(last[j] + 1, row[-1] + 1, last[j - 1] + (a != b)))
            wrong, total, count = wrong + row[-1], total + len(text), count + 1
    return count, 1 - wrong / max(1, total)


def save(head: Head, keep: list[int], out: Path, about: dict[str, Any]) -> None:
    """Write the folder that mlx_try.py and torch_try.py read. keep: the ids of the tokens it can write."""
    from safetensors.torch import save_file

    weights = {name: value.half().cpu().contiguous() for name, value in head.state_dict().items()}
    weights["vocab_ids"] = torch.tensor(keep, dtype=torch.int32)
    save_file(weights, out / "model.safetensors", metadata={"format": "pt"})
    block = head.blocks[0]
    config = {
        "model_type": "qwen3-asr-echodraft-full",
        "base_model": about["model"],
        "layer": LAYER,
        "blocks": len(head.blocks),
        "width": len(head.blank),
        "heads": block.q.out_features // block.dim,
        "kv_heads": block.k.out_features // block.dim,
        "head_dim": block.dim,
        "hidden": block.up.out_features,
        "eps": 1e-6,
        "rope_theta": block.theta,
        "vocab": len(keep),
        "mixed_script": about["mixed_script"],
        "dtype": "float16",
    }
    (out / "config.json").write_text(json.dumps(config, indent=1))
    for name in ("alignment.py", "mlx_try.py", "torch_try.py", "habit.json", "han_ids.json"):
        if (HERE / name).exists():
            shutil.copy(HERE / name, out / name)


def main() -> None:
    from qwen3_asr_draft.data import common_design, find_shards
    from qwen3_asr_draft.qwen import load_model
    from qwen3_asr_draft.teacher import claim, common_layer
    from qwen3_asr_draft.vocabulary import load_vocabulary, scored_tokens

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--model", required=True, help="the Qwen3-ASR checkpoint, a folder or a Hugging Face name"
    )
    parser.add_argument(
        "--features", type=Path, nargs="+", required=True, help="folders written by `features`"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--mixed-script", action="store_true", help="the model writes both Simplified and Traditional"
    )
    for name, value in vars(Recipe()).items():
        parser.add_argument(f"--{name}", type=type(value), default=value)
    args = parser.parse_args()
    recipe = Recipe(**{name: getattr(args, name) for name in vars(Recipe())})
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for folder in args.features:
        claim(folder, args.model)  # stops if the features were made with another model

    model = load_model(args.model, torch.float32).thinker.model
    if common_design(args.features) != "echodraft" or common_layer(args.features, len(model.layers)) != LAYER:
        raise SystemExit(
            f"the head reads layer {LAYER}; make the features without --design and --memory-layer"
        )
    layers = [
        {k: v.detach().clone() for k, v in x.state_dict().items()} for x in model.layers[-recipe.blocks :]
    ]
    embedding, theta = model.embed_tokens.weight.detach().clone(), float(model.config.rope_theta)
    del model

    shards = Shards(list(find_shards(args.features).values()), embedding.shape[1])
    counts = Counter(
        t for shard in range(len(shards.files)) for _, tokens in shards.tokens(shard) for t in tokens
    )
    ids = scored_tokens(load_vocabulary(args.model), counts)
    segments, skipped = shards.segments({t: i + 1 for i, t in enumerate(ids)})
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(recipe.seed)
    head = Head(embedding.shape[1], layers, theta, recipe.dropout).to(device)
    words = embedding[ids].to(device)
    size = sum(p.numel() for p in head.parameters()) / 1e6
    print(
        f"{sum(map(len, segments))} segments, {skipped} left out, {len(ids)} tokens, {size:.1f} M parameters",
        flush=True,
    )
    train(head, words, segments, shards, recipe, args.out, device)

    # The finished head keeps the tokens Qwen wrote most often; picking among fewer tokens takes less time.
    known = set(ids)
    often = [t for t, _ in counts.most_common() if t in known]
    keep = sorted([*often, *(t for t in ids if t not in counts)][: recipe.vocab])
    save(head, keep, args.out, {"model": args.model, "mixed_script": args.mixed_script})
    held = [(folder, "held") for folder in args.features if (folder / "held.index.json").exists()]
    if held:
        count, right = same_tokens(head, words, ids, Shards(held, shards.width), device)
        print(f"{count} segments that were held out: {100 * right:.1f}% of Qwen's tokens are in the draft")
    (args.out / "latest.pt").unlink()
    print(f"done: {args.out}")


if __name__ == "__main__":
    main()
