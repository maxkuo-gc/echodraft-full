"""Transcribe audio on Apple Silicon with Qwen3-ASR and its EchoDraft-Full head; compare time and text with and without it.

    pip install mlx-qwen3-asr opencc-python-reimplemented
    python mlx_try.py audio.wav --model path/to/qwen3-asr-mlx --draft path/to/this/folder

--model is the 8-bit MLX version of the Qwen3-ASR checkpoint the head was trained for.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, NamedTuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_qwen3_asr.audio import compute_features, load_audio
from mlx_qwen3_asr.chunking import split_audio_into_chunks
from mlx_qwen3_asr.decoder import KVCache, _create_causal_mask, _create_causal_mask_with_prefix
from mlx_qwen3_asr.load_models import load_model
from mlx_qwen3_asr.tokenizer import Tokenizer, parse_asr_output

from alignment import ENDS, ROOM, Branch, Clock, DraftPlan, Script, agree, collapse, looping

MAX_NEW = 256
SAMPLE_RATE = 16000


class Result(NamedTuple):
    tokens: list[int]
    passes: int  # how often Qwen ran, the prompt included
    seconds: float  # from samples to tokens


class Joined:
    """Several quantized linear layers with the same input, multiplied in one go. The layers keep views of the weights."""

    def __init__(self, layers: list[nn.QuantizedLinear]) -> None:
        self.group_size, self.bits = layers[0].group_size, layers[0].bits
        names = ("weight", "scales", "biases")
        self.parts = [mx.concatenate([getattr(layer, name) for layer in layers]) for name in names]
        mx.eval(self.parts)
        ends = np.cumsum([layer.weight.shape[0] for layer in layers]).tolist()
        self.cuts = ends[:-1]
        for layer, start, end in zip(layers, [0, *ends[:-1]], ends, strict=True):
            for name, part in zip(names, self.parts, strict=True):
                setattr(layer, name, part[start:end])
            mx.eval([getattr(layer, name) for name in names])

    def __call__(self, x: mx.array) -> list[mx.array]:
        y = mx.quantized_matmul(x, *self.parts, transpose=True, group_size=self.group_size, bits=self.bits)
        return mx.split(y, self.cuts, axis=-1)  # type: ignore[no-any-return]


class Qwen:
    """Qwen3-ASR run layer by layer, because the head reads the states after one of the middle layers."""

    def __init__(self, folder: str, dtype: Any = mx.float16) -> None:
        self.model, _ = load_model(folder, dtype=dtype)
        self.tokenizer, self.dtype = Tokenizer(folder), dtype
        self.lm = self.model.model
        self.embed = self.lm.embed_tokens  # quantized, also the output matrix
        self.theta = float(self.lm.rotary_emb.base)
        layers = self.lm.layers
        self.qkv = [Joined([m.self_attn.q_proj, m.self_attn.k_proj, m.self_attn.v_proj]) for m in layers]
        self.gate_up = [Joined([m.mlp.gate_proj, m.mlp.up_proj]) for m in layers]

    def prompt(self, wav: np.ndarray) -> tuple[mx.array, int, int]:
        """The prompt as input vectors, the position of the first audio frame and the number of frames."""
        mel, lengths = compute_features(wav)
        audio, _ = self.model.audio_tower(mel.astype(self.dtype), lengths)
        frames = int(audio.shape[1])
        tokens = self.tokenizer.build_prompt_tokens(frames)
        ids, pad = mx.array([tokens]), self.model.audio_token_id
        return (
            self.model._inject_audio_features(self.embed(ids), audio, ids == pad),
            tokens.index(pad),
            frames,
        )

    def forward(
        self,
        x: mx.array,
        cache: KVCache,
        keep: int = 0,
        positions: mx.array | None = None,
        mask: mx.array | None = None,
    ) -> tuple[mx.array, mx.array | None]:
        """Read x (1, n, width). Returns the normed last layer and the states after layer `keep`.

        positions and mask belong together and are needed when x holds several continuations of the same text.
        """
        _, n, _ = x.shape
        at, kept = cache.offset, None
        if positions is None and n > 1:
            mask = (
                _create_causal_mask(n, x.dtype)
                if at == 0
                else _create_causal_mask_with_prefix(seq_len=n, prefix_len=at, dtype=x.dtype)
            )
        for i, layer in enumerate(self.lm.layers):
            a = layer.self_attn
            heads, kv_heads, dim = a.num_heads, a.num_kv_heads, a.head_dim
            q, k, v = self.qkv[i](layer.input_layernorm(x))
            q = self._rope(a.q_norm(q.reshape(1, n, heads, dim)), at, positions)
            k = self._rope(a.k_norm(k.reshape(1, n, kv_heads, dim)), at, positions)
            k, v = cache.update(k, v.reshape(1, n, kv_heads, dim).transpose(0, 2, 1, 3), i)
            y = mx.fast.scaled_dot_product_attention(q, k, v, scale=dim**-0.5, mask=mask)
            x = x + a.o_proj(y.transpose(0, 2, 1, 3).reshape(1, n, -1))
            gate, up = self.gate_up[i](layer.post_attention_layernorm(x))
            x = x + layer.mlp.down_proj(nn.silu(gate) * up)
            if i + 1 == keep:
                kept = x
            if i in (3, 13):
                mx.async_eval(x)  # let the GPU start while the rest of the graph is still being built
        return self.lm.norm(x), kept

    def _rope(self, x: mx.array, at: int, positions: mx.array | None) -> mx.array:
        """x (1, n, heads, dim) to (1, heads, n, dim), rotated by its position."""
        _, n, heads, dim = x.shape

        def rotate(y: mx.array, offset: Any) -> mx.array:
            return mx.fast.rope(y, dim, traditional=False, base=self.theta, scale=1.0, offset=offset)

        if positions is None:
            return rotate(x.transpose(0, 2, 1, 3), at)
        return rotate(x.reshape(n, heads, 1, dim), positions).reshape(1, n, heads, dim).transpose(0, 2, 1, 3)

    def choose(self, last: mx.array) -> mx.array:
        return mx.argmax(self.model.lm_head(last), axis=-1)


class Head:
    """EchoDraft-Full: two blocks that see all frames at once, then a CTC output scored with Qwen's own embedding."""

    def __init__(self, folder: Path, qwen: Qwen, bits: int = 8) -> None:
        self.config = json.loads((folder / "config.json").read_text())
        w = mx.load(str(folder / "model.safetensors"))
        self.ids = np.array(w.pop("vocab_ids")).astype(np.int32)
        self.index = {token: i for i, token in enumerate(self.ids.tolist())}
        self.embed, rows = qwen.embed, mx.array(self.ids)
        self.words = tuple(p[rows] for p in (self.embed.weight, self.embed.scales, self.embed.biases))
        self.linear: dict[str, tuple[mx.array, ...]] = {}
        groups = {"qkv": ("q", "k", "v"), "o": ("o",), "gate_up": ("gate", "up"), "down": ("down",)}
        for i in range(self.config["blocks"]):
            for name, parts in groups.items():
                joined = mx.concatenate([w.pop(f"blocks.{i}.{p}.weight") for p in parts])
                self.linear[f"{i}.{name}"] = mx.quantize(joined, group_size=64, bits=bits)
        self.bits, self.w = bits, w
        mx.eval(self.words, self.linear, self.w)

    def _score(self, x: mx.array, rows: tuple[mx.array, ...]) -> mx.array:
        return mx.quantized_matmul(
            x, *rows, transpose=True, group_size=self.embed.group_size, bits=self.embed.bits
        )

    def __call__(self, states: mx.array) -> tuple[mx.array, ...]:
        """states (1, frames, width). Builds the graph only: the best two tokens, their scores with blank, all scores."""
        c, w = self.config, self.w
        heads, kv_heads, dim = c["heads"], c["kv_heads"], c["head_dim"]

        def norm(x: mx.array, name: str) -> mx.array:
            return mx.fast.rms_norm(x, w[f"{name}.weight"], c["eps"])

        def linear(x: mx.array, name: str) -> mx.array:
            return mx.quantized_matmul(x, *self.linear[name], transpose=True, group_size=64, bits=self.bits)

        def rope(x: mx.array) -> mx.array:
            return mx.fast.rope(
                x.transpose(0, 2, 1, 3), dim, traditional=False, base=c["rope_theta"], scale=1.0, offset=0
            )

        x = norm(states, "inp")
        _, frames, _ = x.shape
        for i in range(c["blocks"]):
            b = f"blocks.{i}"
            q, k, v = mx.split(
                linear(norm(x, f"{b}.n1"), f"{i}.qkv"), [heads * dim, (heads + kv_heads) * dim], axis=-1
            )
            q = rope(norm(q.reshape(1, frames, heads, dim), f"{b}.qn"))
            k = rope(norm(k.reshape(1, frames, kv_heads, dim), f"{b}.kn"))
            v = v.reshape(1, frames, kv_heads, dim).transpose(0, 2, 1, 3)
            y = mx.fast.scaled_dot_product_attention(q, k, v, scale=dim**-0.5)
            x = x + linear(y.transpose(0, 2, 1, 3).reshape(1, frames, -1), f"{i}.o")
            gate, up = mx.split(linear(norm(x, f"{b}.n2"), f"{i}.gate_up"), 2, axis=-1)
            x = x + linear(nn.silu(gate) * up, f"{i}.down")
        x = norm(x, "out")[0]
        blank, scores = x @ w["blank"] + w["bias"], self._score(x, self.words)
        first = mx.argmax(scores, axis=-1, keepdims=True)
        rest = mx.put_along_axis(scores, first, mx.array(-np.inf, scores.dtype), -1)
        second = mx.argmax(rest, axis=-1, keepdims=True)
        top = mx.concatenate([first, second], -1)
        best = mx.concatenate([mx.take_along_axis(scores, top, -1), blank[:, None]], -1).astype(mx.float32)
        return top, best, scores, x

    def plan(self, out: tuple[mx.array, ...], han: set[int], script: Script | None) -> DraftPlan:
        """Turn the output of the head into the draft and everything needed to continue it after an error."""
        top, best, scores, x = out
        mx.eval(top, best, scores)
        ids = np.concatenate([self.ids[np.array(top)], np.full((top.shape[0], 1), -1, np.int32)], 1)
        values = np.array(best)
        order = np.argsort(-values, axis=1, kind="stable")
        order[values[:, 2] >= values[:, :2].max(1)] = [2, 0, 1]  # blank wins a tie
        blank = values[:, 2]
        ids, values = np.take_along_axis(ids, order, 1), np.take_along_axis(values, order, 1)
        peak, table = values[:, 0], np.array(scores, copy=False)

        def column(token: int) -> np.ndarray:
            if token in self.index:
                return table[:, self.index[token]].astype(np.float64) - peak
            rows = tuple(
                p[token : token + 1] for p in (self.embed.weight, self.embed.scales, self.embed.biases)
            )
            return np.array(self._score(x, rows)[:, 0].astype(mx.float32)).astype(np.float64) - peak

        tokens, starts, edits = collapse(ids, np.exp(values - values[:, :1]))
        clock = Clock(blank - peak, script.column(column) if script else column)
        return DraftPlan(tokens, starts, edits, clock, not han.isdisjoint(tokens), script)


def check(qwen: Qwen, last: int, branches: list[Branch], cache: KVCache) -> list[int]:
    """Qwen reads the last token and all branches in one pass. Returns what it would write after each of them."""
    at, tokens = cache.offset, [last, *(t for b in branches for t in b.own)]
    n, x = len(tokens), qwen.embed(mx.array([tokens]))
    if len(branches) == 1:
        states, _ = qwen.forward(x, cache)
        return qwen.choose(states[0]).tolist()  # type: ignore[no-any-return]
    mask = np.full((n, at + n), -np.inf, np.float16)
    mask[:, : at + 1] = 0  # everything so far, the last token included
    positions, row = [0], 1
    for b in branches:  # a branch sees the tokens it shares with the main one, and itself
        size = len(b.own)
        mask[row : row + size, at + 1 : at + 1 + b.shared] = 0
        mask[row : row + size, at + row : at + row + size][np.tril_indices(size)] = 0
        positions += range(b.shared + 1, b.shared + size + 1)
        row += size
    where = mx.array([at + p for p in positions], dtype=mx.int32)
    states, _ = qwen.forward(x, cache, positions=where, mask=mx.array(mask)[None, None].astype(x.dtype))
    return qwen.choose(states[0]).tolist()  # type: ignore[no-any-return]


def decode(
    qwen: Qwen,
    wav: np.ndarray,
    head: Head | None = None,
    han: set[int] = frozenset(),
    script: Script | None = None,
) -> Result:  # type: ignore[assignment]
    """Greedy decoding. With `head` the result is the same up to rounding: Qwen decides every token."""
    begin = time.perf_counter()
    x, first_frame, frames = qwen.prompt(wav)
    cache = KVCache(len(qwen.lm.layers), max_seq_len=x.shape[1] + MAX_NEW + ROOM + 8)
    last, states = qwen.forward(x, cache, head.config["layer"] if head else 0)
    token = qwen.choose(last[0, -1:])
    mx.async_eval(token)
    out = head(states[:, first_frame : first_frame + frames]) if head and states is not None else ()
    mx.async_eval(*out)
    written, passes = token.tolist(), 1
    if written[0] in ENDS:
        return Result([], passes, time.perf_counter() - begin)
    plan = head.plan(out, han, script) if head else None
    while len(written) < MAX_NEW:
        branches = plan.branches() if plan else []
        at, sent = cache.offset, sum(len(b.own) for b in branches)
        choices = check(qwen, written[-1], branches or [Branch(0, [], 0, 0)], cache)
        passes += 1
        won, kept, begins, row = 0, 0, 1, 1
        for i, b in enumerate(branches):
            follows = choices[: b.shared + 1] + choices[row : row + len(b.own) - 1]
            n = agree(branches[0].own[: b.shared] + b.own, follows)
            if i == 0 or n > kept:
                won, kept, begins = i, n, row
            row += len(b.own)
        new, position = [], 0
        if branches:
            b = branches[won]
            own = kept - b.shared  # accepted tokens that are not shared with the main branch
            position = begins + own - 1 if own > 0 else kept
            new = (branches[0].own[: b.shared] + b.own)[:kept]
            if won and own > 0:  # move the keys and values of this branch behind the shared ones
                for layers in (cache.keys, cache.values):
                    for part in layers:
                        source = part[..., at + begins : at + begins + own, :]
                        part[..., at + 1 + b.shared : at + 1 + kept, :] = source
        new.append(choices[position])
        cache.trim(sent - kept)
        end = next((i for i, t in enumerate(new) if t in ENDS), None)
        stop = end is not None
        for t in new[:end]:
            written.append(t)
            if looping(written):
                stop = True
                break
        if stop:
            break
        if plan:
            plan.settle(branches, won, kept, written[1:])
    return Result(written[:MAX_NEW], passes, time.perf_counter() - begin)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("audio", type=Path)
    parser.add_argument("--model", required=True, help="the MLX version of Qwen3-ASR, a folder")
    parser.add_argument("--draft", type=Path, default=Path(__file__).parent, help="the folder with the head")
    args = parser.parse_args()
    qwen = Qwen(args.model)
    head = Head(args.draft, qwen)
    han = set(json.loads((args.draft / "han_ids.json").read_text()))
    script = Script(qwen.tokenizer.encode, qwen.tokenizer.decode) if head.config.get("mixed_script") else None
    samples = np.asarray(load_audio(str(args.audio)), np.float32)
    pieces = [np.asarray(piece, np.float32) for piece, _ in split_audio_into_chunks(samples, sr=SAMPLE_RATE)]
    for _ in range(2):  # warm up
        decode(qwen, pieces[0])
        decode(qwen, pieces[0], head, han, script)
    plain = [decode(qwen, p) for p in pieces]
    fast = [decode(qwen, p, head, han, script) for p in pieces]
    for name, results in (("without the draft", plain), ("with the draft", fast)):
        seconds, passes = sum(r.seconds for r in results), sum(r.passes for r in results)
        print(f"{name:>17}: {seconds:6.2f} s from samples to text, Qwen ran {passes} times")
    same = sum(a.tokens == b.tokens for a, b in zip(plain, fast, strict=True))
    print(f"pieces with identical tokens: {same} of {len(pieces)}")
    print("\n".join(parse_asr_output(qwen.tokenizer.decode(r.tokens))[1] for r in fast))


if __name__ == "__main__":
    main()
