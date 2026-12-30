"""Transcribe audio on an NVIDIA GPU with Qwen3-ASR and its EchoDraft-Full head; compare time and text with and without it.

    uv pip install --torch-backend=auto "qwen3-asr-draft[vad] @ git+https://github.com/maxkuo-gc/echodraft" opencc-python-reimplemented
    python torch_try.py audio.wav --model Maxkuo/Qwen3-ASR-0.6B-zh-TW --draft path/to/this/folder

--model is the full-precision Qwen3-ASR checkpoint the head was trained for.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from qwen3_asr_draft.qwen import AUDIO, Cache, Decoder

from alignment import ENDS, ROOM, Branch, Clock, DraftPlan, Script, agree, collapse, looping

MAX_NEW = 256


class Result(NamedTuple):
    tokens: list[int]
    passes: int  # how often Qwen ran, the prompt included
    seconds: float  # from samples to tokens


class Head:
    """EchoDraft-Full: two blocks that see all frames at once, then a CTC output scored with Qwen's own embedding."""

    def __init__(self, folder: Path, decoder: Decoder) -> None:
        from safetensors.torch import load_file

        self.config = json.loads((folder / "config.json").read_text())
        words = decoder.embedding
        w = load_file(str(folder / "model.safetensors"))
        self.ids = w.pop("vocab_ids").tolist()
        self.index = {token: i for i, token in enumerate(self.ids)}
        self.w = {name: value.to(words.device, words.dtype) for name, value in w.items()}
        self.all_words, self.words = words, words[torch.tensor(self.ids, device=words.device)]

    def frames(self, states: torch.Tensor) -> torch.Tensor:
        """states (1, frames, width), the output of Qwen's layer 21 at the audio positions, to one vector per frame."""
        c, w = self.config, self.w
        dim, n = c["head_dim"], states.shape[1]

        def norm(x: torch.Tensor, name: str) -> torch.Tensor:
            weight = w[f"{name}.weight"]
            return F.rms_norm(x, (weight.shape[0],), weight, c["eps"])

        def heads(x: torch.Tensor, name: str) -> torch.Tensor:
            return F.linear(x, w[f"{name}.weight"]).view(1, n, -1, dim)

        turn = c["rope_theta"] ** (-torch.arange(0, dim, 2, device=states.device, dtype=torch.float32) / dim)
        angle = torch.arange(n, device=states.device, dtype=torch.float32)[:, None] * turn
        cos, sin = (torch.cat([f(angle)] * 2, -1).to(states.dtype) for f in (torch.cos, torch.sin))

        def rope(x: torch.Tensor) -> torch.Tensor:
            a, b = x.chunk(2, -1)
            return x * cos + torch.cat([-b, a], -1) * sin

        x = norm(states, "inp")
        for i in range(c["blocks"]):
            b = f"blocks.{i}"
            h = norm(x, f"{b}.n1")
            q = rope(norm(heads(h, f"{b}.q"), f"{b}.qn").transpose(1, 2))
            k = rope(norm(heads(h, f"{b}.k"), f"{b}.kn").transpose(1, 2))
            v = heads(h, f"{b}.v").transpose(1, 2)
            y = F.scaled_dot_product_attention(q, k, v, enable_gqa=True)
            x = x + F.linear(y.transpose(1, 2).reshape(1, n, -1), w[f"{b}.o.weight"])
            h = norm(x, f"{b}.n2")
            gated = F.silu(F.linear(h, w[f"{b}.gate.weight"])) * F.linear(h, w[f"{b}.up.weight"])
            x = x + F.linear(gated, w[f"{b}.down.weight"])
        return norm(x, "out")[0]

    def plan(self, states: torch.Tensor, han: set[int], script: Script | None) -> DraftPlan:
        """The draft and everything needed to continue it after an error."""
        x = self.frames(states)
        blank, scores = (x @ self.w["blank"] + self.w["bias"]).float(), (x @ self.words.T).float()
        value, place = scores.topk(2, -1)
        values = torch.cat([blank[:, None], value], 1).cpu().numpy()  # blank comes first and wins a tie
        ids = np.array([*self.ids, -1])[
            torch.cat([torch.full_like(place[:, :1], -1), place], 1).cpu().numpy()
        ]
        order = np.argsort(-values, axis=1, kind="stable")
        ids, values = np.take_along_axis(ids, order, 1), np.take_along_axis(values, order, 1)
        peak = values[:, 0]
        draft, starts, edits = collapse(ids, np.exp(values - values[:, :1]))
        found: dict[int, np.ndarray] = {}

        def column(token: int) -> np.ndarray:
            if token not in found:
                if token in self.index:
                    score = scores[:, self.index[token]]
                else:  # not in the head's list, but Qwen has a vector for every token
                    score = (x @ self.all_words[token]).float()
                found[token] = score.double().cpu().numpy() - peak
            return found[token]

        clock = Clock(blank.cpu().numpy() - peak, script.column(column) if script else column)
        return DraftPlan(draft, starts, edits, clock, not han.isdisjoint(draft), script)


def check(decoder: Decoder, last: int, branches: list[Branch], at: int, cache: Cache) -> list[int]:
    """Qwen reads the last token (cache slot `at`) and all branches in one pass. What would it write after each of them?"""
    device = decoder.embedding.device
    tokens = [last, *(t for b in branches for t in b.own)]
    n = len(tokens)
    seen = torch.zeros(n, at + n, dtype=torch.bool)
    seen[:, : at + 1] = True  # everything so far, the last token included
    positions, row = [0], 1
    for b in branches:  # a branch sees the tokens it shares with the main one, and itself
        size = len(b.own)
        seen[row : row + size, at + 1 : at + 1 + b.shared] = True
        seen[row : row + size, at + row : at + row + size] = torch.ones(size, size, dtype=torch.bool).tril()
        positions += range(b.shared + 1, b.shared + size + 1)
        row += size
    x = decoder.embed(torch.tensor([tokens], device=device))
    where = torch.tensor([[at + p for p in positions]], device=device)
    cos, sin = decoder.model.rotary_emb(x, where)
    mask = seen.to(device)
    for i, layer in enumerate(decoder.layers):
        a, h = layer.self_attn, layer.input_layernorm(x)
        q, k, v = (
            f(h).view(1, n, -1, decoder.head_dim).transpose(1, 2) for f in (a.q_proj, a.k_proj, a.v_proj)
        )
        q, k = decoder._rotate(a.q_norm(q), a.k_norm(k), cos, sin)
        keys, values = cache.keys[i], cache.values[i]
        keys[:, :, at : at + n], values[:, :, at : at + n] = k, v
        y = F.scaled_dot_product_attention(
            q, keys[:, :, : at + n], values[:, :, : at + n], attn_mask=mask, enable_gqa=True, scale=a.scaling
        )
        x = x + a.o_proj(y.transpose(1, 2).reshape(1, n, -1))
        x = x + layer.mlp(layer.post_attention_layernorm(x))
    return decoder.logits(decoder.model.norm(x)[0]).argmax(-1).tolist()  # type: ignore[no-any-return]


@torch.inference_mode()
def decode(
    teacher: Any, wav: Any, head: Any = None, han: Any = frozenset(), script: Script | None = None
) -> Result:
    """Greedy decoding. With `head` the result is the same up to rounding: Qwen decides every token."""
    decoder: Decoder = teacher.decoder
    if teacher.device.type == "cuda":
        torch.cuda.synchronize()
    begin = time.perf_counter()
    x, _, ids = teacher.prompt(wav)
    cache = decoder.new_cache(x.shape[1] + MAX_NEW + ROOM + 8)
    last, kept = decoder.forward(x, 0, cache, (head.config["layer"],) if head else ())
    written, passes, at = [int(decoder.logits(last[0, -1]).argmax())], 1, x.shape[1]
    if written[0] in ENDS:
        return Result([], passes, time.perf_counter() - begin)
    plan = head.plan(kept[0][:, (ids == AUDIO).nonzero()[:, 0]], han, script) if head else None
    while len(written) < MAX_NEW:
        branches = plan.branches() if plan else []
        choices = check(decoder, written[-1], branches, at, cache)
        passes += 1
        won, agreed, begins, row = 0, 0, 1, 1
        for i, b in enumerate(branches):
            follows = choices[: b.shared + 1] + choices[row : row + len(b.own) - 1]
            n = agree(branches[0].own[: b.shared] + b.own, follows)
            if i == 0 or n > agreed:
                won, agreed, begins = i, n, row
            row += len(b.own)
        new: list[int] = []
        position = 0
        if branches:
            b = branches[won]
            own = agreed - b.shared  # accepted tokens that are not shared with the main branch
            position = begins + own - 1 if own > 0 else agreed
            new = (branches[0].own[: b.shared] + b.own)[:agreed]
            if won and own > 0:  # move the keys and values of this branch behind the shared ones
                for part in (*cache.keys, *cache.values):
                    source = part[:, :, at + begins : at + begins + own].clone()
                    part[:, :, at + 1 + b.shared : at + 1 + agreed] = source
        new.append(choices[position])
        at += agreed + 1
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
            plan.settle(branches, won, agreed, written[1:])
    return Result(written[:MAX_NEW], passes, time.perf_counter() - begin)


def main() -> None:
    from qwen3_asr_draft.speculate import chunk_wavs
    from qwen3_asr_draft.teacher import Teacher

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("audio", type=Path)
    parser.add_argument(
        "--model", required=True, help="the Qwen3-ASR checkpoint, a folder or a Hugging Face name"
    )
    parser.add_argument("--draft", type=Path, default=Path(__file__).parent, help="the folder with the head")
    args = parser.parse_args()
    teacher = Teacher.load(args.model, "cuda" if torch.cuda.is_available() else "cpu")
    head = Head(args.draft, teacher.decoder)
    tokenizer = teacher.processor.tokenizer
    han = set(json.loads((args.draft / "han_ids.json").read_text()))

    def encode(text: str) -> list[int]:
        return tokenizer.encode(text, add_special_tokens=False)  # type: ignore[no-any-return]

    def text_of(tokens: list[int]) -> str:
        return tokenizer.decode(tokens, clean_up_tokenization_spaces=False)  # type: ignore[no-any-return]

    script = Script(encode, text_of) if head.config.get("mixed_script") else None
    pieces = chunk_wavs(args.audio)
    for _ in range(2):  # warm up
        decode(teacher, pieces[0])
        decode(teacher, pieces[0], head, han, script)
    plain = [decode(teacher, p) for p in pieces]
    fast = [decode(teacher, p, head, han, script) for p in pieces]
    for name, results in (("without the draft", plain), ("with the draft", fast)):
        seconds, passes = sum(r.seconds for r in results), sum(r.passes for r in results)
        print(f"{name:>17}: {seconds:6.2f} s from samples to text, Qwen ran {passes} times")
    same = sum(a.tokens == b.tokens for a, b in zip(plain, fast, strict=True))
    print(f"pieces with identical tokens: {same} of {len(pieces)}")
    print("\n".join(text_of(r.tokens).split("<asr_text>")[-1].strip() for r in fast))


if __name__ == "__main__":
    main()
