"""Everything on a CPU with random numbers: no Qwen3-ASR weights are needed."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from qwen3_asr_draft.qwen import AUDIO, Decoder
from transformers import Qwen3Config, Qwen3Model

sys.path.insert(0, str(Path(__file__).parents[1]))
import torch_try
import train as training
from alignment import ASR_TEXT, CHINESE, END, Branch, Clock, DraftPlan, agree, collapse

WIDTH, FRAMES = 32, 30
WORDS = list(range(100, 160))


def heard(tokens: list[int], frames: int, rng: random.Random) -> tuple[Any, ...]:
    """What a head that hears `tokens` returns: candidates, ratios, blank and the scores of every token."""
    at = sorted(rng.sample(range(frames), len(tokens)))
    score = {t: np.full(frames, -9.0) for t in WORDS}
    ids, ratio, blank = np.zeros((frames, 3), int), np.ones((frames, 3)), np.zeros(frames)
    for f in range(frames):
        best = tokens[at.index(f)] if f in at else -1
        others = [t for t in [*rng.sample(WORDS, 3), -1] if t != best][-2:]
        ids[f], ratio[f] = [best, *others], [1, *(rng.choice((0.0, 0.06, 0.5)) for _ in others)]
        blank[f] = 0 if best == -1 else -5
        if best != -1:
            score[best][f] = 0
    return *collapse(ids, ratio), Clock(blank, score.get)


@pytest.mark.parametrize("seed", range(40))
def test_the_draft_never_changes_the_text(seed: int) -> None:
    rng = random.Random(seed)
    text = [rng.choice(WORDS) for _ in range(rng.randint(1, 90))]
    draft = [t if rng.random() > 0.15 else rng.choice(WORDS) for t in text if rng.random() > 0.1]
    plan = DraftPlan(*heard(draft, 200, rng), chinese=True)
    answer, written, passes = [CHINESE, ASR_TEXT, *text, END], [], 0
    while len(written) < len(answer):
        branches, rest = plan.branches(), answer[len(written) :]
        passes += 1
        paths = [branches[0].own[: b.shared] + b.own for b in branches] or [[]]
        won = max(range(len(paths)), key=lambda i: (agree(paths[i], rest), -i))
        kept = agree(paths[won], rest)
        written += rest[: kept + 1]
        plan.settle(branches, won, kept, written)
    assert written == answer
    assert passes < max(6, len(text))


def test_continues_after_a_missing_word() -> None:
    """The head hears a word every third frame but misses the ninth, for which blank is a little more likely."""
    text, blank = WORDS[:20], np.zeros(60)
    score = {t: np.full(60, -9.0) for t in text}
    for i, t in enumerate(text):
        score[t][3 * i], blank[3 * i] = (0, -5) if i != 8 else (-1, 0)
    starts = [3 * i for i in range(20) if i != 8]
    plan = DraftPlan(text[:8] + text[9:], starts, [], Clock(blank, score.get), chinese=True)
    [main] = plan.branches()
    assert main.own == [CHINESE, ASR_TEXT, *text[:8], *text[9:], END]
    plan.settle([main], 0, 10, [CHINESE, ASR_TEXT, *text[:9]])
    assert plan.branches() == [Branch(0, [*text[9:], END], 10, 0)]


class Teacher:
    """A tiny decoder with random weights in place of Qwen3-ASR."""

    def __init__(self) -> None:
        torch.manual_seed(0)
        config = Qwen3Config(
            vocab_size=151936, hidden_size=WIDTH, intermediate_size=64, num_hidden_layers=22, num_attention_heads=4,
            num_key_value_heads=2, head_dim=8, attn_implementation="sdpa",
        )  # fmt: skip
        model = Qwen3Model(config).double().eval().requires_grad_(False)
        words = model.embed_tokens.weight
        words.mul_(0)
        words[[*WORDS, CHINESE, ASR_TEXT, END]] = torch.randn(len(WORDS) + 3, WIDTH, dtype=torch.double)
        for layer in model.layers:
            layer.self_attn.o_proj.weight.mul_(12)
            layer.mlp.down_proj.weight.mul_(6)
        self.output = torch.zeros_like(words)
        self.output[WORDS] = torch.nn.functional.normalize(torch.randn(len(WORDS), WIDTH, dtype=torch.double))
        self.decoder, self.device = Decoder(SimpleNamespace(model=model)), torch.device("cpu")
        self.decoder.logits = lambda states: states @ self.output.T  # type: ignore[method-assign]

    def prompt(self, seed: int) -> tuple[torch.Tensor, None, torch.Tensor]:
        ids = torch.tensor([1] * 4 + [AUDIO] * FRAMES + [2] * 5)
        generator = torch.Generator().manual_seed(seed)
        return torch.randn(1, len(ids), WIDTH, dtype=torch.double, generator=generator), None, ids


def test_the_loop_writes_what_qwen_writes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch_try, "MAX_NEW", 40)
    teacher, branched, check = Teacher(), 0, torch_try.check

    def spy(decoder: Any, last: int, branches: list[Branch], at: int, cache: Any) -> list[int]:
        nonlocal branched
        branched += len(branches) > 1
        return check(decoder, last, branches, at, cache)

    monkeypatch.setattr(torch_try, "check", spy)
    for seed in range(12):
        rng, plain = random.Random(seed), torch_try.decode(teacher, seed)
        draft = [t if rng.random() > seed / 20 else rng.choice(WORDS) for t in plain.tokens[3 : 3 + FRAMES]]

        def plan(
            states: torch.Tensor, han: Any, script: Any, draft: Any = draft, rng: Any = rng
        ) -> DraftPlan:
            assert states.shape == (1, FRAMES, WIDTH)
            return DraftPlan(*heard(draft, FRAMES, rng), chinese=True)

        fast = torch_try.decode(teacher, seed, SimpleNamespace(config={"layer": 21}, plan=plan))
        assert fast.tokens == plain.tokens
    assert branched > 10


def make_shards(folder: Path) -> tuple[list[dict[str, torch.Tensor]], torch.Tensor]:
    """Two shards in the format of `qwen3-asr-draft features`, in which the audio gives the words away."""
    rng, generator = np.random.default_rng(0), torch.Generator().manual_seed(0)
    words = torch.randn(200, WIDTH, generator=generator)
    for name in ("shard000", "shard001"):
        index, states, tokens = [], [], []
        for _ in range(40):
            text = rng.choice(WORDS, int(rng.integers(1, 6)))
            x = np.zeros((4 * len(text) + 2, WIDTH), np.float16)
            x[2 + 4 * np.arange(len(text))] = words[text].numpy()
            states.append(x)
            tokens += [11, CHINESE, ASR_TEXT, *text, END]
            index.append(["talks", len(x), len(text) + 4])
        np.concatenate(states).tofile(folder / f"{name}.deep.f16")
        np.array(tokens, np.int64).tofile(folder / f"{name}.tokens.i64")
        (folder / f"{name}.index.json").write_text(json.dumps(index))
    sizes = {
        "self_attn.q_proj": (32, WIDTH), "self_attn.k_proj": (16, WIDTH), "self_attn.v_proj": (16, WIDTH),
        "self_attn.o_proj": (WIDTH, 32), "mlp.gate_proj": (64, WIDTH), "mlp.up_proj": (64, WIDTH), "mlp.down_proj": (WIDTH, 64),
    }  # fmt: skip
    layer = {f"{k}.weight": torch.randn(*size, generator=generator) * 0.1 for k, size in sizes.items()}
    layer |= {f"{k}.weight": torch.ones(WIDTH) for k in ("input_layernorm", "post_attention_layernorm")}
    layer |= {f"self_attn.{k}.weight": torch.ones(8) for k in ("q_norm", "k_norm")}
    return [layer, layer], words


def test_train_continue_and_load(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    layers, words = make_shards(tmp_path)
    shards = training.Shards([(tmp_path, "shard000"), (tmp_path, "shard001")], WIDTH)
    segments, skipped = shards.segments({t: i + 1 for i, t in enumerate(WORDS)})
    recipe = training.Recipe(epochs=12, frames=128, pool=1, lr=3e-3, warmup=10)
    assert sum(map(len, segments)) + skipped == 80

    def run(name: str) -> training.Head:
        torch.manual_seed(0)
        head = training.Head(WIDTH, layers, 1e6, recipe.dropout)
        torch.manual_seed(1)
        (tmp_path / name).mkdir(exist_ok=True)
        training.train(head, words[WORDS], segments, shards, recipe, tmp_path / name, "cpu")
        return head

    head = run("whole")
    count, right = training.same_tokens(head, words[WORDS], WORDS, shards, "cpu")
    assert count == 80
    assert right > 0.9  # the words are easy to hear, so a head that learns gets them

    plans, calls = training.plan_epoch, iter(range(6))

    def crash(*args: Any) -> Any:
        if next(calls) == 5:
            raise KeyboardInterrupt
        return plans(*args)

    with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
        patch.setattr(training, "plan_epoch", crash)
        run("interrupted")
    again = run("interrupted")
    assert all(
        torch.equal(a, b)
        for a, b in zip(head.state_dict().values(), again.state_dict().values(), strict=True)
    )

    config = {"model": "some/model", "mixed_script": False}
    training.save(head, WORDS, tmp_path / "whole", config)
    qwen = SimpleNamespace(embedding=words)
    loaded = torch_try.Head(tmp_path / "whole", qwen)  # type: ignore[arg-type]
    x = torch.randn(1, 17, WIDTH)
    with torch.inference_mode():
        assert torch.allclose(loaded.frames(x), head(x, torch.tensor([17]))[0], atol=1e-2, rtol=1e-2)
