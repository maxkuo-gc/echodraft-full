"""How a full-sentence draft is checked and picked up again after an error. NumPy only; shared by the MLX and PyTorch scripts.

A small CTC head reads the audio states inside Qwen3-ASR and writes the whole sentence at once. Qwen then checks as much
of it as fits in one pass. Where Qwen writes something else, the rest of the draft is still useful, but only if we know
where to continue. The head's own probabilities tell us: a forward pass over the frames finds the frame in which the last
token Qwen wrote begins, and the draft continues with the first token that starts after it.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np

# "Chinese" and "English" as Qwen writes them after "language", then <asr_text> and <|im_end|>
CHINESE, ENGLISH, ASR_TEXT, END = 8453, 6364, 151704, 151645
ENDS = {151643, 151645}
ROOM = 63  # tokens checked in one pass, next to the last token Qwen wrote
# Second choices: the tokens that follow one, how many there are, and how likely they must be
TAIL, MOST_BRANCHES, FLOOR = 16, 8, 0.05


class Branch(NamedTuple):
    """One continuation: the first `shared` tokens of the main one, then `own`. After `new` tokens of its own it follows
    the draft again, from draft token `start`."""

    shared: int
    own: list[int]
    start: int
    new: int


class Edit(NamedTuple):
    weight: float  # probability of the second choice relative to the first
    at: int  # draft token it concerns
    kind: str  # "replace", "delete" or "insert"
    token: int | None


def agree(a: Sequence[int], b: Sequence[int]) -> int:
    """How many tokens at the start are the same."""
    n = 0
    while n < len(a) and n < len(b) and a[n] == b[n]:
        n += 1
    return n


def collapse(ids: np.ndarray, ratio: np.ndarray) -> tuple[list[int], list[int], list[Edit]]:
    """CTC output to draft: the tokens, the frame in which each one starts, and the second choices worth trying.

    ids (frames, top): the best candidates of every frame, best first, -1 for blank. ratio: their probability relative to
    the best one of the frame.
    """
    rows, ratios = ids.tolist(), ratio.tolist()
    tokens: list[int] = []
    starts: list[int] = []
    edits: list[Edit] = []
    gaps: list[tuple[int, float, int]] = []
    t = 0
    while t < len(rows):
        best, first = rows[t][0], t
        others: dict[int, float] = {}
        blanks: list[float] = []
        while t < len(rows) and rows[t][0] == best:
            row = dict(zip(rows[t][1:], ratios[t][1:], strict=True))
            for token, r in row.items():
                if token != -1:
                    others[token] = max(others.get(token, 0.0), r)
            blanks.append(row.get(-1, 0.0))
            t += 1
        second, token = max(((r, i) for i, r in others.items()), default=(0.0, -1))
        if best == -1:
            if token != -1:
                gaps.append((len(tokens), second, token))
            continue
        at = len(tokens) + 2  # the draft begins with the language and <asr_text>
        if token != -1 and second >= FLOOR:
            edits.append(Edit(second, at, "replace", token))
        if min(blanks) >= FLOOR:  # the head hesitates between this token and nothing in all of its frames
            edits.append(Edit(min(blanks), at, "delete", None))
        tokens.append(best)
        starts.append(first)
    for at, weight, token in gaps:
        beside = tokens[
            max(0, at - 1) : at + 1
        ]  # the same token next to a blank is the same sound, not a missing one
        if weight >= FLOOR and token not in beside:
            edits.append(Edit(weight, at + 2, "insert", token))
    order = {"replace": 0, "delete": 1, "insert": 2}
    return tokens, starts, sorted(sorted(edits, key=lambda e: (order[e.kind], e.at)), key=lambda e: -e.weight)


class Clock:
    """Where in the audio is Qwen? The CTC forward pass, one token at a time.

    blank (frames,): log-probability of blank relative to the best candidate of the frame. column(token): the same for a
    token, or None if the head cannot score it.
    """

    def __init__(self, blank: np.ndarray, column: Callable[[int], np.ndarray | None]) -> None:
        self.blank, self.column = np.asarray(blank, np.float64), column
        self.sums = np.cumsum(self.blank)
        self.waiting = self.sums.copy()  # everything so far was said and the frame is blank
        self.speaking: np.ndarray | None = None  # the frame belongs to the last token
        self.begin: np.ndarray | None = None  # the last token begins in this frame
        self.last: int | None = None
        self.count = 0

    def push(self, token: int) -> None:
        found = self.column(token)
        p = np.full(len(self.blank), -12.0) if found is None else np.asarray(found, np.float64)
        before = np.concatenate([[0.0 if self.speaking is None else -np.inf], self.waiting[:-1]])
        if self.speaking is not None and token != self.last:
            before = np.logaddexp(before, np.concatenate([[-np.inf], self.speaking[:-1]]))
        self.begin = p + before
        sums = np.cumsum(p)
        self.speaking = sums + np.logaddexp.accumulate(self.begin - sums)
        after = np.concatenate([[-np.inf], np.logaddexp.accumulate(self.speaking - self.sums)[:-1]])
        self.waiting = self.sums + after
        self.last, self.count = token, self.count + 1

    def frame(self) -> int | None:
        """The most likely first frame of the last token; None if there are more tokens than frames."""
        if self.begin is None or not np.isfinite(self.begin).any():
            return None
        return int(np.argmax(self.begin))


class Script:
    """Simplified or Traditional: a fine-tuned model may write either, and that cannot be heard.

    The draft follows the script of the text Qwen has written so far. Only the part of the draft that has not been sent is
    converted, so the output never changes. encode / decode: Qwen's tokenizer.
    """

    def __init__(self, encode: Callable[[str], list[int]], decode: Callable[[list[int]], str]) -> None:
        from opencc import OpenCC  # opencc-python-reimplemented

        self.encode, self.decode = encode, decode
        self.raw, self.simplified = OpenCC("s2tw").convert, OpenCC("t2s").convert
        # 臺 -> 台 and the like, as the model writes them
        habit = json.loads(Path(__file__).with_name("habit.json").read_text())
        self.table = str.maketrans(habit)
        self.kinds: dict[str, str] = {}
        self.twins: dict[int, int | None] = {}

    def kind(self, c: str) -> str:
        """ "T" or "S" for characters that exist only in that script, "" for all others."""
        if c not in self.kinds:
            kind = ""
            if "一" <= c <= "鿿":
                if self.simplified(c) != c and not _has(c, "gb2312"):
                    kind = "T"
                elif self.raw(c) != c and not _has(c, "big5"):
                    kind = "S"
            self.kinds[c] = kind
        return self.kinds[c]

    def of(self, text: str) -> str:
        return next((k for k in map(self.kind, reversed(text)) if k), "")

    def differs(self, text: str, script: str) -> bool:
        return any(k not in ("", script) for k in map(self.kind, text))

    def convert(self, text: str, script: str) -> str:
        return self.raw(text).translate(self.table) if script == "T" else self.simplified(text)

    def twin(self, token: int) -> int | None:
        """The same characters in the other script, if that is one token too."""
        if token not in self.twins:
            text = self.decode([token])
            script = self.of(text)
            other = self.encode(self.convert(text, "S" if script == "T" else "T")) if script else []
            self.twins[token] = other[0] if len(other) == 1 and other[0] != token else None
        return self.twins[token]

    def offsets(self, tokens: list[int]) -> list[int]:
        """The character each token begins with, and the length of the text."""
        return [0, *(len(self.decode(tokens[:n]).rstrip("\ufffd")) for n in range(1, len(tokens) + 1))]

    def column(self, column: Callable[[int], np.ndarray | None]) -> Callable[[int], np.ndarray | None]:
        """For Clock: both ways to write a character sound the same, so their probabilities are added."""

        def both(token: int) -> np.ndarray | None:
            a, twin = column(token), self.twin(token)
            b = None if twin is None else column(twin)
            return a if b is None else b if a is None else np.logaddexp(a, b)

        return both


def _has(c: str, codec: str) -> bool:
    try:
        c.encode(codec)
    except UnicodeEncodeError:
        return False
    return True


class DraftPlan:
    """Decides what to send in every pass. `position` is the next draft token to send, None if there is none."""

    def __init__(
        self,
        tokens: list[int],
        starts: list[int],
        edits: list[Edit],
        clock: Clock,
        chinese: bool,
        script: Script | None = None,
    ) -> None:
        self.draft = [CHINESE if chinese else ENGLISH, ASR_TEXT, *tokens, END]
        self.starts, self.edits, self.clock, self.script = np.asarray(starts), edits, clock, script
        self.position: int | None = 0
        self.written_script = ""

    def branches(self) -> list[Branch]:
        """What to check now, the main continuation first. The room left over is used for the second choices."""
        if self.position is None or self.position >= len(self.draft):
            return []
        first, main = self.position, self.draft[self.position : self.position + ROOM]
        out, used = [Branch(0, main, first, 0)], len(main)
        for _, at, kind, token in self.edits:
            if len(out) > MOST_BRANCHES:
                break
            if not first <= at < first + len(main):
                continue
            new = [token] if kind == "replace" else [token, self.draft[at]] if kind == "insert" else []
            rest = self.draft[at + 1 : at + 1 + TAIL]
            if (kind == "delete" and not rest) or used + len(new) + len(rest) > ROOM:
                continue
            out.append(Branch(at - first, [*new, *rest], at + 1, len(new)))  # type: ignore[list-item]
            used += len(new) + len(rest)
        return out

    def settle(self, branches: list[Branch], won: int, kept: int, written: list[int]) -> None:
        """Qwen agreed with `kept` tokens of branch `won` (shared ones included) and then wrote one of its own.

        written: everything after the word "language", that last token included.
        """
        start, sent, kept_here = -1, 0, 0
        if branches:
            b = branches[won]
            start, sent, kept_here = b.start, len(b.own) - b.new, kept - b.shared - b.new
            if (
                kept_here < 0
            ):  # the second choice was right but not what followed it: back to the main continuation
                main = branches[0]
                start, sent = main.start, len(main.own)
                kept_here = agree(main.own, main.own[: b.shared] + b.own)
        at = start + kept_here if start >= 0 else -1
        if self.script and len(written) > 2 and self._same_but_script(at, written):
            return
        self._continue(at, start >= 0 and kept_here == sent, written)
        if self.script and len(written) > 2:
            self._follow_script()

    def _continue(self, at: int, all_kept: bool, written: list[int]) -> None:
        if all_kept and at < len(self.draft) and self.draft[at] == written[-1]:
            self.position = at + 1  # Qwen's own token is the next one of the draft as well
        elif len(written) < 3:
            self.position = len(written)
        else:
            for token in written[2 + self.clock.count :]:
                self.clock.push(token)
            frame = self.clock.frame()
            self.position = None if frame is None else 2 + int(np.searchsorted(self.starts, frame, "right"))
        if self.position is not None and self.position >= len(self.draft):
            self.position = None

    def _same_but_script(self, at: int, written: list[int]) -> bool:
        """The first difference is only the script (or how the text is cut into tokens): keep the place, convert the rest."""
        s = self.script
        assert s is not None
        token = written[-1]
        text = s.decode([token])
        self.written_script = s.of(s.decode(written[-8:])) or self.written_script
        if not 2 <= at < len(self.draft) - 1 or self.draft[at] == token or "\ufffd" in text:
            return False
        rest = s.decode(self.draft[at:-1])
        if not any("一" <= c <= "鿿" for c in text) or "\ufffd" in rest:
            return False
        if s.simplified(rest[: len(text)]) != s.simplified(text):
            return False
        self._rewrite(at, len(text), rest, [token])
        self.position = at + 1
        return True

    def _follow_script(self) -> None:
        s, at = self.script, self.position or 0
        assert s is not None
        if self.written_script and 2 <= at < len(self.draft) - 1:
            rest = s.decode(self.draft[at:-1])
            if "\ufffd" not in rest and s.differs(rest, self.written_script):
                self._rewrite(at, 0, rest, [])

    def _rewrite(self, at: int, done: int, rest: str, head: list[int]) -> None:
        """Replace the draft from token `at` on: `rest` is its text, the first `done` characters become `head`."""
        s, old = self.script, self.draft
        assert s is not None
        script = self.written_script
        text = s.convert(rest, script) if script and s.differs(rest, script) else rest
        text = text if len(text) == len(rest) else rest
        before = s.offsets(old[at:-1])
        tokens = s.encode(text[done:]) if done < len(rest) else []
        after = [done + n for n in s.offsets(tokens)]
        source = [at + max(0, int(np.searchsorted(before[:-1], n, "right")) - 1) for n in after[:-1]]
        starts = self.starts
        self.starts = np.array(
            [*starts[: at - 2], *([starts[at - 2]] * len(head)), *(starts[n - 2] for n in source)]
        )
        self.draft = [*old[:at], *head, *tokens, old[-1]]
        place = {n: (at + len(head) + i, after[i + 1] - n) for i, n in enumerate(after[:-1])}
        edits = []
        for e in self.edits:  # second choices move along when they still begin a token
            if e.at < at:
                edits.append(e)
            elif e.at < len(old) - 1:
                n = before[e.at - at]
                if n not in place or (e.kind != "insert" and place[n][1] != before[e.at - at + 1] - n):
                    continue
                token = e.token
                if token is not None and script and s.differs(s.decode([token]), script):
                    token = s.twin(token)
                if e.kind == "delete" or token is not None:
                    edits.append(Edit(e.weight, place[n][0], e.kind, token))
        self.edits = edits


def looping(tokens: list[int], most: int = 20) -> bool:
    """The model repeats itself: one token `most` times, or a piece of 2 to 10 tokens over and over."""
    if len(tokens) < most:
        return False
    if len(set(tokens[-most:])) == 1:
        return True
    for n in range(2, min(11, len(tokens) // 2 + 1)):
        piece, times, i = tokens[-n:], 1, len(tokens) - 2 * n
        while i >= 0 and tokens[i : i + n] == piece:
            times, i = times + 1, i - n
        if times >= max(2, most // n):
            return True
    return False
