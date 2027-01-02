# EchoDraft-Full

A small head that writes a whole draft sentence at once and makes [Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR) transcribe faster. Qwen checks up to 63 tokens of the draft in one pass and keeps those it agrees with, so Qwen still decides every token.

[繁體中文](README.zh-TW.md) · [Technical report (PDF)](docs/EchoDraft-Full-report.pdf) · [Illustrated report](https://huggingface.co/spaces/Maxkuo/echodraft-full) · Training data: [official](https://huggingface.co/datasets/Maxkuo/Qwen3-ASR-draft-train), [zh-TW](https://huggingface.co/datasets/Maxkuo/Qwen3-ASR-zh-TW-EchoDraft-Full-train) · [EchoDraft, the earlier method](https://github.com/maxkuo-gc/echodraft)

| Qwen3-ASR model | EchoDraft-Full |
|---|---|
| [Qwen3-ASR-0.6B](https://huggingface.co/Qwen/Qwen3-ASR-0.6B) | [Qwen3-ASR-0.6B-EchoDraft-Full](https://huggingface.co/Maxkuo/Qwen3-ASR-0.6B-EchoDraft-Full) |
| [Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) | [Qwen3-ASR-1.7B-EchoDraft-Full](https://huggingface.co/Maxkuo/Qwen3-ASR-1.7B-EchoDraft-Full) |
| [Qwen3-ASR-0.6B-zh-TW](https://huggingface.co/Maxkuo/Qwen3-ASR-0.6B-zh-TW) | [Qwen3-ASR-0.6B-zh-TW-EchoDraft-Full](https://huggingface.co/Maxkuo/Qwen3-ASR-0.6B-zh-TW-EchoDraft-Full) |
| [Qwen3-ASR-1.7B-zh-TW](https://huggingface.co/Maxkuo/Qwen3-ASR-1.7B-zh-TW) | [Qwen3-ASR-1.7B-zh-TW-EchoDraft-Full](https://huggingface.co/Maxkuo/Qwen3-ASR-1.7B-zh-TW-EchoDraft-Full) |

![The draft holds the whole sentence and Qwen checks it in one pass. The sixth word, thirteen, is wrong and Qwen writes thirty. The audio shows where thirty begins, the draft continues with the token after it, and the sentence takes two passes](docs/method_en.png)

## Results

Speed from audio to text, relative to Qwen3-ASR without a draft, one segment at a time, averaged over ten test sets with 2,171 segments. "Faster by" compares EchoDraft-Full with the earlier EchoDraft tuned for speed: it picks among 32,768 tokens and guesses 10 per round.

| Device | Model | EchoDraft | EchoDraft-Full | Faster by (95% interval) | EchoDraft-Full, decoding only |
|---|---|---|---|---|---|
| RTX 3060 Ti | 0.6B | 1.98x | **2.29x** | 15.1% (14.2 to 16.1) | 4.00x |
| RTX 3060 Ti | 1.7B | 2.19x | **2.75x** | 24.1% (23.0 to 25.3) | 4.64x |
| Apple M5 | 0.6B | 1.92x | **2.46x** | 27.5% (26.5 to 28.6) | 4.10x |
| Apple M5 | 1.7B | 2.22x | **2.97x** | 33.6% (32.5 to 34.9) | 4.84x |

### Official Qwen3-ASR, compared with EAGLE-3

For the official Qwen3-ASR the comparison is with EAGLE-3 with post-norm ([0.6B](https://huggingface.co/Maxkuo/Qwen3-ASR-0.6B-eagle3-postnorm), [1.7B](https://huggingface.co/Maxkuo/Qwen3-ASR-1.7B-eagle3-postnorm)), trained on the same data. Both pick among 32,768 tokens, and EAGLE-3 guesses the number of tokens per round that is fastest for it, 8 or 9. 1,171 segments, averaged over six English and Mandarin test sets.

| Device | Model | EAGLE-3 | EchoDraft-Full | Gain |
|---|---|---|---|---|
| RTX 3060 Ti | 0.6B | 1.97x | **2.34x** | 18% |
| RTX 3060 Ti | 1.7B | 2.07x | **2.75x** | 31% |
| Apple M5 | 0.6B | 1.90x | **2.44x** | 27% |
| Apple M5 | 1.7B | 2.05x | **2.85x** | 38% |

None of the test recordings is in the training data. The RTX 3060 Ti ran PyTorch with CUDA Graphs in bfloat16, the M5 ran MLX with Qwen in 8 bits. The CUDA Graphs loop is not in this repository; `torch_try.py` uses plain PyTorch and is slower. The [report](https://huggingface.co/spaces/Maxkuo/echodraft-full) has the results of every test set.

The text can differ slightly from decoding without a draft, because checking several tokens at once rounds numbers differently.

## Try it

On Apple Silicon, with MLX:

```bash
git clone https://github.com/maxkuo-gc/echodraft-full && cd echodraft-full
uv venv --python 3.12 && uv pip install mlx-qwen3-asr opencc-python-reimplemented
hf download Maxkuo/Qwen3-ASR-0.6B-zh-TW-mlx-q8 --local-dir qwen-mlx
hf download Maxkuo/Qwen3-ASR-0.6B-zh-TW-EchoDraft-Full --local-dir draft
.venv/bin/python mlx_try.py audio.wav --model qwen-mlx --draft draft
```

On an NVIDIA GPU, with PyTorch:

```bash
git clone https://github.com/maxkuo-gc/echodraft-full && cd echodraft-full
uv venv --python 3.12 && uv pip install --torch-backend=auto "qwen3-asr-draft[vad] @ git+https://github.com/maxkuo-gc/echodraft" opencc-python-reimplemented
hf download Maxkuo/Qwen3-ASR-0.6B-zh-TW-EchoDraft-Full --local-dir draft
.venv/bin/python torch_try.py audio.wav --model Maxkuo/Qwen3-ASR-0.6B-zh-TW --draft draft
```

Both transcribe the file twice, without and with the draft, and print the time and the text. A head works only with the Qwen3-ASR checkpoint it was trained for.

## Train one for your Qwen3-ASR model

No transcripts are needed, because the head learns what Qwen itself writes. Put the audio in one subfolder per corpus and use the kind of recordings you want to speed up. `label` and `features` come from the [echodraft](https://github.com/maxkuo-gc/echodraft) package installed above, whose [training guide](https://github.com/maxkuo-gc/echodraft/blob/main/docs/training.md) covers the data and the disk space.

```bash
source .venv/bin/activate
MODEL=Qwen/Qwen3-ASR-0.6B        # or your own fine-tuned Qwen3-ASR
qwen3-asr-draft label    --model $MODEL --audio audio --out labels
qwen3-asr-draft features --model $MODEL --labels labels --out features
python train.py          --model $MODEL --features features --out my-draft
python torch_try.py test.wav --model $MODEL --draft my-draft
```

- `train.py` needs a GPU with 8 GB. With 337 hours of audio, 10 epochs took 3.2 hours for 0.6B and 6.2 hours for 1.7B on an RTX 3060 Ti.
- A run that was interrupted continues after the last finished epoch when you start it again with the same command.
- `--mixed-script` is for models that write Traditional characters in some segments and Simplified in others. The draft then follows the script Qwen has used so far.
- `python train.py --help` lists the other options. The defaults are the recipe of the released heads.

## How it works

1. **Whole draft.** The head reads the audio states after layer 21 of Qwen's 28 decoder layers, which Qwen computes anyway. Two blocks that see the whole segment and a CTC output turn them into a full sentence.
2. **One check.** Qwen reads up to 63 draft tokens in one pass. Where the head is unsure, its second choice is checked in the same pass.
3. **Continue from the audio.** When Qwen writes something else, the text so far is aligned with the head's own probabilities to find where in the audio the last token begins. The draft continues with the token after it.

| File | Contents |
|---|---|
| `alignment.py` | Second choices, alignment and script handling; NumPy only, used by both scripts below |
| `mlx_try.py` | The head and the decoding loop in MLX |
| `torch_try.py` | The same in PyTorch |
| `train.py` | Training |
| `habit.json`, `han_ids.json` | Character variants the zh-TW models prefer, and which tokens contain Chinese characters |

## Limits

- Greedy decoding, one segment of up to 30 seconds at a time. With several segments decoded together the gain will be smaller; we have not measured it.
- It is not an `assistant_model` for transformers and does not load in vLLM.

## License

The code is under the [Apache License 2.0](LICENSE); parts of it follow Qwen3-ASR, see [NOTICE](NOTICE). The released weights are CC BY-SA 4.0, see their model cards.
