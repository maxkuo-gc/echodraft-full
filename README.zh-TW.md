# EchoDraft-Full

EchoDraft-Full 是加速 [Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR) 的小型輸出層，一次產生整句草稿。Qwen 每次最多驗證其中 63 個 token，並保留一致的部分，因此每個 token 仍由 Qwen 決定。

[English](README.md) · [技術報告（英文 PDF）](docs/EchoDraft-Full-report.pdf) · [圖解報告](https://huggingface.co/spaces/Maxkuo/echodraft-full?lang=zh) · 訓練資料：[官方版](https://huggingface.co/datasets/Maxkuo/Qwen3-ASR-draft-train)、[台灣版](https://huggingface.co/datasets/Maxkuo/Qwen3-ASR-zh-TW-EchoDraft-Full-train) · [先前的方法 EchoDraft](https://github.com/maxkuo-gc/echodraft)

| Qwen3-ASR 模型 | EchoDraft-Full |
|---|---|
| [Qwen3-ASR-0.6B](https://huggingface.co/Qwen/Qwen3-ASR-0.6B) | [Qwen3-ASR-0.6B-EchoDraft-Full](https://huggingface.co/Maxkuo/Qwen3-ASR-0.6B-EchoDraft-Full) |
| [Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) | [Qwen3-ASR-1.7B-EchoDraft-Full](https://huggingface.co/Maxkuo/Qwen3-ASR-1.7B-EchoDraft-Full) |
| [Qwen3-ASR-0.6B-zh-TW](https://huggingface.co/Maxkuo/Qwen3-ASR-0.6B-zh-TW) | [Qwen3-ASR-0.6B-zh-TW-EchoDraft-Full](https://huggingface.co/Maxkuo/Qwen3-ASR-0.6B-zh-TW-EchoDraft-Full) |
| [Qwen3-ASR-1.7B-zh-TW](https://huggingface.co/Maxkuo/Qwen3-ASR-1.7B-zh-TW) | [Qwen3-ASR-1.7B-zh-TW-EchoDraft-Full](https://huggingface.co/Maxkuo/Qwen3-ASR-1.7B-zh-TW-EchoDraft-Full) |

![草稿一次產生整句，由 Qwen 一次驗證。第六個詞 thirteen 錯誤，Qwen 輸出 thirty；將 thirty 與音訊對齊後，草稿由下一個 token 接續，整句只需驗證兩次](docs/method_zh.png)

## 結果

下表為音檔輸入至文字輸出的速度，以不使用草稿的 Qwen3-ASR 為 1 倍。測試共 2,171 段，每次處理一段，數值為十個測試集的平均。「再快」為 EchoDraft-Full 與調校後的 EchoDraft 的比較，後者的選字表縮為 32,768 個 token，每輪預測 10 個。

| 裝置 | 模型 | EchoDraft | EchoDraft-Full | 再快（95% 區間） | EchoDraft-Full，只計解碼 |
|---|---|---|---|---|---|
| RTX 3060 Ti | 0.6B | 1.98 倍 | **2.29 倍** | 15.1%（14.2 至 16.1） | 4.00 倍 |
| RTX 3060 Ti | 1.7B | 2.19 倍 | **2.75 倍** | 24.1%（23.0 至 25.3） | 4.64 倍 |
| Apple M5 | 0.6B | 1.92 倍 | **2.46 倍** | 27.5%（26.5 至 28.6） | 4.10 倍 |
| Apple M5 | 1.7B | 2.22 倍 | **2.97 倍** | 33.6%（32.5 至 34.9） | 4.84 倍 |

### 官方 Qwen3-ASR 與 EAGLE-3 的比較

以官方的 Qwen3-ASR 訓練時，與加入 post-norm 的 EAGLE-3（[0.6B](https://huggingface.co/Maxkuo/Qwen3-ASR-0.6B-eagle3-postnorm)、[1.7B](https://huggingface.co/Maxkuo/Qwen3-ASR-1.7B-eagle3-postnorm)）比較。兩者的訓練資料相同，選字表同為 32,768 個 token，EAGLE-3 採用最快的每輪預測數（8 或 9 個）。測試共 1,171 段，數值為六個中英文測試集的平均。

| 裝置 | 模型 | EAGLE-3 | EchoDraft-Full | 再快 |
|---|---|---|---|---|
| RTX 3060 Ti | 0.6B | 1.98 倍 | **2.34 倍** | 18% |
| RTX 3060 Ti | 1.7B | 2.07 倍 | **2.75 倍** | 31% |
| Apple M5 | 0.6B | 1.91 倍 | **2.47 倍** | 28% |
| Apple M5 | 1.7B | 2.07 倍 | **2.90 倍** | 39% |

測試錄音均不在訓練資料中。RTX 3060 Ti 使用 PyTorch、CUDA Graphs 與 bfloat16；M5 使用 MLX，Qwen 為 8 位元。CUDA Graphs 的解碼程式未收錄於此，`torch_try.py` 使用一般的 PyTorch，速度較慢。各測試集的結果見[報告](https://huggingface.co/spaces/Maxkuo/echodraft-full?lang=zh)。

由於一次驗證多個 token 時捨入結果不同，輸出文字可能與不使用草稿時略有差異。

## 試用

在 Apple Silicon 上使用 MLX：

```bash
git clone https://github.com/maxkuo-gc/echodraft-full && cd echodraft-full
uv venv --python 3.12 && uv pip install mlx-qwen3-asr opencc-python-reimplemented
hf download Maxkuo/Qwen3-ASR-0.6B-zh-TW-mlx-q8 --local-dir qwen-mlx
hf download Maxkuo/Qwen3-ASR-0.6B-zh-TW-EchoDraft-Full --local-dir draft
.venv/bin/python mlx_try.py audio.wav --model qwen-mlx --draft draft
```

在 NVIDIA GPU 上使用 PyTorch：

```bash
git clone https://github.com/maxkuo-gc/echodraft-full && cd echodraft-full
uv venv --python 3.12 && uv pip install --torch-backend=auto "qwen3-asr-draft[vad] @ git+https://github.com/maxkuo-gc/echodraft" opencc-python-reimplemented
hf download Maxkuo/Qwen3-ASR-0.6B-zh-TW-EchoDraft-Full --local-dir draft
.venv/bin/python torch_try.py audio.wav --model Maxkuo/Qwen3-ASR-0.6B-zh-TW --draft draft
```

程式會將檔案轉寫兩次，分別為不使用與使用草稿，並輸出時間與文字。每個輸出層只能搭配訓練時所用的 Qwen3-ASR 模型。

## 為其他 Qwen3-ASR 模型訓練

輸出層學習的是 Qwen 本身的輸出，因此不需要逐字稿。請將音檔依來源放入不同的子資料夾，並選用與實際用途相近的錄音。`label` 與 `features` 由上方安裝的 [echodraft](https://github.com/maxkuo-gc/echodraft) 套件提供，資料準備與硬碟空間見其[訓練說明](https://github.com/maxkuo-gc/echodraft/blob/main/docs/training.md)（英文）。

```bash
source .venv/bin/activate
MODEL=Qwen/Qwen3-ASR-0.6B        # 或自行微調的 Qwen3-ASR
qwen3-asr-draft label    --model $MODEL --audio audio --out labels
qwen3-asr-draft features --model $MODEL --labels labels --out features
python train.py          --model $MODEL --features features --out my-draft
python torch_try.py test.wav --model $MODEL --draft my-draft
```

- `train.py` 需要 8 GB 顯示記憶體。以 337 小時的音檔訓練 10 個 epoch，在 RTX 3060 Ti 上 0.6B 需 3.2 小時，1.7B 需 6.2 小時。
- 訓練中斷後，以相同指令重新執行，即由最後完成的 epoch 接續。
- `--mixed-script` 適用於依片段輸出繁體或簡體的模型，草稿會依 Qwen 已輸出的文字判斷字體。
- 其他選項見 `python train.py --help`，預設值為公開模型所用的設定。

## 運作方式

1. **整句草稿**：輸出層讀取 Qwen 28 層解碼器中第 21 層的音訊狀態，這些狀態原本就會計算。兩個可讀取整段語音的區塊與 CTC 輸出將其轉為整句草稿。
2. **一次驗證**：Qwen 一次最多讀取 63 個草稿 token。在輸出層信心較低之處，第二候選會於同一次驗證中一併檢查。
3. **依音訊接續**：Qwen 輸出不同內容時，將已輸出的文字與輸出層的機率對齊，找出最後一個 token 在音訊中的起始位置，再由下一個 token 接續。

| 檔案 | 內容 |
|---|---|
| `alignment.py` | 第二候選、對齊與字體處理；僅使用 NumPy，由下列兩支程式共用 |
| `mlx_try.py` | MLX 版的輸出層與解碼程式 |
| `torch_try.py` | PyTorch 版 |
| `train.py` | 訓練程式 |
| `habit.json`、`han_ids.json` | 台灣華語版慣用的字形，以及含有中文字的 token 清單 |

## 限制

- 僅支援貪婪解碼（greedy decoding），一次處理一段，每段最長 30 秒。同時處理多段時加速幅度預期較小，目前尚未測量。
- 無法作為 transformers 的 `assistant_model`，也無法由 vLLM 載入。

## 授權

程式碼採用 [Apache License 2.0](LICENSE)，部分內容參考 Qwen3-ASR，詳見 [NOTICE](NOTICE)。公開的權重採用 CC BY-SA 4.0，詳見各模型頁。
