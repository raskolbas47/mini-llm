# MiniLLM

A lightweight, educational GPT-style language model built from scratch with PyTorch and Hugging Face Tokenizers. Train your own autoregressive text generator on a local UTF-8 corpus, without downloading pretrained model weights.

Designed for experimentation on consumer GPUs, including the NVIDIA GTX 1650 (4 GB VRAM), with CPU fallback.

## Features

- Byte-level BPE tokenizer with a target vocabulary of 15,000 tokens, preserving whitespace and multilingual text.
- Causal Transformer with learned positional embeddings, GELU, pre-layer normalization, dropout and tied input/output embeddings.
- AdamW, CUDA FP16 mixed precision, gradient accumulation, gradient clipping and warmup/cosine learning-rate decay.
- Contiguous 90/10 training/validation split, padding-aware loss and early stopping.
- Best-model weights saved after each epoch; resumable training checkpoints saved every few minutes inside an epoch, at each epoch end and on Ctrl+C.
- Streaming generation, temperature, top-k, top-p, repetition penalty and EOS stopping.

## Architecture

| Setting | Value |
| --- | ---: |
| Target vocabulary | 15,000 |
| Context length | 256 tokens |
| Embedding dimension | 512 |
| Attention heads | 8 |
| Transformer layers | 8 |
| Feed-forward dimension | 2,048 |
| Dropout | 0.1 |
| Parameters | ~33 million at full vocabulary size |

## Requirements

- Python 3.10+ (Python 3.13 supported)
- PyTorch 2.14.1 with CUDA 13.0 (the requirements install a CUDA-enabled build; CPU fallback is supported)
- NumPy 2.1+
- A recent version of `tokenizers` supporting `DecodeStream` for streaming

Create an isolated environment and install the dependencies:

```bash
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -U pip
.venv\Scripts\python -m pip install -r requirements.txt
```

Check GPU availability:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

## Quick start

### 1. Prepare the corpus

Place a UTF-8 plain-text file named `book.txt` beside the Python scripts. Use text you have permission to use. Larger, diverse corpora generally improve generalization; a single book is useful for experiments but can lead to memorization.

### 2. Train the tokenizer

```bash
python train_tokenizer.py
```

This creates `book-tokenizer.json` and checks that sample text survives an encode/decode round trip. Byte-level vocabulary entries may look unusual, particularly for Cyrillic characters. This is expected: the decoder reconstructs UTF-8 text from byte representations.

### 3. Train the model

```bash
python train.py
```

The default settings are conservative for low-memory GPUs. To try a larger physical batch on a GTX 1650, start a new training run with:

```bash
python train.py --batch-size 16 --accum 4
```

If CUDA runs out of memory, try `--batch-size 8 --accum 8` or the defaults. All three configurations have a nominal effective batch of 64 sequences per optimizer update. Actual memory and throughput depend on the environment.

| Training option | Default | Description |
| --- | ---: | --- |
| `--epochs` | 130 | Maximum epochs |
| `--batch-size` | 4 | Physical batch size |
| `--accum` | 16 | Gradient accumulation steps |
| `--lr` | 0.0003 | Peak learning rate |
| `--patience` | 10 | Epochs without validation improvement before stopping |
| `--save-every` | 10 | Minutes between mid-epoch checkpoints; 0 saves only at epoch end |

Training reports mean token-level training and validation loss. The tokenizer is fitted on the entire corpus in this implementation, so validation is not completely independent of tokenizer training.

### Optional: add Russian Wikipedia to the corpus

`prepare_wiki.py` writes `book2.txt`, a cleaned random sample of Russian Wikipedia articles (Hugging Face `wikimedia/wikipedia`, snapshot `20231101.ru`, CC BY-SA): stress marks, non-breaking spaces, empty template brackets, reference sections, headings, lists and disambiguation pages are removed. The whole of ruwiki is about 8-9 GB of text; one shard gives about 1.1 GB.

```bash
pip install pyarrow
python prepare_wiki.py --mb 300
```

Put your own text first: validation uses the last 10 % of `book.txt`, so the Wikipedia part becomes the validation set and all of your text is used for training:

```bash
mv book.txt book_orig.txt && cat book_orig.txt book2.txt > book.txt      # Windows: copy /b book_orig.txt + book2.txt book.txt
```

The corpus is tokenized in pieces and kept as an int32 tensor, so RAM use is about 10x the corpus size, not ~120x.

### 4. Generate text

```bash
python generate.py "Once upon a time" --tokens 200
python generate.py "Однажды в тихом лесу" --tokens 200 --temperature 0.7
python generate.py "Однажды в тихом лесу" --tokens 200 --speak
```

Use a prompt in a language represented in your training corpus. The model continues text rather than answering instructions like a chat assistant.
On Windows, `--speak` reads the generated text aloud with the Microsoft Pavel Russian voice. Pavel must be installed as a Windows speech voice; text output remains enabled.
Speech is queued in period-terminated chunks as tokens are generated, and the final remaining chunk is spoken when generation ends even if it has no period. Playback runs alongside generation and may continue after text generation finishes. `--no-stream` only suppresses token-by-token console output; speech still streams.

```bash
python generate.py "Однажды" --tokens 200 --top-k 40 --top-p 0.95 --repetition-penalty 1.0 --no-stream
```

| Generation option | Default | Description |
| --- | ---: | --- |
| `--tokens` | 100 | Maximum new tokens; EOS can stop generation earlier |
| `--temperature` | 0.8 | Sampling randomness; 0 selects greedily |
| `--top-k` | 40 | Candidate limit; 0 disables filtering |
| `--top-p` | 0.95 | Nucleus sampling threshold; 1 disables filtering |
| `--repetition-penalty` | 1.1 | Penalty for recent tokens; 1 disables it |
| `--no-stream` | off | Print the complete decoded text at the end |
| `--speak` | off | Read the result aloud using Windows Russian text-to-speech |

## Checkpoints and resuming

- `model_weights.pt`: best model according to validation loss; used for inference.
- `training_checkpoint.pt`: model, optimizer, scheduler, scaler and random-number generator states, plus the epoch and the batch reached inside it. It is rewritten every `--save-every` minutes (at an optimizer-step boundary), at the end of each epoch, and when training is stopped with Ctrl+C or SIGTERM. A hard crash loses at most `--save-every` minutes of training.

Resuming mid-epoch continues with exactly the remaining batches of that epoch: the shuffle order is fixed per epoch, so the result is the same as an uninterrupted run. Mid-epoch resume requires the same `--batch-size`.

To resume an interrupted run, rerun the **same command** with the same corpus and tokenizer. The current implementation checks all training arguments for equality, including batch size and accumulation. Changing those settings is architecturally safe but requires modifying the resume logic. Changing the corpus also requires an explicit new-stage training workflow, which is not currently implemented.

Back up existing files before retraining the tokenizer or changing the architecture. A new vocabulary can invalidate existing weights even when its size is unchanged.

## NPC dialogue fine-tuning (SFT)

MiniLLM can be adapted to generate short, character-specific replies for games using supervised fine-tuning (SFT). One shared model serves multiple NPCs, with character name and player input supplied as context. No cloud API is required.

### 1. Prepare the dialogue dataset

Place `finetune.py`, `npc.py` and `dialogues.jsonl` beside `llm.py`. Keep the original `book-tokenizer.json` and pretrained `model_weights.pt` unchanged.

The dataset is UTF-8 JSON Lines: one JSON object per line, with three required string fields:

```jsonl
{"character":"Гермиона","player":"Где мне поискать свою тетрадь?","response":"Проверь стол у окна. Ты оставлял там свои записи после уроков."}
{"character":"Рон","player":"Где мне поискать свою тетрадь?","response":"Глянь под скамьёй. Я видел там тетрадь с синей обложкой."}
```

The included Russian dataset contains 1,000 examples for Hermione, Ron and Snape. Harry is the player, and each row contains one NPC reply. The dataset pairs each unique short, everyday question with one character-specific reply. Use the same language as the base training corpus. Keep each complete example within 257 tokens (256 input positions plus the final target).

### 2. Fine-tune the pretrained model

```bash
python finetune.py
```

For a custom dataset or training configuration:

```bash
python finetune.py --data dialogues.jsonl --epochs 20 --batch-size 16 --accum 4 --lr 0.00005 --patience 3
```

| Option | Default | Description |
| --- | ---: | --- |
| `--data` | `dialogues.jsonl` | Dataset path |
| `--epochs` | 10 | Maximum epochs |
| `--batch-size` | 16 | Physical batch size |
| `--accum` | 4 | Gradient accumulation steps |
| `--lr` | 0.00005 | AdamW learning rate |
| `--patience` | 3 | Early stopping patience |

The script loads the base weights, creates a fresh optimizer, and updates all model parameters. It masks prompt and padding targets so that loss is computed only on NPC replies and the EOS token. It uses dynamic padding, a seeded random 90/10 split, CUDA FP16 when available, gradient accumulation and clipping. At least 10 examples are required. If GPU memory runs out, try `--batch-size 4 --accum 16`.

The best validation weights are saved to `npc_weights.pt`; the original `model_weights.pt` is not overwritten. Fine-tuning does not currently support resuming optimizer state: rerunning starts from the original base weights.

### 3. Talk to an NPC

Interactive mode:

```bash
python npc.py --character "Гермиона"
```

Enter a question at the `Player:` prompt. Type `/exit` or `/quit` to leave.

Single reply:

```bash
python npc.py --character "Рон" --tokens 60 --temperature 0.7 "Как дела?"
```

| Option | Default | Description |
| --- | --- | --- |
| `--character` | `Гермиона` | Character name |
| `--tokens` | 60 | Maximum reply tokens |
| `--temperature` | 0.7 | Sampling randomness; 0 for greedy decoding |

If your NPC weights were fine-tuned with the older prompt format, rerun fine-tuning with the current dataset before using them with this CLI. The reply stops at EOS or the token/context limit. The CLI does not maintain conversation history.

### 4. Integrate with a game

```python
from npc import NPC

npc = NPC()  # Load the model once
reply = npc.reply(
    character="Гермиона",
    player="Где мне поискать свою тетрадь?",
    max_new_tokens=60,
    temperature=0.7,
    top_k=40,
)
print(reply)
```

Reuse the same instance for different characters. The Python API supports `top_k` (40 by default, 0 disables filtering). The game should retain authority over quests, inventory and other gameplay state. Dialogue is generated locally, but quality, latency and VRAM usage must be measured on the target hardware. This extension does not implement persistent NPC memory, a game-engine plugin or a network server.

## Project structure

```text
mini_llm/
├── README.md
├── train_tokenizer.py       # Train and save ByteLevel BPE
├── llm.py                   # Transformer architecture
├── train.py                 # Training and validation
├── generate.py              # Text generation CLI
├── finetune.py              # NPC dialogue SFT
├── dialogues.jsonl          # Example dialogue dataset
├── npc.py                   # NPC CLI and Python API
├── npc_weights.pt           # Generated fine-tuned weights
├── book.txt                 # User-provided corpus
├── book-tokenizer.json      # Generated tokenizer
├── model_weights.pt         # Generated best weights
└── training_checkpoint.pt   # Generated resume checkpoint
```

## Performance and limitations

- GPU memory depends mainly on model size, sequence length, batch size and optimizer state, rather than corpus size.
- Epoch duration scales approximately with the number of corpus tokens. At an observed two minutes per 1 MB, 100 MB would take roughly 3 hours 20 minutes per epoch at comparable token density and throughput.
- Validation and best-weight selection (`model_weights.pt`) still happen only at epoch boundaries; mid-epoch checkpoints only protect training progress.
- The 256-token context limits long-range coherence. Generation uses a sliding context window without KV caching.
- The base model is not an instruction-tuned chatbot; the optional NPC fine-tuning stage adapts it to short dialogue replies. Output may be inaccurate, repetitive or incoherent, especially with limited training data.

