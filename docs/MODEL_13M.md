# Modern 13M model

The `configs/13m` profile defines a 12,989,760 parameter decoder-only model with:

- 16K custom SentencePiece vocabulary
- rotary position embeddings (RoPE)
- RMSNorm
- grouped-query attention (5 query heads, 1 KV head)
- PyTorch scaled-dot-product attention
- SwiGLU feed-forward layers
- tied input/output embeddings

## Current production corpus

The checked local pipeline has produced:

| Split | Tokens |
| --- | ---: |
| Spanish base train | 247,104,665 |
| Spanish base validation | 12,895,574 |
| Marketing train | 463,293 |
| Marketing validation | 2,845 |

All four files use the same 16K tokenizer hash. The base corpus contains 295,470 unique
documents across 30 validated raw shards. A one-step CPU smoke run completed with the
exact 12,989,760 parameter model.

The 260M base target is complete. Before domain adaptation, collect 10-30 million
marketing tokens and a much larger document-disjoint marketing validation set. Select
the final checkpoint by held-out evaluation rather than token count alone.

### Resumable production collection

The production collector writes atomic 10,000-document shards and records an exact
SentencePiece token count. The local production manifest is complete at 260,000,239
tokens. The command used was:

```powershell
python scripts/collect_spanish_base_sharded.py --output-dir data/raw/spanish_base_production --target-tokens 260000000 --shard-documents 10000 --shuffle-buffer 10000 --seed 2026
```

If the connection or machine stops, run the identical command again. To deliberately
limit one session to a single shard, add `--max-new-documents 10000`. Validate every
completed session with:

```powershell
python scripts/validate_sharded_corpus.py --corpus-dir data/raw/spanish_base_production
```

Once the manifest status is `complete`, tokenize the production splits:

```powershell
python scripts/tokenize_corpus.py --input "data/raw/spanish_base_production/train-*.jsonl" --output data/tokenized/train.h5
python scripts/tokenize_corpus.py --input "data/raw/spanish_base_production/validation-*.jsonl" --output data/tokenized/validation.h5
```

## 1. Install

Install a CUDA-enabled PyTorch build for the target GPU first, then install this project:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# Install the CUDA-enabled PyTorch command produced by https://pytorch.org/get-started/locally/
pip install -e .
```

## 2. Train the tokenizer

For the digital-marketing specialization, first collect the licensed domain corpus:

```powershell
python scripts/collect_marketing_corpus.py --max-depth 1 --max-pages 1000 --max-categories 50 --validation-percent 5
```

The collector stores source URL, license, retrieval time, hash, and a deterministic
document-level train/validation split. Review `data/raw/marketing/manifest.json` before
using the result.

Build the broader Spanish-language base from the licensed Wikimedia dataset. Start with
a pilot before requesting 100,000 documents:

```powershell
pip install -e ".[train]"
python scripts/collect_spanish_base_corpus.py --output-dir data/raw/spanish_base_v2 --max-documents 10000 --validation-percent 5 --seed 2026 --shuffle-buffer 10000
```

Marketing-relevant documents are also written to `marketing_candidates` for review.
That file is a subset of the general split, so do not train with both copies.

Input may be plain text, JSONL with a `text` field, or `.jsonl.zst`:

```powershell
python scripts/train_tokenizer.py --input data/raw/spanish_base_v2/wikipedia_es_train.jsonl data/raw/marketing/wikipedia_marketing_train.jsonl --output-dir artifacts/tokenizer --vocab-size 16000
```

The tokenizer is a permanent part of the model. Do not retrain or replace it after
pretraining starts.

## 3. Tokenize the corpus

Create separate training and validation files from document-disjoint source splits:

```powershell
python scripts/tokenize_corpus.py --input data/raw/spanish_base_v2/wikipedia_es_train.jsonl --output data/tokenized/train.h5
python scripts/tokenize_corpus.py --input data/raw/spanish_base_v2/wikipedia_es_validation.jsonl --output data/tokenized/validation.h5
python scripts/tokenize_corpus.py --input data/raw/marketing/wikipedia_marketing_train.jsonl --output data/tokenized/marketing_train.h5
python scripts/tokenize_corpus.py --input data/raw/marketing/wikipedia_marketing_validation.jsonl --output data/tokenized/marketing_validation.h5
```

Each HDF5 records the tokenizer SHA-256, vocabulary size, and EOS id used to create it.

The examples above are intentionally one line each and work in both CMD and PowerShell.
Do not type a data filename by itself: it is input to a Python command, not an executable.

## 4. Pretrain

Start with a short run and inspect loss, samples, and checkpoint recovery:

```powershell
python scripts/pretrain_base.py --config configs/13m/pretrain.json --train_steps 100
```

Then launch the full configured run:

```powershell
python scripts/pretrain_base.py --config configs/13m/pretrain.json
```

### CPU-only training

The local Intel Core i5-1135G7 benchmark reached about 1,104 tokens/second at the full
1,024-token context. A complete pass over the training corpus is therefore expected to
take roughly 62 compute-hours, or about three days after evaluation and checkpoint
overhead. The CPU profile uses 16 micro-batches per optimizer step and 15,083 steps,
which covers 247,119,872 token positions:

```powershell
python scripts/pretrain_base.py --config configs/13m/pretrain_cpu.json
```

Each invocation runs for at most 12 hours, then saves and exits cleanly. It also writes
`artifacts/checkpoints/13m/base.pt` every 250 steps. Start the next 12-hour session by
resuming model, optimizer, and schedule with:

```powershell
python scripts/pretrain_base.py --config configs/13m/pretrain_cpu.json --resume artifacts/checkpoints/13m/base.pt
```

To chain every 12-hour session automatically from CMD, run this once:

```bat
scripts\train_cpu_automatic.bat
```

The launcher starts from scratch when no checkpoint exists, resumes when `base.pt`
exists, retries up to three transient failures, and stops by itself at step 15,083.

After the Spanish base converges, continue with domain-adaptive pretraining. This loads
the base weights but intentionally starts a new optimizer and learning-rate schedule:

```powershell
python scripts/pretrain_base.py --config configs/13m/marketing_adapt.json --init-from artifacts/checkpoints/13m/base.pt
```

Use `torchrun` for multiple GPUs. A 13M model normally needs only one modern GPU.

## 5. Instruction tuning

Prepare SFT data with the exact same tokenizer and train from the base checkpoint:

```powershell
python scripts/prepare_sft_data.py --context_length 1024 --tokenizer artifacts/tokenizer/tokenizer.model --out_dir data/tokenized

python scripts/train_sft.py --config configs/13m/sft.json
```

## Validation gates

Before a long run, require all of the following:

- the tokenizer tests pass and unknown-token rate is effectively zero
- the model overfits one tiny batch
- a checkpoint resumes with the same next-step loss
- validation loss falls on a document-disjoint split
- generated samples do not contain out-of-vocabulary ids
