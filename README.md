# Kavora AI

**අපේම AI model එක** — a Sinhala + English language model trained **from scratch**, using only free services.

| Part | Service | What it does |
|---|---|---|
| Data pipeline | **GitHub Actions** | Downloads Sinhala (Wikipedia + mC4) and English (FineWeb-Edu) text, cleans + dedups it, trains a bilingual BPE tokenizer, tokenizes to uint16 shards, uploads a private Kaggle dataset |
| Training | **Kaggle** (2× T4 GPU, 30 h/week free) | Llama-style decoder, fp16, DDP, cosine LR, resumable ≤ 11.5 h sessions; GitHub Actions auto-continues sessions until done |
| Telemetry + data | **Supabase** | Runs, live loss curves, generated samples, model registry, chats, 👍/✏️ feedback and teach pairs (fine-tuning data); RLS owner-only |
| App | **GitHub Pages** | Private login; the model runs **in your browser** (transformers.js + ONNX int8) — no server, no API cost |

## Model
- `small`: ~40 M params — hidden 512, 10 layers, 8 heads, SwiGLU 1408, RoPE, tied embeddings, vocab 16 384, context 512 (1024 max)
- Tokenizer: byte-level BPE with a Sinhala-aware pre-tokenizer (letters + vowel signs + ZWJ stay together) → ~3.4 chars/token on Sinhala

## Pipeline
```
data.yml   → kavora-ai-data (Kaggle dataset)
train.yml  → Kaggle kernel kavora-ai-train (repeats every 2 h until STEPS) → kavora-ai-ckpt (Kaggle dataset)
export.yml → ONNX int8 → web/models/<name> → GitHub Pages
```
Stage 2 (after pre-training): chat fine-tuning on the Teach pairs + 👍/✏️ chat answers stored in Supabase.

## Local
```
pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install -r requirements.txt
python data/prepare.py --si-c4-shards 0 --si-limit 2000 --en-source tiny --en-limit 3000 --vocab 4096 --out /tmp/d --cache /tmp/c
python train/train.py --data /tmp/d --out /tmp/r --size tiny --ctx 128 --batch 8 --accum 1 --steps 200
python export/export_onnx.py /tmp/r/checkpoint web/models/my-test
```
Secrets (GitHub): `KAGGLE_API_TOKEN`, `KAI_INGEST_TOKEN` · variable: `KAGGLE_USERNAME`.
The Kaggle kernel reads the ingest token from the private dataset `kavora-ai-secret` (`ingest.txt`).
