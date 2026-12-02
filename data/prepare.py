"""Kavora AI — data pipeline (runs on GitHub Actions; small smoke runs work anywhere).

download → clean → train bilingual tokenizer → tokenize → uint16 .bin shards + meta.json

Sources (all open):
  Sinhala : Wikipedia (wikimedia/wikipedia 20231101.si)  +  mC4 Sinhala (allenai/c4 multilingual, 64 shards)
  English : FineWeb-Edu (HuggingFaceFW/fineweb-edu sample/10BT)  — or TinyStories for smoke tests
Memory-light: everything streams, so it also runs on a 1 GB machine with small limits.
"""
import argparse, gzip, hashlib, io, json, os, random, re, sys, time, unicodedata, urllib.request

import numpy as np

HF = "https://huggingface.co/datasets"
SI_WIKI = f"{HF}/wikimedia/wikipedia/resolve/main/20231101.si/train-00000-of-00001.parquet"
SI_C4 = f"{HF}/allenai/c4/resolve/main/multilingual/c4-si.tfrecord-{{:05d}}-of-00064.json.gz"
EN_FINEWEB = f"{HF}/HuggingFaceFW/fineweb-edu/resolve/main/sample/10BT/{{:03d}}_00000.parquet"
EN_TINY = f"{HF}/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt"

SPECIAL = ["<|endoftext|>", "<|pad|>", "<|system|>", "<|user|>", "<|assistant|>", "<|end|>"]
SI_RANGE = re.compile(r"[\u0D80-\u0DFF]")
LETTER = re.compile(r"[^\W\d_]", re.UNICODE)
# Pre-tokenizer: keep Sinhala letters + vowel signs (\p{M}) + ZWJ/ZWNJ together so BPE can learn whole syllables/words
PRETOK = r" ?[\p{L}\p{M}\u200c\u200d]+| ?\p{N}{1,3}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def fetch(url, dst):
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return dst
    tmp = dst + ".part"
    for attempt in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "kavora-ai"}), timeout=120) as r, open(tmp, "wb") as f:
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
            os.replace(tmp, dst)
            return dst
        except Exception as e:
            log("retry", url, e)
            time.sleep(5 * (attempt + 1))
    raise RuntimeError("download failed: " + url)


# ---------------------------------------------------------------- cleaning
def norm(t):
    t = unicodedata.normalize("NFC", t.replace("\r\n", "\n").replace("\u00a0", " "))
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def si_ok(t, min_chars=200):
    if len(t) < min_chars:
        return False
    letters = LETTER.findall(t[:4000])
    if not letters:
        return False
    return len(SI_RANGE.findall(t[:4000])) / len(letters) > 0.6


def en_ok(t, min_chars=200):
    if len(t) < min_chars:
        return False
    sample = t[:4000]
    asc = sum(1 for c in sample if c.isascii())
    return asc / len(sample) > 0.95


BOILER = re.compile(r"(cookie|javascript|all rights reserved|©|copyright|subscribe|click here|log ?in|sign ?up)", re.I)


def strip_boiler(t):
    out = [ln for ln in t.split("\n") if not (len(ln) < 80 and BOILER.search(ln))]
    return "\n".join(out)


class Dedup:
    def __init__(self):
        self.seen = set()

    def new(self, t):
        h = hashlib.blake2b(re.sub(r"\s+", "", t[:300]).encode(), digest_size=8).digest()
        if h in self.seen:
            return False
        self.seen.add(h)
        return True


# ---------------------------------------------------------------- sources
def iter_parquet(path, column="text", batch=256):
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    for b in pf.iter_batches(batch_size=batch, columns=[column]):
        for t in b.column(0).to_pylist():
            if t:
                yield t


def iter_si(cache, c4_shards, limit):
    dd, n = Dedup(), 0
    wiki = fetch(SI_WIKI, os.path.join(cache, "si_wiki.parquet"))
    for t in iter_parquet(wiki):
        t = norm(t)
        if si_ok(t, 120) and dd.new(t):
            yield "wiki", t; n += 1
            if limit and n >= limit:
                return
    for i in range(c4_shards):
        p = fetch(SI_C4.format(i), os.path.join(cache, f"c4si_{i:02d}.json.gz"))
        with gzip.open(p, "rt", encoding="utf-8") as f:
            for line in f:
                t = norm(strip_boiler(json.loads(line)["text"]))
                if si_ok(t) and dd.new(t):
                    yield "c4", t; n += 1
                    if limit and n >= limit:
                        return
        os.remove(p)                       # keep disk small on CI


def iter_en(cache, source, files, limit):
    dd, n = Dedup(), 0
    if source == "tiny":
        p = fetch(EN_TINY, os.path.join(cache, "tinystories_valid.txt"))
        buf = []
        with open(p, encoding="utf-8") as f:
            for line in f:
                if "<|endoftext|>" in line:
                    t = norm("".join(buf)); buf = []
                    if len(t) > 100 and dd.new(t):
                        yield "tiny", t; n += 1
                        if limit and n >= limit:
                            return
                else:
                    buf.append(line)
        return
    for i in range(files):
        p = fetch(EN_FINEWEB.format(i), os.path.join(cache, f"fineweb_{i:03d}.parquet"))
        for t in iter_parquet(p):
            t = norm(t)
            if en_ok(t) and dd.new(t):
                yield "fineweb", t; n += 1
                if limit and n >= limit:
                    os.remove(p); return
        os.remove(p)


# ---------------------------------------------------------------- tokenizer
def train_tokenizer(sample_files, vocab, out_dir):
    from tokenizers import Tokenizer, Regex, decoders, models, normalizers, pre_tokenizers, trainers, processors
    tok = Tokenizer(models.BPE(byte_fallback=False))
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(PRETOK), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    tok.post_processor = processors.ByteLevel(trim_offsets=False)
    tr = trainers.BpeTrainer(vocab_size=vocab, min_frequency=2, special_tokens=SPECIAL,
                             initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tok.train(sample_files, tr)
    os.makedirs(out_dir, exist_ok=True)
    tok.save(os.path.join(out_dir, "tokenizer.json"))
    # HF / transformers.js companion files
    json.dump({"tokenizer_class": "PreTrainedTokenizerFast", "bos_token": None, "eos_token": "<|endoftext|>",
               "pad_token": "<|pad|>", "unk_token": None, "model_max_length": 1024, "clean_up_tokenization_spaces": False,
               "add_bos_token": False, "add_eos_token": False,
               "chat_template": "{% for m in messages %}<|{{ m['role'] }}|>\n{{ m['content'] }}<|end|>\n{% endfor %}{% if add_generation_prompt %}<|assistant|>\n{% endif %}"},
              open(os.path.join(out_dir, "tokenizer_config.json"), "w"), indent=1)
    json.dump({"eos_token": "<|endoftext|>", "pad_token": "<|pad|>"}, open(os.path.join(out_dir, "special_tokens_map.json"), "w"))
    return tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/out")
    ap.add_argument("--cache", default="data/cache")
    ap.add_argument("--si-c4-shards", type=int, default=64)
    ap.add_argument("--si-limit", type=int, default=0, help="max Sinhala docs (0 = all)")
    ap.add_argument("--en-source", choices=["fineweb", "tiny"], default="fineweb")
    ap.add_argument("--en-files", type=int, default=2)
    ap.add_argument("--en-limit", type=int, default=0)
    ap.add_argument("--en-ratio", type=float, default=1.0, help="stop English at this × Sinhala bytes (balance)")
    ap.add_argument("--vocab", type=int, default=16384)
    ap.add_argument("--tok-sample-mb", type=int, default=400)
    ap.add_argument("--val-frac", type=float, default=0.005)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); os.makedirs(a.cache, exist_ok=True)
    rng = random.Random(1234)

    # 1) clean text → jsonl (one doc per line)
    stats = {"si": {}, "en": {}}
    si_path, en_path = os.path.join(a.cache, "si.jsonl"), os.path.join(a.cache, "en.jsonl")
    si_bytes = 0
    with open(si_path, "w", encoding="utf-8") as f:
        for src, t in iter_si(a.cache, a.si_c4_shards, a.si_limit):
            f.write(json.dumps({"t": t}, ensure_ascii=False) + "\n")
            s = stats["si"].setdefault(src, {"docs": 0, "chars": 0}); s["docs"] += 1; s["chars"] += len(t)
            si_bytes += len(t.encode())
            if sum(v["docs"] for v in stats["si"].values()) % 20000 == 0:
                log("si", stats["si"])
    log("Sinhala done", stats["si"], f"{si_bytes/1e6:.0f} MB")
    en_budget = si_bytes * a.en_ratio / 2.2      # Sinhala UTF-8 is ~2.2× bytes per char vs English → balance by chars
    en_chars = 0
    with open(en_path, "w", encoding="utf-8") as f:
        for src, t in iter_en(a.cache, a.en_source, a.en_files, a.en_limit):
            f.write(json.dumps({"t": t}, ensure_ascii=False) + "\n")
            s = stats["en"].setdefault(src, {"docs": 0, "chars": 0}); s["docs"] += 1; s["chars"] += len(t)
            en_chars += len(t)
            if a.en_ratio and en_chars > en_budget:
                break
    log("English done", stats["en"])

    # 2) tokenizer sample (balanced)
    samp = []
    for lang, p in (("si", si_path), ("en", en_path)):
        sp = os.path.join(a.cache, f"tok_sample_{lang}.txt"); samp.append(sp)
        budget = a.tok_sample_mb * 1e6 / 2
        with open(p, encoding="utf-8") as fi, open(sp, "w", encoding="utf-8") as fo:
            n = 0
            for line in fi:
                t = json.loads(line)["t"]; fo.write(t + "\n\n"); n += len(t.encode())
                if n > budget:
                    break
    log("training tokenizer", a.vocab)
    tok = train_tokenizer(samp, a.vocab, os.path.join(a.out, "tokenizer"))
    for sp in samp:
        os.remove(sp)
    eos = tok.token_to_id("<|endoftext|>")

    # 3) tokenize → uint16 bins (train/val per language)
    assert a.vocab <= 65535
    meta = {"vocab": a.vocab, "eos": eos, "special": {s: tok.token_to_id(s) for s in SPECIAL}, "files": {}, "stats": stats}
    for lang, p in (("si", si_path), ("en", en_path)):
        ftr = open(os.path.join(a.out, f"{lang}_train.bin"), "wb"); fva = open(os.path.join(a.out, f"{lang}_val.bin"), "wb")
        ntr = nva = chars = 0; batch = []

        def flush():
            nonlocal ntr, nva
            for enc in tok.encode_batch(batch):
                ids = np.array(enc.ids + [eos], dtype=np.uint16)
                if rng.random() < a.val_frac:
                    fva.write(ids.tobytes()); nva += len(ids)
                else:
                    ftr.write(ids.tobytes()); ntr += len(ids)
            batch.clear()
        with open(p, encoding="utf-8") as fi:
            for line in fi:
                t = json.loads(line)["t"]; chars += len(t); batch.append(t)
                if len(batch) >= 512:
                    flush()
        if batch:
            flush()
        ftr.close(); fva.close()
        meta["files"][lang] = {"train_tokens": ntr, "val_tokens": nva, "chars": chars, "chars_per_token": round(chars / max(1, ntr + nva), 3)}
        log(lang, meta["files"][lang])
        os.remove(p)
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1, ensure_ascii=False)
    log("DONE", json.dumps(meta["files"]))


if __name__ == "__main__":
    main()
