"""Stage 2 — chat fine-tuning (SFT) on Teach pairs + 👍/✏️ chat answers from Supabase.

python train/sft.py --init CKPT --out OUT [--extra pairs.jsonl] [--epochs 3]
Loss is computed on assistant tokens only. Output: OUT/checkpoint (same format → export_onnx.py works).
"""
import argparse, json, math, os, random, sys, time, urllib.request
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from transformers import AutoTokenizer, LlamaForCausalLM
from kavora_ai import report

SYSTEM = "ඔබ Kavora AI — සිංහල සහ English දෙකම කතා කරන, උදව් කරන AI සහායකයෙක්."


def fetch_pairs():
    tok = os.environ.get("KAI_INGEST_TOKEN")
    if not tok:
        return []
    url = os.environ.get("KAI_INGEST_URL", "https://oqreqwvmawkvahcvsejx.supabase.co/functions/v1/kai-ingest")
    r = urllib.request.Request(url, data=json.dumps({"kind": "teach_export"}).encode(), headers={"x-kai-token": tok, "content-type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=60)).get("pairs", [])


def encode(tk, p, ctx):
    pre = tk.encode(f"<|system|>\n{SYSTEM}<|end|>\n<|user|>\n{p['prompt'].strip()}<|end|>\n<|assistant|>\n", add_special_tokens=False)
    ans = tk.encode(p["answer"].strip() + "<|end|>", add_special_tokens=False)
    ids = (pre + ans)[:ctx]
    lab = ([-100] * len(pre) + ans)[:ctx]
    return ids, lab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True); ap.add_argument("--out", required=True); ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--epochs", type=float, default=3); ap.add_argument("--lr", type=float, default=5e-5); ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--ctx", type=int, default=512); ap.add_argument("--run-name", default="kavora-sft")
    a = ap.parse_args()
    pairs = fetch_pairs()
    for f in a.extra:
        pairs += [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]
    pairs = [p for p in pairs if p.get("prompt") and p.get("answer")]
    print("pairs:", len(pairs)); assert pairs, "no training pairs (add some on the Teach page)"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tk = AutoTokenizer.from_pretrained(a.init); model = LlamaForCausalLM.from_pretrained(a.init).to(dev)
    data = [encode(tk, p, a.ctx) for p in pairs]
    steps = max(1, math.ceil(len(data) * a.epochs / a.batch))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
    amp = torch.autocast(dev, dtype=torch.float16 if dev == "cuda" and not torch.cuda.is_bf16_supported() else torch.bfloat16, enabled=dev == "cuda")
    scaler = torch.amp.GradScaler(enabled=dev == "cuda" and not torch.cuda.is_bf16_supported())
    report.send("run", sync=True, name=a.run_name, status="running", model_size="sft", step=0, config=vars(a), notes=f"{len(pairs)} chat pairs")
    model.train(); order = []; t0 = time.time(); pad = tk.pad_token_id or 0
    for step in range(1, steps + 1):
        if len(order) < a.batch:
            order += random.sample(range(len(data)), len(data))
        b = [data[order.pop()] for _ in range(min(a.batch, len(data)))]
        L = max(len(x[0]) for x in b)
        ids = torch.tensor([x[0] + [pad] * (L - len(x[0])) for x in b], device=dev)
        lab = torch.tensor([x[1] + [-100] * (L - len(x[1])) for x in b], device=dev)
        att = torch.tensor([[1] * len(x[0]) + [0] * (L - len(x[0])) for x in b], device=dev)
        for g in opt.param_groups:
            g["lr"] = a.lr * min(1, step / 20) * (0.5 * (1 + math.cos(math.pi * step / steps)) * 0.9 + 0.1)
        with amp:
            loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
        scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
        if step % 10 == 0 or step == steps:
            print(f"step {step}/{steps} loss {loss.item():.3f} {time.time() - t0:.0f}s", flush=True)
            report.send("metric", name=a.run_name, step=step, loss=loss.item(), lr=opt.param_groups[0]["lr"])
    model.eval()
    q = tk(f"<|system|>\n{SYSTEM}<|end|>\n<|user|>\n{pairs[0]['prompt']}<|end|>\n<|assistant|>\n", return_tensors="pt").to(dev)
    out = model.generate(**q, max_new_tokens=60, do_sample=False, eos_token_id=tk.convert_tokens_to_ids("<|end|>"))
    sample = tk.decode(out[0, q["input_ids"].shape[1]:], skip_special_tokens=True); print("sample:", sample)
    ck = os.path.join(a.out, "checkpoint"); os.makedirs(ck, exist_ok=True)
    model.save_pretrained(ck); tk.save_pretrained(ck)
    st = json.load(open(os.path.join(a.init, "trainer_state.json"))) if os.path.exists(os.path.join(a.init, "trainer_state.json")) else {}
    json.dump({**st, "sft_steps": steps, "sft_pairs": len(pairs), "run": a.run_name}, open(os.path.join(ck, "trainer_state.json"), "w"))
    report.flush()
    report.send("samples", sync=True, name=a.run_name, step=steps, samples=[{"prompt": pairs[0]["prompt"], "output": sample}])
    report.send("run", sync=True, name=a.run_name, status="done", step=steps)


if __name__ == "__main__":
    main()
