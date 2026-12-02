"""Kavora AI — pre-training (and later fine-tuning) loop.

Single GPU:   python train/train.py --data DATA --out OUT
Kaggle 2×T4:  torchrun --nproc_per_node 2 train/train.py ...
Resumable: if OUT (or --resume) holds a checkpoint, training continues from it. Stops cleanly before
--time-limit-min so a Kaggle session (12 h max) always ends with a saved checkpoint.
"""
import argparse, json, math, os, shutil, sys, time

import numpy as np
import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kavora_ai.model import make_model, count_params  # noqa: E402
from kavora_ai import report  # noqa: E402

PROMPTS = ["ශ්‍රී ලංකාව", "එක දවසක් ", "The history of", "Once upon a time", "<|user|>\nඔයා කවුද?<|end|>\n<|assistant|>\n"]


def ddp_setup():
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        dist.init_process_group("nccl")
        rank = dist.get_rank(); local = int(os.environ["LOCAL_RANK"]); torch.cuda.set_device(local)
        return rank, dist.get_world_size(), f"cuda:{local}"
    return 0, 1, ("cuda" if torch.cuda.is_available() else "cpu")


class Mix:
    """Random windows from several uint16 token files, sampled by weight."""

    def __init__(self, data, split, weights, ctx, seed):
        self.arrs, self.w = [], []
        for lang, w in weights.items():
            p = os.path.join(data, f"{lang}_{split}.bin")
            if os.path.exists(p) and os.path.getsize(p) > (ctx + 1) * 2 and w > 0:
                self.arrs.append((lang, np.memmap(p, dtype=np.uint16, mode="r"))); self.w.append(w)
        self.w = np.array(self.w) / sum(self.w); self.ctx = ctx; self.rng = np.random.default_rng(seed)

    def batch(self, bs, device, lang_idx=None):
        x = np.empty((bs, self.ctx + 1), dtype=np.int64)
        for i in range(bs):
            k = lang_idx if lang_idx is not None else self.rng.choice(len(self.arrs), p=self.w)
            a = self.arrs[k][1]; s = self.rng.integers(0, len(a) - self.ctx - 1)
            x[i] = a[s:s + self.ctx + 1]
        t = torch.from_numpy(x).to(device, non_blocking=True)
        return t[:, :-1], t[:, 1:]


def lr_at(step, a):
    if step < a.warmup:
        return a.lr * (step + 1) / a.warmup
    p = min(1.0, (step - a.warmup) / max(1, a.steps - a.warmup))
    return a.min_lr + 0.5 * (a.lr - a.min_lr) * (1 + math.cos(math.pi * p))


def find_ckpt(*dirs):
    best = None
    for d in dirs:
        if not d or not os.path.isdir(d):
            continue
        for root, _, files in os.walk(d):
            if "trainer_state.json" in files and "model.safetensors" in files:
                st = json.load(open(os.path.join(root, "trainer_state.json")))
                if best is None or st["step"] > best[1]["step"]:
                    best = (root, st)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", default=None, help="extra dir to search for a checkpoint (e.g. previous Kaggle output)")
    ap.add_argument("--init", default=None, help="start from these weights (fine-tuning) instead of random")
    ap.add_argument("--size", default="small")
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--batch", type=int, default=32, help="per-GPU micro batch")
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--min-lr", type=float, default=6e-5)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--mix", default="si:0.55,en:0.45")
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--time-limit-min", type=float, default=0)
    ap.add_argument("--run-name", default="kavora-small")
    ap.add_argument("--compile", action="store_true")
    a = ap.parse_args()

    rank, world, device = ddp_setup(); master = rank == 0
    torch.manual_seed(1337 + rank)
    meta = json.load(open(os.path.join(a.data, "meta.json")))
    weights = {k: float(v) for k, v in (p.split(":") for p in a.mix.split(","))}
    train, val = Mix(a.data, "train", weights, a.ctx, 1337 + rank), Mix(a.data, "val", weights, a.ctx, 7)
    cuda = device.startswith("cuda")
    amp_dtype = torch.float16 if cuda and not torch.cuda.is_bf16_supported() else torch.bfloat16

    ck = find_ckpt(a.out, a.resume)
    if ck:
        from transformers import LlamaForCausalLM
        model = LlamaForCausalLM.from_pretrained(ck[0], torch_dtype=torch.float32); start = ck[1]["step"]; tokens = ck[1]["tokens"]
        if master:
            print(f"resuming from {ck[0]} step {start}", flush=True)
    elif a.init:
        from transformers import LlamaForCausalLM
        model = LlamaForCausalLM.from_pretrained(a.init, torch_dtype=torch.float32); start = tokens = 0
    else:
        model = make_model(a.size, meta["vocab"], ctx=max(1024, a.ctx), special=meta["special"]); start = tokens = 0
    model.to(device)
    nparams = count_params(model)
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    nodecay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd}, {"params": nodecay, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95), eps=1e-8, fused=cuda)
    if ck and os.path.exists(os.path.join(ck[0], "optimizer.pt")):
        opt.load_state_dict(torch.load(os.path.join(ck[0], "optimizer.pt"), map_location=device))
    scaler = torch.amp.GradScaler("cuda", enabled=cuda and amp_dtype == torch.float16)
    raw = model
    if a.compile and cuda:
        model = torch.compile(model)
    if world > 1:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[int(os.environ["LOCAL_RANK"])])

    if master:
        print(f"model {a.size}: {nparams/1e6:.1f}M params · world {world} · device {device} · amp {amp_dtype}", flush=True)
        report.send("run", sync=True, name=a.run_name, status="running", model_size=a.size, params=nparams, step=start, tokens=tokens,
                    config={k: v for k, v in vars(a).items()}, data=meta.get("files"))

    @torch.no_grad()
    def evaluate(iters=20):
        raw.eval(); out = {}
        for k, (lang, _) in enumerate(val.arrs):
            ls = []
            for _ in range(iters):
                x, y = val.batch(a.batch, device, k)
                with torch.autocast(device_type="cuda" if cuda else "cpu", dtype=amp_dtype, enabled=cuda):
                    logits = raw(input_ids=x).logits
                ls.append(torch.nn.functional.cross_entropy(logits.float().view(-1, logits.size(-1)), y.reshape(-1)).item())
            out[lang] = sum(ls) / len(ls)
        raw.train(); return out

    @torch.no_grad()
    def samples(tok):
        raw.eval(); res = []
        for p in PROMPTS:
            ids = torch.tensor([tok.encode(p).ids], device=device)
            g = raw.generate(ids, max_new_tokens=60, do_sample=True, temperature=0.8, top_k=50, pad_token_id=meta["special"]["<|pad|>"],
                             eos_token_id=meta["eos"])
            res.append({"prompt": p, "output": tok.decode(g[0, ids.shape[1]:].tolist())})
        raw.train(); return res

    def save(step, final=False):
        if not master:
            return
        d = os.path.join(a.out, "checkpoint")
        tmp = d + ".tmp"; shutil.rmtree(tmp, ignore_errors=True)
        raw.save_pretrained(tmp, safe_serialization=True)
        torch.save(opt.state_dict(), os.path.join(tmp, "optimizer.pt"))
        for f in os.listdir(os.path.join(a.data, "tokenizer")):
            shutil.copy(os.path.join(a.data, "tokenizer", f), tmp)
        json.dump({"step": step, "tokens": tokens, "size": a.size, "run": a.run_name, "time": time.time()}, open(os.path.join(tmp, "trainer_state.json"), "w"))
        shutil.rmtree(d, ignore_errors=True); os.replace(tmp, d)
        print(f"saved step {step}", flush=True)
        report.send("checkpoint", name=a.run_name, step=step, tokens=tokens, final=final)

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(a.data, "tokenizer", "tokenizer.json"))
    t_start = time.time(); t0 = time.time(); tok_since = 0; step = start
    model.train()
    while step < a.steps:
        lr = lr_at(step, a)
        for g in opt.param_groups:
            g["lr"] = lr
        loss_acc = 0.0
        for micro in range(a.accum):
            x, y = train.batch(a.batch, device)
            sync = micro == a.accum - 1
            ctx = model.no_sync() if (world > 1 and not sync) else torch.enable_grad()
            with ctx:
                with torch.autocast(device_type="cuda" if cuda else "cpu", dtype=amp_dtype, enabled=cuda):
                    logits = model(input_ids=x).logits
                    loss = torch.nn.functional.cross_entropy(logits.float().view(-1, logits.size(-1)), y.reshape(-1)) / a.accum
                scaler.scale(loss).backward()
            loss_acc += loss.item()
        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(raw.parameters(), 1.0).item()
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
        step += 1
        n = a.batch * a.accum * a.ctx * world; tokens += n; tok_since += n
        if master and step % a.log_every == 0:
            dt = time.time() - t0; tps = tok_since / dt; t0 = time.time(); tok_since = 0
            print(f"step {step} loss {loss_acc:.4f} lr {lr:.2e} gn {gn:.2f} {tps/1e3:.1f}k tok/s tokens {tokens/1e6:.1f}M", flush=True)
            report.send("metric", name=a.run_name, step=step, tokens=tokens, loss=loss_acc, lr=lr, grad_norm=gn, tok_per_s=tps)
        if master and (step % a.eval_every == 0 or step == a.steps):
            ev = evaluate(); sm = samples(tok)
            print("eval", step, ev, flush=True)
            for s in sm[:3]:
                print("  >", s["prompt"], "→", s["output"][:120].replace("\n", " "), flush=True)
            report.send("metric", name=a.run_name, step=step, tokens=tokens, val_loss_si=ev.get("si"), val_loss_en=ev.get("en"))
            report.send("samples", name=a.run_name, step=step, samples=sm)
        if step % a.save_every == 0:
            save(step)
        stop = a.time_limit_min and (time.time() - t_start) / 60 > a.time_limit_min
        if world > 1:
            f = torch.tensor([1.0 if stop else 0.0], device=device); dist.all_reduce(f); stop = f.item() > 0
        if stop:
            if master:
                print("time limit reached → saving and stopping", flush=True)
            break
    if step % a.save_every != 0:
        save(step, final=step >= a.steps)
    if master:
        report.send("run", sync=True, name=a.run_name, status="done" if step >= a.steps else "paused", step=step, tokens=tokens)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
