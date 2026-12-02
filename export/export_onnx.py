"""Export a Kavora AI checkpoint → transformers.js browser model (ONNX + int8 quantized).

python export/export_onnx.py CHECKPOINT_DIR web/models/kavora-small

Writes: config.json, generation_config.json, tokenizer*.json, onnx/model.onnx, onnx/model_quantized.onnx
I/O names follow transformers.js decoder conventions (input_ids, attention_mask, position_ids,
past_key_values.N.key/value → logits, present.N.key/value). A pure-torch re-implementation of the Llama
forward pass is traced (version-proof) and checked against the Hugging Face model before writing.
"""
import json, os, shutil, sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class Exportable(nn.Module):
    def __init__(self, hf):
        super().__init__()
        c = hf.config; self.c = c
        self.L, self.H, self.KV = c.num_hidden_layers, c.num_attention_heads, c.num_key_value_heads
        self.D = c.hidden_size // c.num_attention_heads; self.eps = c.rms_norm_eps
        m = hf.model
        self.emb = m.embed_tokens.weight
        self.layers = m.layers; self.norm_w = m.norm.weight
        self.lm = hf.lm_head.weight
        theta = getattr(c, "rope_theta", None) or (getattr(c, "rope_parameters", None) or {}).get("rope_theta", 10000.0)
        inv = 1.0 / (theta ** (torch.arange(0, self.D, 2, dtype=torch.float32) / self.D))
        self.register_buffer("inv_freq", inv, persistent=False)

    def rms(self, x, w):
        return w * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps))

    @staticmethod
    def rot(x):
        h = x.shape[-1] // 2
        return torch.cat((-x[..., h:], x[..., :h]), dim=-1)

    def forward(self, input_ids, attention_mask, position_ids, *past):
        B, S = input_ids.shape
        x = F.embedding(input_ids, self.emb)
        freqs = position_ids.unsqueeze(-1).float() * self.inv_freq          # B,S,D/2
        emb = torch.cat((freqs, freqs), dim=-1)
        cos, sin = emb.cos().unsqueeze(1), emb.sin().unsqueeze(1)           # B,1,S,D
        P = past[0].shape[2]; T = P + S
        q_pos = torch.arange(S, device=x.device).unsqueeze(1) + P            # S,1
        k_pos = torch.arange(T, device=x.device).unsqueeze(0)                # 1,T
        causal = (k_pos <= q_pos).unsqueeze(0).unsqueeze(0)                  # 1,1,S,T
        pad = attention_mask[:, None, None, :].bool()                        # B,1,1,T
        bias = torch.where(causal & pad, torch.tensor(0.0), torch.tensor(-1e9))
        presents = []
        for i, lyr in enumerate(self.layers):
            h = self.rms(x, lyr.input_layernorm.weight)
            a = lyr.self_attn
            q = F.linear(h, a.q_proj.weight).view(B, S, self.H, self.D).transpose(1, 2)
            k = F.linear(h, a.k_proj.weight).view(B, S, self.KV, self.D).transpose(1, 2)
            v = F.linear(h, a.v_proj.weight).view(B, S, self.KV, self.D).transpose(1, 2)
            q = q * cos + self.rot(q) * sin
            k = k * cos + self.rot(k) * sin
            k = torch.cat([past[2 * i], k], dim=2); v = torch.cat([past[2 * i + 1], v], dim=2)
            presents += [k, v]
            if self.KV != self.H:
                rep = self.H // self.KV
                k = k.repeat_interleave(rep, dim=1); v = v.repeat_interleave(rep, dim=1)
            att = (q @ k.transpose(-1, -2)) / (self.D ** 0.5) + bias
            o = (att.softmax(-1) @ v).transpose(1, 2).reshape(B, S, self.H * self.D)
            x = x + F.linear(o, a.o_proj.weight)
            h = self.rms(x, lyr.post_attention_layernorm.weight)
            mlp = lyr.mlp
            x = x + F.linear(F.silu(F.linear(h, mlp.gate_proj.weight)) * F.linear(h, mlp.up_proj.weight), mlp.down_proj.weight)
        x = self.rms(x, self.norm_w)
        return (F.linear(x, self.lm), *presents)


def main(ckpt, out):
    from transformers import LlamaForCausalLM
    hf = LlamaForCausalLM.from_pretrained(ckpt, torch_dtype=torch.float32).eval()
    ex = Exportable(hf).eval()
    c = hf.config; L, KV, D = ex.L, ex.KV, ex.D

    # 1) numerical check vs Hugging Face
    ids = torch.randint(10, c.vocab_size, (1, 12))
    with torch.no_grad():
        ref = hf(input_ids=ids).logits
        empty = [torch.zeros(1, KV, 0, D) for _ in range(2 * L)]
        mine = ex(ids, torch.ones_like(ids), torch.arange(12)[None], *empty)[0]
        err = (ref - mine).abs().max().item()
        # incremental decoding must match too
        o1 = ex(ids[:, :8], torch.ones(1, 8, dtype=torch.long), torch.arange(8)[None], *empty)
        o2 = ex(ids[:, 8:], torch.ones(1, 12, dtype=torch.long), torch.arange(8, 12)[None], *o1[1:])
        err2 = (ref[:, 8:] - o2[0]).abs().max().item()
    print(f"max |Δlogits| full={err:.2e} incremental={err2:.2e}")
    assert err < 1e-3 and err2 < 1e-3, "export mismatch"

    # 2) ONNX export
    os.makedirs(os.path.join(out, "onnx"), exist_ok=True)
    past = [torch.zeros(1, KV, 3, D) for _ in range(2 * L)]
    names_in = ["input_ids", "attention_mask", "position_ids"] + [f"past_key_values.{i}.{t}" for i in range(L) for t in ("key", "value")]
    names_out = ["logits"] + [f"present.{i}.{t}" for i in range(L) for t in ("key", "value")]
    dyn = {"input_ids": {0: "batch_size", 1: "sequence_length"}, "attention_mask": {0: "batch_size", 1: "total_sequence_length"},
           "position_ids": {0: "batch_size", 1: "sequence_length"}, "logits": {0: "batch_size", 1: "sequence_length"}}
    for n in names_in[3:]:
        dyn[n] = {0: "batch_size", 2: "past_sequence_length"}
    for n in names_out[1:]:
        dyn[n] = {0: "batch_size", 2: "total_sequence_length"}
    path = os.path.join(out, "onnx", "model.onnx")
    torch.onnx.export(ex, (torch.ones(1, 2, dtype=torch.long), torch.ones(1, 5, dtype=torch.long), torch.tensor([[3, 4]]), *past), path,
                      input_names=names_in, output_names=names_out, dynamic_axes=dyn, opset_version=17, do_constant_folding=True, dynamo=False)

    # 3) int8 dynamic quantization (what the browser loads: dtype "q8")
    from onnxruntime.quantization import quantize_dynamic, QuantType
    qpath = os.path.join(out, "onnx", "model_quantized.onnx")
    quantize_dynamic(path, qpath, weight_type=QuantType.QInt8)

    # 4) check ONNX runtime output
    import onnxruntime as ort
    for p in (path, qpath):
        s = ort.InferenceSession(p, providers=["CPUExecutionProvider"])
        feed = {"input_ids": ids.numpy(), "attention_mask": np.ones((1, 12), np.int64), "position_ids": np.arange(12)[None].astype(np.int64)}
        for n in names_in[3:]:
            feed[n] = np.zeros((1, KV, 0, D), np.float32)
        lo = s.run(["logits"], feed)[0]
        agree = (lo[0].argmax(-1) == ref[0].numpy().argmax(-1)).mean()
        print(f"{os.path.basename(p)}: {os.path.getsize(p)/1e6:.1f} MB · top-1 agreement {agree*100:.0f}%")

    # 5) config + tokenizer for transformers.js
    cfg = c.to_dict(); cfg.update({"architectures": ["LlamaForCausalLM"], "model_type": "llama", "use_cache": True,
                                   "transformers.js_config": {"dtype": "q8", "kv_cache_dtype": "float32"}})
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=1)
    json.dump({"bos_token_id": c.bos_token_id, "eos_token_id": c.eos_token_id, "pad_token_id": c.pad_token_id,
               "do_sample": True, "temperature": 0.8, "top_k": 50, "repetition_penalty": 1.15, "max_new_tokens": 200},
              open(os.path.join(out, "generation_config.json"), "w"), indent=1)
    for f in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        if os.path.exists(os.path.join(ckpt, f)):
            shutil.copy(os.path.join(ckpt, f), out)
    st = os.path.join(ckpt, "trainer_state.json")
    info = json.load(open(st)) if os.path.exists(st) else {}
    info.update({"params": sum(p.numel() for p in hf.parameters()), "size_mb": round(os.path.getsize(qpath) / 1e6, 1)})
    json.dump(info, open(os.path.join(out, "kavora.json"), "w"), indent=1)
    print("exported →", out, info)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
