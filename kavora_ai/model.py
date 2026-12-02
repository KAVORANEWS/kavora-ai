"""Kavora AI model definitions.

Llama-style decoder (RoPE, RMSNorm, SwiGLU) built with Hugging Face `LlamaForCausalLM`, so the trained
model exports straight to ONNX and runs in the browser with transformers.js (no server needed).
"""
from transformers import LlamaConfig, LlamaForCausalLM

SIZES = {
    # name: hidden, layers, heads, kv_heads, ffn
    "tiny":  dict(hidden_size=128, num_hidden_layers=2,  num_attention_heads=4, num_key_value_heads=4, intermediate_size=384),
    "small": dict(hidden_size=512, num_hidden_layers=10, num_attention_heads=8, num_key_value_heads=8, intermediate_size=1408),
    "base":  dict(hidden_size=768, num_hidden_layers=12, num_attention_heads=12, num_key_value_heads=4, intermediate_size=2048),
}


def make_config(size, vocab, ctx=1024, special=None):
    special = special or {}
    return LlamaConfig(
        vocab_size=vocab, max_position_embeddings=ctx, rms_norm_eps=1e-5, rope_theta=10000.0,
        tie_word_embeddings=True, hidden_act="silu", attention_bias=False, mlp_bias=False,
        bos_token_id=special.get("<|endoftext|>", 0), eos_token_id=special.get("<|endoftext|>", 0),
        pad_token_id=special.get("<|pad|>", 1), use_cache=True, **SIZES[size])


def make_model(size, vocab, ctx=1024, special=None):
    m = LlamaForCausalLM(make_config(size, vocab, ctx, special))
    return m


def count_params(m):
    return sum(p.numel() for p in m.parameters())
