# test_stream_llm.py  (place in InfLLM/)
import torch
from inf_llm.attention.rope import RotaryEmbeddingESM
from inf_llm.attention.stream_llm import stream_llm_forward

# --- Config (small values for quick testing) ---
batch_size  = 1
seq_len     = 20     # number of tokens this step
num_heads   = 4
num_heads_kv = 4
dim_head    = 16
n_local     = 8      # sliding window size
n_init      = 4      # number of attention sink tokens
hidden_dim  = num_heads * dim_head   # 64

device = "cpu"       # change to "cuda" if available
dtype  = torch.float32

# --- Fake linear projections (no real model needed) ---
project_q   = torch.nn.Linear(hidden_dim, hidden_dim, bias=False).to(device)
project_k   = torch.nn.Linear(hidden_dim, hidden_dim, bias=False).to(device)
project_v   = torch.nn.Linear(hidden_dim, hidden_dim, bias=False).to(device)
attention_out = torch.nn.Linear(hidden_dim, hidden_dim, bias=False).to(device)

# --- RoPE ---
rope = RotaryEmbeddingESM(dim=dim_head, base=10000).to(device)

# --- Build the patched forward ---
forward = stream_llm_forward(n_local=n_local, n_init=n_init, fattn=False)

# --- Fake inputs ---
query     = torch.randn(batch_size, seq_len, hidden_dim, device=device, dtype=dtype)
key_value = query  # self-attention: Q and KV come from same hidden states

print("=== INPUTS ===")
print(f"query shape:     {query.shape}")
print(f"key_value shape: {key_value.shape}")
print(f"past_key_value:  None (first call)")

# --- Run forward (no past cache) ---
class FakeAttnModule: pass
self = FakeAttnModule()

score, kv_cache = forward(
    self, query, key_value,
    position_bias=rope,
    use_cache=True,
    past_key_value=None,
    project_q=project_q, project_k=project_k, project_v=project_v,
    attention_out=attention_out,
    dim_head=dim_head, num_heads=num_heads, num_heads_kv=num_heads_kv
)

print("\n=== OUTPUTS (first call) ===")
print(f"score shape:         {score.shape}")
print(f"kv_cache[0] shape:   {kv_cache[0].shape}  (cached keys)")
print(f"kv_cache[1] shape:   {kv_cache[1].shape}  (cached values)")
print(f"kv_cache[2]:         {kv_cache[2]}          (total tokens seen)")

# --- Simulate a second call (decode step: 1 new token) ---
query2     = torch.randn(batch_size, 1, hidden_dim, device=device, dtype=dtype)
key_value2 = query2

score2, kv_cache2 = forward(
    self, query2, key_value2,
    position_bias=rope,
    use_cache=True,
    past_key_value=kv_cache,
    project_q=project_q, project_k=project_k, project_v=project_v,
    attention_out=attention_out,
    dim_head=dim_head, num_heads=num_heads, num_heads_kv=num_heads_kv
)

print("\n=== OUTPUTS (second call, 1 new token) ===")
print(f"score2 shape:        {score2.shape}")
print(f"kv_cache2[0] shape:  {kv_cache2[0].shape}  (cached keys, capped at n_init+n_local)")
print(f"kv_cache2[2]:        {kv_cache2[2]}          (total tokens seen)")
