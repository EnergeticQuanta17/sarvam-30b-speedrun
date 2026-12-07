# Speed vs conversation length

`llama-batched-bench` on the patched llama.cpp: one user, no draft head, f16 KV cache, flash attention, 128 tokens generated
after a prompt of `prompt_tokens`. One run per row (`context.csv`).

The 2-bit build runs the model's whole 131k-token context. The chat-only build fits up to 49,152 tokens, and only with the
smaller `-ub 128`; it runs out of memory at 65,536.
