GSM8K test (1,319), greedy, reasoning off, max 768 tokens, scored by `scripts/eval/gsm8keval.py` on the first "The answer is N" line.

| build | accuracy |
|---|---:|
| full model (`full_r4f`, patched llama.cpp + draft head) | 88.2% |
| chat-only build (`chat420`: 101 experts + 128k rows) | 40.2% |
| 101 experts, full vocabulary (`k101_v0`) | 39.0% |

Most replies hit the 768-token limit because both builds keep repeating "The answer is N." after answering; that is why the first stated answer is scored. The expert cut causes almost all of the maths loss.
