# Draft head fine-tune (head A)

Not standalone: it needs the feature-capture tool from patch 0001 (`llama-eagle3-capture`), large intermediate feature
files (tens of GB), PyTorch + safetensors, and prompt pools built from data that is not in this repo.

Recipe that produced head A: start from sulabhkatiyar/eagle3-sarvam-30b; generate greedy answers with the served
chat-only model (`r4e/gen.sh`, prompts from `r4e/build_prompts_r4e.py`); capture hidden states at layers 1, 10, 19
(`r4e/capture_all.sh`, compacted by `r3e/compact.py`); fine-tune with `r4e/train_r4e.py` (818k tokens, lr 2e-5,
KL to the original head 0.3, 4 test-time-training steps, 2000 steps, ~15 min on the RTX 5070 Ti; `r4e/job_A.sh`);
convert to GGUF with a 32k draft vocabulary and quantize with `llama-quantize --pure Q4_K` (`r4e/convert.sh`,
`phase4/convert_eagle3.py`). Result: +1.9% speed on the final build, same text.
