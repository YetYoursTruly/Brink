# Monika 360M checkpoint

The exact local fine-tuned checkpoint is distributed as a GitHub Release asset,
not as Git objects. Download `monika-smollm2-360m.tar.gz` from the Brink
`v0.1.0` release and extract it in this directory. The archive contains the
weights, tokenizer, config, and `training_metadata.json` used for the reported
comparison.

This checkpoint fine-tunes `HuggingFaceTB/SmolLM2-360M-Instruct`, licensed
Apache-2.0. It is not Kod's separate `MonikaLLM` alias (Qwen3-8B-GGUF).
