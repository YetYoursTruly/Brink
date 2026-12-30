# Model attribution and license

The `monika-smollm2-360m.tar.gz` release asset is a local fine-tune of
[`HuggingFaceTB/SmolLM2-360M-Instruct`](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct).
Its model card identifies the upstream checkpoint as Apache-2.0 licensed:
<https://www.apache.org/licenses/LICENSE-2.0>.
The full license text is included in
[`LICENSE-APACHE-2.0.txt`](LICENSE-APACHE-2.0.txt) and in the checkpoint
release archive.

The archive's `training_metadata.json` records the base checkpoint and the
local fine-tuning settings. The model was fine-tuned on the 90-example
`dataset.jsonl` in this repository. Brink's source code has its own MIT
license; that does not replace the model's Apache-2.0 terms.

This is not Kod's `MonikaLLM` Qwen3 GGUF model. See the model-name note in the
README for that distinction.
