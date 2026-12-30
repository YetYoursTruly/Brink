import argparse
import json
import random
from pathlib import Path


ROLE_LABELS = {"system": "System", "user": "User", "assistant": "Assistant"}


def load_examples(path: Path) -> list[dict[str, str]]:
    examples = []
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                messages = json.loads(line)["messages"]
            except (json.JSONDecodeError, KeyError, TypeError) as exc:
                raise ValueError(f"{path}:{line_number}: invalid training example") from exc

            if not isinstance(messages, list) or len(messages) < 2:
                raise ValueError(f"{path}:{line_number}: expected a conversation")
            parts = []
            normalized_messages = []
            for message in messages:
                if not isinstance(message, dict):
                    raise ValueError(f"{path}:{line_number}: invalid message")
                role = message.get("role")
                content = message.get("content")
                if role not in ROLE_LABELS or not isinstance(content, str):
                    raise ValueError(f"{path}:{line_number}: invalid message")
                parts.append(f"{ROLE_LABELS[role]}: {content}")
                normalized_messages.append({"role": role, "content": content})
            if messages[-1]["role"] != "assistant":
                raise ValueError(f"{path}:{line_number}: final message must be from assistant")
            examples.append(
                {
                    "prompt": "\n".join(parts[:-1]) + "\nAssistant:",
                    "completion": messages[-1]["content"],
                    "messages": normalized_messages,
                    "system_prompt": next(
                        (
                            message["content"]
                            for message in messages
                            if message["role"] == "system"
                        ),
                        "",
                    ),
                }
            )
    if not examples:
        raise ValueError(f"{path}: no training examples found")
    return examples


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune a small instruction language model")
    parser.add_argument("--dataset", type=Path, default=Path("dataset.jsonl"))
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM2-360M-Instruct")
    parser.add_argument("--output", type=Path, default=Path("model"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--block-size", type=int, default=256)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if args.epochs < 1 or args.batch_size < 1 or args.block_size < 2:
        raise SystemExit("epochs, batch-size, and block-size must be positive")
    examples = load_examples(args.dataset)
    args.output.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.eos_token_id is None:
        raise ValueError(f"{args.model} must define an EOS token")
    encoded_examples = []
    for example in examples:
        if tokenizer.chat_template:
            prompt_ids = tokenizer.apply_chat_template(
                example["messages"][:-1],
                tokenize=True,
                add_generation_prompt=True,
            )
            full_ids = tokenizer.apply_chat_template(
                example["messages"],
                tokenize=True,
                add_generation_prompt=False,
            )
            if full_ids[: len(prompt_ids)] != prompt_ids:
                raise ValueError("The model chat template does not preserve the prompt prefix")
            completion_ids = full_ids[len(prompt_ids) :]
        else:
            prompt_ids = tokenizer(example["prompt"], add_special_tokens=False)["input_ids"]
            completion_ids = tokenizer(example["completion"], add_special_tokens=False)["input_ids"]

        if not completion_ids:
            raise ValueError("A training example has an empty assistant response")
        if len(completion_ids) >= args.block_size:
            completion_ids = completion_ids[: args.block_size - 1] + [tokenizer.eos_token_id]
        elif completion_ids[-1] != tokenizer.eos_token_id:
            completion_ids.append(tokenizer.eos_token_id)
        prompt_limit = max(0, args.block_size - len(completion_ids))
        prompt_ids = prompt_ids[-prompt_limit:] if prompt_limit else []
        input_ids = prompt_ids + completion_ids
        encoded_examples.append(
            {
                "input_ids": input_ids,
                "labels": [-100] * len(prompt_ids) + completion_ids,
            }
        )

    device = torch.device("cpu")
    model = AutoModelForCausalLM.from_pretrained(args.model).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    def collate(batch):
        length = max(len(item["input_ids"]) for item in batch)
        input_ids = [item["input_ids"] + [tokenizer.eos_token_id] * (length - len(item["input_ids"])) for item in batch]
        labels = [item["labels"] + [-100] * (length - len(item["labels"])) for item in batch]
        attention_mask = [
            [1] * len(item["input_ids"]) + [0] * (length - len(item["input_ids"]))
            for item in batch
        ]
        return {
            "input_ids": torch.tensor(input_ids, device=device),
            "labels": torch.tensor(labels, device=device),
            "attention_mask": torch.tensor(attention_mask, device=device),
        }

    for epoch in range(args.epochs):
        model.train()
        indices = list(range(len(encoded_examples)))
        random.shuffle(indices)
        total_loss = 0.0
        batches = 0
        for start in range(0, len(indices), args.batch_size):
            batch = collate([encoded_examples[i] for i in indices[start : start + args.batch_size]])
            optimizer.zero_grad(set_to_none=True)
            loss = model(**batch).loss
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            batches += 1
        print(f"Epoch {epoch + 1}/{args.epochs} - loss: {total_loss / batches:.4f}")

    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    metadata = {
        "base_model": args.model,
        "dataset": str(args.dataset),
        "examples": len(examples),
        "epochs": args.epochs,
        "system_prompt": examples[0]["system_prompt"],
    }
    (args.output / "training_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(f"Saved model to {args.output}")


if __name__ == "__main__":
    main()
