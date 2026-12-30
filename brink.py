import argparse
import os
import sys
import time


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Portable GPU-first local LLM chat with CPU repair")
    parser.add_argument("prompt", nargs="*", help="User prompt")
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM2-1.7B-Instruct")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--timing", action="store_true", help="print generation time and final execution mode")
    parser.add_argument(
        "--system-prompt",
        default=(
            "You are Monika: calm, perceptive, concise but conversational and inventive. "
            "Match the user's tone without mimicking slang. Offer one specific, relevant "
            "idea when it adds value; avoid filler. Do not fake feelings, use forced "
            "emojis, or give canned sympathy. Treat identity statements neutrally; if "
            "called dry, adapt without assuming distress. Be honest when uncertain."
        ),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.device == "cuda":
        os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "0")
    import torch
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        LogitsProcessor,
        LogitsProcessorList,
    )

    if args.max_new_tokens < 1 or args.temperature <= 0 or not 0 < args.top_p <= 1:
        raise SystemExit("max-new-tokens and temperature must be positive; top-p must be in (0, 1]")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda was requested, but CUDA is not available")

    model_path = args.model
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    device = torch.device(args.device)
    if device.type == "cuda":
        device = torch.device("cuda", torch.cuda.current_device())
        free_memory, total_memory = torch.cuda.mem_get_info(device)
        memory_fraction = min(
            0.47,
            (0.60 * total_memory - (total_memory - free_memory)) / total_memory,
        )
        if memory_fraction < 0.45:
            print("Insufficient VRAM headroom below 60%; using CPU.", flush=True)
            device = torch.device("cpu")
        else:
            torch.cuda.set_per_process_memory_fraction(memory_fraction, device=device)

    def load_model(target_device: torch.device):
        dtype = torch.bfloat16 if target_device.type == "cuda" else torch.float32
        return AutoModelForCausalLM.from_pretrained(
            model_path, dtype=dtype, attn_implementation="eager"
        ).to(target_device)

    try:
        model = load_model(device)
    except torch.cuda.OutOfMemoryError:
        if device.type != "cuda":
            raise
        print("GPU ran out of memory; retrying on CPU.", flush=True)
        torch.cuda.empty_cache()
        device = torch.device("cpu")
        model = load_model(device)

    class NonFiniteLogitsError(RuntimeError):
        pass

    class UnsupportedHybridArchitectureError(RuntimeError):
        pass

    class ValidateLogits(LogitsProcessor):
        def __call__(self, input_ids, scores):
            if not torch.isfinite(scores).all().item():
                raise NonFiniteLogitsError("model produced NaN or infinite token scores")
            return scores

    logits_processor = LogitsProcessorList([ValidateLogits()])

    cpu_shadow = None
    cpu_offload_start = None
    cpu_hooked_layers = set()
    cpu_norm_hooked = False
    cpu_head_hooked = False
    last_generation_seconds = 0.0
    last_execution_mode = "cpu"

    def move_tree(value, target_device, floating_dtype):
        if isinstance(value, torch.Tensor):
            dtype = floating_dtype if value.is_floating_point() else value.dtype
            return value.to(device=target_device, dtype=dtype)
        if isinstance(value, tuple):
            return tuple(
                move_tree(item, target_device, floating_dtype) for item in value
            )
        if isinstance(value, list):
            return [move_tree(item, target_device, floating_dtype) for item in value]
        if isinstance(value, dict):
            return {
                key: move_tree(item, target_device, floating_dtype)
                for key, item in value.items()
            }
        return value

    def move_cpu_inputs(module, args, kwargs):
        return (
            move_tree(args, "cpu", torch.float32),
            move_tree(kwargs, "cpu", torch.float32),
        )

    def repair_non_finite_layers(inputs):
        nonlocal model, cpu_shadow, cpu_offload_start
        nonlocal cpu_norm_hooked, cpu_head_hooked
        gpu_backbone = getattr(model, "model", None)
        gpu_layers = getattr(gpu_backbone, "layers", None)
        if gpu_layers is None:
            raise UnsupportedHybridArchitectureError(
                "model has no supported decoder-layer layout"
            )

        if cpu_shadow is None:
            cpu_shadow = load_model(torch.device("cpu"))
        cpu_backbone = getattr(cpu_shadow, "model", None)
        cpu_layers = getattr(cpu_backbone, "layers", None)
        if cpu_layers is None or len(cpu_layers) != len(gpu_layers):
            raise UnsupportedHybridArchitectureError(
                "CPU and GPU model layer layouts do not match"
            )
        with torch.inference_mode():
            probe = model(**inputs, output_hidden_states=True, use_cache=False)
            first_bad_state = next(
                (
                    index
                    for index, state in enumerate(probe.hidden_states)
                    if not torch.isfinite(state).all().item()
                ),
                None,
            )
            logits_are_finite = torch.isfinite(probe.logits).all().item()
        del probe

        if first_bad_state == 0:
            raise UnsupportedHybridArchitectureError(
                "token embeddings are already non-finite on GPU"
            )
        first_bad_layer = (
            first_bad_state - 1 if first_bad_state is not None else len(gpu_layers)
        )
        if first_bad_state is None and logits_are_finite:
            raise NonFiniteLogitsError(
                "preflight found no non-finite activations to offload"
            )

        if first_bad_state is not None:
            cpu_offload_start = (
                first_bad_layer
                if cpu_offload_start is None
                else min(cpu_offload_start, first_bad_layer)
            )
            for index in range(cpu_offload_start, len(gpu_layers)):
                gpu_layers[index] = cpu_layers[index]
                if index not in cpu_hooked_layers:
                    gpu_layers[index].register_forward_pre_hook(
                        move_cpu_inputs, with_kwargs=True
                    )
                    cpu_hooked_layers.add(index)

        gpu_backbone.norm = cpu_backbone.norm
        model.lm_head = cpu_shadow.lm_head
        if not cpu_norm_hooked:
            gpu_backbone.norm.register_forward_pre_hook(
                move_cpu_inputs, with_kwargs=True
            )
            cpu_norm_hooked = True
        if not cpu_head_hooked:
            model.lm_head.register_forward_pre_hook(
                move_cpu_inputs, with_kwargs=True
            )
            gpu_device = device
            model.lm_head.register_forward_hook(
                lambda module, args, output: move_tree(
                    output, gpu_device, torch.float32
                )
            )
            cpu_head_hooked = True

        torch.cuda.empty_cache()
        if first_bad_layer == len(gpu_layers):
            print(
                "Decoder activations were finite; recomputing normalization and "
                "output head on CPU.",
                flush=True,
            )
        else:
            print(
                f"First invalid activation followed layer {first_bad_layer}; "
                f"keeping {cpu_offload_start} of {len(gpu_layers)} layers on GPU "
                "and recomputing the remaining layers on CPU.",
                flush=True,
            )

    def reply(messages: list[dict[str, str]]) -> str:
        nonlocal device, model, last_generation_seconds, last_execution_mode
        if tokenizer.chat_template:
            formatted = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = tokenizer(
                formatted, return_tensors="pt", add_special_tokens=False
            ).to(device)
        else:
            formatted = "\n".join(
                f"{message['role'].capitalize()}: {message['content']}"
                for message in messages
            ) + "\nAssistant:"
            inputs = tokenizer(formatted, return_tensors="pt").to(device)

        def generate() -> torch.Tensor:
            return model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=args.temperature,
                top_p=args.top_p,
                repetition_penalty=1.08,
                logits_processor=logits_processor,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        generation_started = time.perf_counter()
        try:
            generated = generate()
        except (NonFiniteLogitsError, torch.cuda.OutOfMemoryError) as exc:
            if device.type != "cuda":
                raise
            print(
                f"GPU inference needs repair ({exc}); checking affected layers.",
                flush=True,
            )
            try:
                repair_non_finite_layers(inputs)
                generated = generate()
            except (
                NonFiniteLogitsError,
                UnsupportedHybridArchitectureError,
                torch.cuda.OutOfMemoryError,
            ) as repair_error:
                print(
                    f"Layer repair was unavailable ({repair_error}); "
                    "recomputing this reply on CPU.",
                    flush=True,
                )
                model = None
                inputs = inputs.to("cpu")
                torch.cuda.empty_cache()
                device = torch.device("cpu")
                model = load_model(device)
                generated = generate()
        last_generation_seconds = time.perf_counter() - generation_started
        last_execution_mode = (
            "CPU"
            if device.type == "cpu"
            else "GPU + CPU repair"
            if cpu_offload_start is not None or cpu_norm_hooked or cpu_head_hooked
            else "GPU"
        )
        return tokenizer.decode(
            generated[0][inputs["input_ids"].shape[1] :],
            skip_special_tokens=True,
        ).strip()

    messages = [{"role": "system", "content": args.system_prompt}]
    prompt = " ".join(args.prompt).strip()
    if prompt:
        messages.append({"role": "user", "content": prompt})
        print(f"Monika: {reply(messages)}")
        if args.timing:
            print(f"[timing] {last_execution_mode} generation: {last_generation_seconds:.3f}s", file=sys.stderr)
        return

    print("Chat with Brink (type /exit to quit). The assistant model is Monika.")
    while True:
        try:
            prompt = input("You: ").strip()
        except EOFError:
            print()
            break
        if prompt.lower() in {"/exit", "/quit"}:
            break
        if not prompt:
            continue

        messages.append({"role": "user", "content": prompt})
        response = reply(messages)
        print(f"Monika: {response}")
        if args.timing:
            print(f"[timing] {last_execution_mode} generation: {last_generation_seconds:.3f}s", file=sys.stderr)
        messages.append({"role": "assistant", "content": response})


if __name__ == "__main__":
    main()
