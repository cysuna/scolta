from latent_transition.hosts.generation import engine_for, generate_tokens, worker_main


def serve(args, rows):
    from ivtlr_weights import BASE_CONFIG_SHA, PARENT_SHA, digest

    for path, expected in [
        (args.model / "config.json", BASE_CONFIG_SHA),
        (args.parent, PARENT_SHA),
    ]:
        if digest(path) != expected:
            raise ValueError(f"SHA-256 mismatch: {path}")

    from transformers import AutoTokenizer
    from vllm import SamplingParams

    tok = AutoTokenizer.from_pretrained(
        args.model, use_fast=False, local_files_only=True
    )
    marker = tok.convert_tokens_to_ids("<<")
    tok.pad_token = tok.eos_token
    tok.add_special_tokens(
        {
            "additional_special_tokens": [
                "<|start-latent|>",
                "<|end-latent|>",
                "<|latent|>",
            ]
        }
    )
    engine = engine_for(
        args,
        rows,
        "ivtlr_worker.IVTLRWorker",
        tokenizer_mode="slow",
        mm_processor_kwargs={"use_fast": False},
    )
    sampling = SamplingParams(
        temperature=0,
        max_tokens=40,
        stop_token_ids=[tok.eos_token_id],
        detokenize=False,
    )

    def prepare(question, images):
        block = "<|vision_start|><|image_pad|><|vision_end|>" * len(images)
        return (
            f"<|im_start|>user\n{block}\n{question}<|im_end|>\n<|im_start|>assistant\n",
            images,
        )

    for generated in generate_tokens(
        engine, rows, args.batch, sampling, prepare, size=448
    ):
        if generated[:8] != [marker] * 8 or len(generated) <= 8:
            raise ValueError("Invalid eight-slot transport or missing answer")
        yield tok.decode(generated[8:], skip_special_tokens=True)


if __name__ == "__main__":
    worker_main("ivtlr", serve)
