import json
import os
from latent_transition.hosts.generation import engine_for, generate_tokens, worker_main


def serve(args, rows):
    from ilvr_control import PREFIX, START, PAD, END
    from transformers import AutoProcessor
    from vllm import SamplingParams

    proc = AutoProcessor.from_pretrained(
        args.model, local_files_only=True, use_fast=False
    )
    tok = proc.tokenizer
    os.environ["ILVR_PREFIX_IDS"] = json.dumps(
        tok.encode(PREFIX, add_special_tokens=False)
    )
    engine = engine_for(
        args,
        rows,
        "ilvr_worker.ILVRWorker",
        gpu_memory_utilization=0.85,
        mm_processor_kwargs=dict(min_pixels=3136, max_pixels=448**2, use_fast=False),
    )
    sampling = SamplingParams(
        temperature=0,
        repetition_penalty=1.0,
        max_tokens=96,
        stop_token_ids=[151645, 151643],
        detokenize=False,
    )

    def prepare(question, images):
        prompt = (
            question
            + "\nDo not provide reasoning. Begin the response exactly with: "
            + PREFIX
        )
        content = [dict(type="image") for _ in images] + [
            dict(type="text", text=prompt)
        ]
        text = proc.apply_chat_template(
            [dict(role="user", content=content)],
            tokenize=False,
            add_generation_prompt=True,
        )
        return text, images

    for tokens in generate_tokens(
        engine, rows, args.batch, sampling, prepare, size=448
    ):
        yield tok.decode(
            [t for t in tokens if t not in (START, PAD, END)], skip_special_tokens=True
        )


if __name__ == "__main__":
    worker_main("ilvr", serve)
