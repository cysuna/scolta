from latent_transition.hosts.generation import engine_for, generate_tokens, worker_main


def serve(args, rows):
    from transformers import AutoProcessor
    from vllm import SamplingParams

    proc = AutoProcessor.from_pretrained(
        args.model, local_files_only=True, use_fast=True
    )
    tok = proc.tokenizer
    pad, end = [
        tok.convert_tokens_to_ids(t)
        for t in ("<abs_vis_token_pad>", "</abs_vis_token>")
    ]
    engine = engine_for(
        args,
        rows,
        "latent_transition.hosts.native.monet.vllm.worker.MonetWorker",
        gpu_memory_utilization=0.9,
        mm_processor_kwargs=dict(min_pixels=128 * 28**2, max_pixels=1280 * 28**2),
    )
    stops = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
    sampling = SamplingParams(
        temperature=0, max_tokens=41, stop_token_ids=list(stops), detokenize=False
    )

    def prepare(question, images):
        content = [dict(type="image") for _ in images] + [
            dict(type="text", text=question)
        ]
        text = proc.apply_chat_template(
            [dict(role="user", content=content)],
            tokenize=False,
            add_generation_prompt=True,
        )
        return text + "<abs_vis_token>", images

    for generated in generate_tokens(engine, rows, args.batch * 2, sampling, prepare):
        if generated[:9] != [pad] * 8 + [end]:
            raise RuntimeError("Incorrect Monet latent/answer boundary")
        tokens = generated[9:]
        if tokens and tokens[-1] in stops:
            tokens.pop()
        yield tok.decode(tokens, skip_special_tokens=False)


if __name__ == "__main__":
    worker_main("monet", serve)
