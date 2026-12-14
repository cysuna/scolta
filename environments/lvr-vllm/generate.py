from latent_transition.hosts.generation import engine_for, generate_tokens, worker_main


def serve(args, rows):
    from transformers import AutoProcessor, GenerationConfig
    from vllm import SamplingParams
    from qwen_vl_utils import process_vision_info

    proc = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    generation = GenerationConfig.from_pretrained(args.model, local_files_only=True)
    stops = generation.eos_token_id
    pixels = dict(min_pixels=128 * 28**2, max_pixels=1280 * 28**2)
    engine = engine_for(
        args,
        rows,
        "lvr_worker.LVRWorker",
        gpu_memory_utilization=0.8,
        hf_overrides={"architectures": ["Qwen2_5_VLForConditionalGeneration"]},
        scheduler_cls="lvr_scheduler.LVRScheduler",
        mm_processor_kwargs=pixels,
    )
    sampling = SamplingParams(
        temperature=0,
        max_tokens=32,
        detokenize=False,
        stop_token_ids=stops if isinstance(stops, list) else [stops],
        repetition_penalty=generation.repetition_penalty,
    )

    def prepare(question, images):
        content = [dict(type="image", image=image, **pixels) for image in images]
        content.append(dict(type="text", text=question))
        messages = [dict(role="user", content=content)]
        text = proc.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        processed, _ = process_vision_info(messages)
        return text, processed

    for tokens in generate_tokens(engine, rows, args.batch * 2, sampling, prepare):
        yield proc.tokenizer.decode(
            tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )


if __name__ == "__main__":
    worker_main("lvr", serve)
