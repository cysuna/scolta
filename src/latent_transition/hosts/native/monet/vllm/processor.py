"""Reuse the Qwen processor on the pinned vLLM 0.10 offline input path."""

import json
from copy import copy


def reuse_image_processor(engine):
    pre = engine.llm_engine.processor.input_preprocessor
    model_config = pre.model_config
    tokenizer = pre.get_tokenizer_group().get_lora_tokenizer(None)
    registry = pre.mm_registry
    processor = registry.create_processor(model_config, tokenizer=tokenizer)
    load = processor.info.get_hf_processor
    processors = {}

    def get_hf_processor(**options):
        # vLLM calls this with JSON image processing options. Cache the original
        # factory result by value, independently of image contents or request IDs.
        key = json.dumps(options, sort_keys=True)
        if key not in processors:
            processors[key] = load(**options)
        return processors[key]

    processor.info.get_hf_processor = get_hf_processor

    def create(config, *, tokenizer=None, disable_cache=None):
        if (
            config is model_config
            and tokenizer is processor.info.get_tokenizer()
            and disable_cache is None
        ):
            return processor
        return registry.create_processor(
            config, tokenizer=tokenizer, disable_cache=disable_cache
        )

    # Other engines and the model worker retain their own registry and factory.
    pre.mm_registry = copy(registry)
    pre.mm_registry.create_processor = create
