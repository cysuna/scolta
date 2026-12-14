from types import SimpleNamespace as NS
import pytest
from latent_transition.hosts.native.monet.vllm.processor import reuse_image_processor
from latent_transition.hosts.native.monet.vllm.schedule import layout


def test_processor_cache_is_engine_local_and_keyed_by_image_settings():
    tokenizer, config = object(), object()
    calls = []

    class Registry:
        def create_processor(self, config, *, tokenizer, disable_cache=None):
            def load(**options):
                calls.append(options)
                return object()

            return NS(info=NS(get_tokenizer=lambda: tokenizer, get_hf_processor=load))

    registry = Registry()
    pre = NS(
        model_config=config,
        mm_registry=registry,
        get_tokenizer_group=lambda: NS(get_lora_tokenizer=lambda _: tokenizer),
    )
    reuse_image_processor(NS(llm_engine=NS(processor=NS(input_preprocessor=pre))))
    first = pre.mm_registry.create_processor(config, tokenizer=tokenizer)
    second = pre.mm_registry.create_processor(config, tokenizer=tokenizer)
    settings = {"shortest_edge": 128, "longest_edge": 1024}
    original = first.info.get_hf_processor(size=settings)
    assert (
        second.info.get_hf_processor(size=dict(reversed(settings.items()))) is original
    )
    assert second.info.get_hf_processor(size={"shortest_edge": 64}) is not original
    assert len(calls) == 2
    assert pre.mm_registry.create_processor(config, tokenizer=object()) is not first
    assert registry.create_processor(config, tokenizer=tokenizer) is not first


def test_request_offsets_and_eight_slot_boundary():
    # Last prefix row, an unfinished prompt chunk, last feedback slot and answer in one forward.
    a = layout(
        ["new", "partial", "last", "answer"], [0, 0, 12, 13], [5, 2, 1, 1], [5, 9, 5, 5]
    )
    assert a.capture == [("new", 4)]
    assert a.force_pad == [0] and a.force_end == [2] and a.latent == [("last", 7, 7)]
    b = layout(["answer", "new"], [14, 5], [1, 1], [5, 5])
    assert b.latent == [("new", 1, 0)] and b.capture == [("new", 1)]
    with pytest.raises(RuntimeError, match="dependent"):
        layout(["replayed"], [2], [7], [5])


def test_readout_after_latent_end():
    work = layout(["a", "b", "c", "d"], [14, 12, 13, 15], [1] * 4, [5] * 4)
    assert not work.force_pad and not work.capture
    assert work.force_end == [1]
    assert work.latent == [("b", 1, 7)]
