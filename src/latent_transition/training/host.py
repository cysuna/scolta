"""Frozen multimodal prefill and differentiable recurrent feedback."""

from copy import copy

import torch
from torch.utils.checkpoint import checkpoint
from PIL import Image
from torch.nn import functional as F
from .adapters import Experts, projection


def checkpoint_attention(layers):
    """Recompute attention, leaving cache updates and route selection outside replay."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    sdpa = ALL_ATTENTION_FUNCTIONS["sdpa"]

    def recompute(module, query, key, value, mask, **kwargs):
        if not torch.is_grad_enabled():
            return sdpa(module, query, key, value, mask, **kwargs)
        return checkpoint(
            sdpa, module, query, key, value, mask, use_reentrant=False, **kwargs
        )

    ALL_ATTENTION_FUNCTIONS["scolta_checkpointed_sdpa"] = recompute
    for layer in layers:
        # Preserve the decoder's SDPA mask builder and the vision encoder's config.
        attention = layer.self_attn
        attention.config = copy(attention.config)
        attention.config._attn_implementation = "scolta_checkpointed_sdpa"


def attach_parent(model, path, device):
    from ivtlr_weights import (
        BASE_CONFIG_SHA,
        PARENT_SHA,
        Projector,
        digest,
        key,
        load_checked,
        take,
        SITES,
    )

    if digest(model / "config.json") != BASE_CONFIG_SHA:
        raise ValueError("Unexpected IVT-LR base")
    state = load_checked(path, PARENT_SHA)

    def install(layers):
        dtype = torch.bfloat16
        projector = Projector(
            state, layers[0].self_attn.q_proj.in_features, device, dtype
        )
        for i, layer in enumerate(layers):
            for site in (*SITES, "up_proj", "gate_proj"):
                mod = projection(layer, site)
                name = key(i, site) + ".lora_"
                a = take(
                    state,
                    name + "A.default.weight",
                    (64, mod.in_features),
                    device,
                    dtype,
                )
                b = take(
                    state,
                    name + "B.default.weight",
                    (mod.out_features, 64),
                    device,
                    dtype,
                )

                def update(module, args, out, a=a, b=b):
                    return out + 2 * F.linear(F.linear(args[0], a), b)

                mod.register_forward_hook(update)
        if state:
            raise ValueError("Unused IVT-LR parent tensors")
        return projector

    return install


class Host:
    def __init__(self, name, path, parent, dropout, device="cuda"):
        from transformers import AutoProcessor

        if name == "ivtlr":
            from transformers import Qwen3VLForConditionalGeneration as Model
        else:
            from transformers import Qwen2_5_VLForConditionalGeneration as Model
        self.name, self.device = name, device
        self.proc = AutoProcessor.from_pretrained(
            path, local_files_only=True, use_fast=name in ("monet", "lvr")
        )
        if name in ("monet", "lvr"):
            processor = self.proc.image_processor
            processor.min_pixels = processor.size["shortest_edge"] = 128 * 28**2
            processor.max_pixels = processor.size["longest_edge"] = 1280 * 28**2
        self.tok = self.proc.tokenizer
        self.tok.padding_side = "left"
        self.model = (
            Model.from_pretrained(
                path,
                local_files_only=True,
                torch_dtype=torch.bfloat16,
                attn_implementation="sdpa",
                device_map={"": device},
            )
            .requires_grad_(False)
            .eval()
        )
        self.cfg = self.model.config
        self.text = self.model.model.language_model
        layers = self.text.layers
        if torch.are_deterministic_algorithms_enabled():
            checkpoint_attention(layers)
        if len(layers) != (36 if name == "ivtlr" else 28):
            raise ValueError("Wrong host depth")
        if name == "ivtlr":
            self.project = attach_parent(path, parent, device)(layers)
            self.marker = self.tok.convert_tokens_to_ids("<<")
        elif name == "lvr":
            if self.cfg.lvr_head or self.cfg.latent_end_token:
                raise ValueError("Expected headless LVR")
        elif (
            self.tok.convert_tokens_to_ids(
                "<abs_vis_token>" if name == "monet" else "<|latent_start|>"
            )
            != self.cfg.latent_start_id
        ):
            raise ValueError("Wrong latent vocabulary")
        self.experts = Experts(layers, name, dropout).to(device)

    def target(self, answer):
        text = {
            "monet": f"<answer>{answer}</answer>",
            "lvr": f"<answer>{answer}</answer>",
            "ilvr": "The final answer is: " + answer,
            "ivtlr": "Final Answer: " + answer,
        }[self.name]
        return self.tok.encode(text, add_special_tokens=False) + [self.tok.eos_token_id]

    @torch.no_grad()
    def prefill(self, rows):
        texts, images = [], []
        for row in rows:
            for path in row["images"]:
                with Image.open(path) as im:
                    rgb = im.convert("RGB")
                    if self.name in ("ilvr", "ivtlr"):
                        rgb = rgb.resize((448, 448), Image.Resampling.BICUBIC)
                    images.append(rgb)
            n = len(row["images"])
            if self.name == "ivtlr":
                block = "<|vision_start|><|image_pad|><|vision_end|>" * n
                text = (
                    "<|im_start|>user\n"
                    + block
                    + "\n"
                    + row["prompt"]
                    + "<|im_end|>\n<|im_start|>assistant\n"
                )
            else:
                content = [dict(type="image") for _ in range(n)] + [
                    dict(type="text", text=row["prompt"])
                ]
                text = self.proc.apply_chat_template(
                    [dict(role="user", content=content)],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                start = (
                    self.cfg.lvr_start_id
                    if self.name == "lvr"
                    else self.cfg.latent_start_id
                )
                text += self.tok.convert_ids_to_tokens(start)
            texts.append(text)
        batch = self.proc(
            text=texts, images=images, padding=True, return_tensors="pt"
        ).to(self.device)
        mask = batch["attention_mask"]
        if self.name != "ivtlr" and not (batch["input_ids"][:, -1] == start).all():
            raise ValueError("Missing start token")
        base = self.model.model
        pre = base(**batch, use_cache=True, return_dict=True)
        h = pre.last_hidden_state[:, -1:]
        if self.name == "ivtlr":
            h = base.get_input_embeddings()(mask.new_full((len(rows), 1), self.marker))
        return mask, pre.past_key_values, base.rope_deltas, h

    def forward(self, rows, targets, depth, override=None, short=False):
        mask, cache, delta, h = self.prefill(rows)
        marker = h
        records = []

        def decode(x):
            nonlocal mask, cache
            positions = torch.arange(
                mask.size(1), mask.size(1) + x.size(1), device=mask.device
            )
            mask = torch.cat([mask, mask.new_ones(x.shape[:2])], 1)
            pos = (positions[None, :] + delta).unsqueeze(0).expand(3, -1, -1)
            out = self.text(
                inputs_embeds=x,
                attention_mask=mask,
                position_ids=pos,
                past_key_values=cache,
                cache_position=positions,
                use_cache=True,
                return_dict=True,
            )
            cache = out.past_key_values
            return out.last_hidden_state

        for i in range(depth):
            with self.experts.slot((override or {}).get(i)):
                h = decode(h.contiguous())
            records.append(self.experts.record)
            if self.name == "ivtlr" and i + 1 < depth:
                h = self.project(h[:, 0], marker[:, 0], mask.new_full((len(rows),), i))[
                    :, None
                ]
        if self.name == "lvr":
            targets = [
                [self.cfg.lvr_latent_end_id, self.cfg.lvr_end_id] + y for y in targets
            ]
        y = torch.nn.utils.rnn.pad_sequence(
            [mask.new_tensor(t) for t in targets], batch_first=True, padding_value=-100
        )
        tokens = y[:, :-1].clamp_min(0)
        if self.name in ("monet", "ilvr"):
            tokens = torch.cat(
                [mask.new_full((len(rows), 1), self.cfg.latent_end_id), tokens], 1
            )
        if tokens.size(1):
            tail = decode(self.model.model.get_input_embeddings()(tokens))
            h = tail if self.name in ("monet", "ilvr") else torch.cat([h, tail], 1)
        if short and self.name == "lvr":
            h, y = h[:, 2:], y[:, 2:]
        return self.model.lm_head(h).float(), y, records
