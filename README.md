![SCoLTA — State-Conditioned Latent Transition Adaptation for Monet, LVR, ILVR and IVT-LR](assets/scolta.png)

<p align="center">
  <strong>SCoLTA adapts each reasoning step to the vision-language model’s current hidden state.</strong>
</p>

<p align="center">
  <a href="#how-it-works">How it works</a> &nbsp; · &nbsp;
  <a href="#compare-two-images">Try an example</a> &nbsp; · &nbsp;
  <a href="#setup">Setup</a> &nbsp; · &nbsp;
  <a href="#batch-inference">Batch inference</a> &nbsp; · &nbsp;
  <a href="#explore-the-code">Code guide</a>
</p>

**SCoLTA** lets a model choose **which expert to use** and **how strongly to apply it** at each latent reasoning step. You can ask questions about one image or compare several images using the same command across Monet, LVR, ILVR and IVT-LR.

This release uses **vLLM V1** for both SCoLTA and frozen-host inference. FP16 is the default.

## How it works

Before writing an answer, the model can reason through a sequence of hidden vectors. Each vector carries information forward to the next step. SCoLTA adapts that transition.

1. **Read the state.** The router examines the current hidden vector for each request.
2. **Choose one expert.** The two paths in the cover represent two rank-8 adapters. The router selects one, and a learned gate scales its contribution.
3. **Feed the result back.** The host model uses the updated state for its next step. Once it starts writing the answer, SCoLTA stops applying updates.

Two questions in the same batch can take different routes. Each keeps its own feedback state and attention cache, even when vLLM changes the batch order.

## Compare two images

> **Before and after** · Which object moved, and where did it go?

With [Monet set up](#setup), pass both photos in order as a single request.

```bash
python inference.py --host monet \
  --model-path models/Monet-7B-full \
  --adapter-path checkpoints/monet.pt \
  --image before.jpg after.jpg \
  --question "Which object moved, and where did it go?"
```

The command prints the decoded response. LVR may include control tokens around its answer. ILVR can repeat its final-answer prefix on open-ended questions. The CLI preserves these outputs. For a single photo, use `--image before.jpg` and ask a question such as “What is on the desk?” For independent questions, use [batch inference](#batch-inference).

### Frozen host inference

Replace `--adapter-path checkpoints/monet.pt` with `--frozen-host` to run the same request using the host alone.

```bash
python inference.py --host monet --model-path models/Monet-7B-full \
  --frozen-host --image photo.jpg --question "What is on the desk?"
```

All four hosts support this mode for individual requests and JSONL batches. Each retains its own feedback loop and answer boundaries. IVT-LR still needs `--parent` for its frozen projections.

## Setup

Use one CUDA GPU, Linux and a fresh Python 3.10 environment. Supply a local model and, for SCoLTA mode, its matching adapter. Weights are external. The Transformers dependency provides tokenizers, image processors and generation settings. All four hosts run generation through vLLM.

| Host | What happens during reasoning | Local model | vLLM |
|---|---|---|---|
| `monet` | Feeds the hidden state back for eight steps | Monet-7B-full | 0.10.0 |
| `lvr` | Starts eight steps when the model emits a start marker | LVR-7B | 0.10.0 |
| `ilvr` | Enters and exits reasoning spans of up to eight steps | comt_ckpt | 0.10.0 |
| `ivtlr` | Projects each state through the frozen parent model | Qwen3-VL-8B-Instruct | 0.11.0 |

Run the install command for your host from the repository root. Keep IVT-LR in a separate environment because its worker depends on a different vLLM release.

```bash
# Monet, LVR or ILVR
python -m pip install -r requirements/qwen25.txt
```

```bash
# IVT-LR only
python -m pip install -r requirements/ivtlr.txt
```

Inference defaults to FP16. Pass `--dtype bfloat16` to switch precision. ILVR keeps its final-answer prefix. IVT-LR also requires `--parent checkpoints/ivtlr-parent.pth`.

<details>
<summary><strong>Verify or download a checkpoint</strong></summary>

Use the host name as the adapter key. Use `ivtlr-parent` for the frozen parent. To verify an existing file, run

```bash
python weights.py monet checkpoints/monet.pt
```

If you have a direct HTTPS URL from a trusted provider, set `ADAPTER_URL` and run

```bash
python weights.py monet checkpoints/monet.pt --url "$ADAPTER_URL"
```

The downloader checks the [expected SHA-256 digest](src/latent_transition/weights.py) before creating the destination file. The loaders also check weights before inference. IVT-LR additionally checks the base model configuration.

</details>

## Batch inference

Put one request per line in `questions.jsonl`. Paths resolve relative to that file. Each ID must be unique. Omit it to use the line number.

```jsonl
{"id":"desk","image":"before.jpg","question":"What is on the desk?"}
{"id":"change","images":["before.jpg","after.jpg"],"question":"Which object moved, and where did it go?"}
```

```bash
python inference.py --host monet \
  --model-path models/Monet-7B-full \
  --adapter-path checkpoints/monet.pt \
  --input questions.jsonl --batch 8 \
  --output outputs/answers.jsonl
```

The model loads once for the file. Each output line contains `id` and `raw_output` in input order. Choose a new output path for each run. Reduce `--batch` if GPU memory is limited.

**Throughput example.** On one NVIDIA L20, Monet + SCoLTA (vLLM, FP16) processed 2.04 questions/s at concurrency 1 and 19.19 questions/s at concurrency 64. Both runs used the same 128 MMVP requests after 64 warm-up requests. Rates include image processing, generation and output writing.

## Train an adapter

[The training guide](configs/README.md) covers data preparation, a CPU preflight check, single-GPU BF16 training and resuming from a checkpoint. Edit [training.json](configs/training.json) to change the schedule. The exported adapter runs with the same vLLM commands as the release weights.

## Explore the code

- [Inference entry point](inference.py) handles images, questions and JSONL requests.
- [Routing and low-rank updates](src/latent_transition/hosts/native/monet/vllm/routing.py) implement expert selection and scaling.
- [Host implementations](environments/) handle feedback, token boundaries and scheduling.

For CPU tests, install pytest and PyArrow in the host environment and run `PYTHONPATH=src python -m pytest -q`.
