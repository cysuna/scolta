# Train SCoLTA

Start in the repository root with the [environment for your host](../README.md#setup). Install the extra training dependency with `python -m pip install -r requirements/training.txt`. Training uses one BF16-capable CUDA GPU and keeps the host frozen. The trainer uses Transformers for differentiable forward passes. Generation runs through vLLM.

## Input

Supply a JSONL file with one multiple-choice example per line. This synthetic example illustrates the fields.

```json
{"id":"demo","image":"shapes.jpg","prompt":"Which shape is red? A. Circle B. Square","choice_count":2,"answer":"A","route":[0,1,-1,-1,-1,-1,-1,-1],"secondary":[0,0,-1,-1,-1,-1,-1,-1],"selected":true,"steps":["Compare the colors of the shapes."],"anchor":"Locate the red object."}
```

Image paths resolve relative to the JSONL file. Use `images` for multiple paths. Each of the eight route labels is 0 or 1, with −1 for unknown. Agreement with the secondary label increases the weight. Use an empty list for unavailable steps and an empty string for an annotated anchor with no usable text.

By default each interval draws from the same seeded permutation at its configured offset. Supply `--orders` to override individual intervals with a JSON object mapping interval names to flat lists of IDs. Each list must contain exactly `steps × batch_size` entries. The default joint interval requires annotated anchors in the first two positions of its first 24 batches. The first position selects expert 0 and the second selects expert 1 at the specified depth.

### Optional M3CoT preparation

Data and annotations are external. Install PyArrow and provide M3CoT train Parquet shards, JPEGs named `<id>.jpg` and a metadata directory. The preparer uses the supplied JPEGs, so image encoding affects reproducibility.

- `train.json` is an ordered array of records with `id`, `route` and `secondary`.
- `final_batches.json` is an array of batches with depth `k` and ordered `rows`. Each row has an `id`. Anchor rows include `spans`, a list of half-open character ranges in the source rationale.
- Optional `<host>-orders.json` supplies explicit sample orders, including the initial LVR intervals when replaying their original order.

```bash
PYTHONPATH=src python -m latent_transition.training.prepare \
  --host monet --config configs/training.json --parquet data/parquet \
  --image-dir data/images --metadata data/annotations --output data/monet
```

## Check, train and resume

```bash
python train.py --host monet --data data/monet/train.jsonl \
  --orders data/monet/orders.json --check-data

python train.py --host monet --data data/monet/train.jsonl \
  --orders data/monet/orders.json --model-path models/Monet-7B-full \
  --config configs/training.json --output outputs/monet --save-every 50
```

The CPU check validates file paths, labels and every scheduled batch. It skips image decoding and model loading. For IVT-LR, add `--parent` with the same frozen parent file used for inference.

Choose a new output directory. The trainer saves `resume.pt` after each interval and at the requested frequency. Add `--stop-after N` for a planned interruption at global update N. Repeat the training command with `--resume` and remove the stop limit to continue. Keep the input files, model weights and images unchanged. The restart check hashes the configuration, base model config, data manifest, order file and parent file. It does not hash image contents or base weight shards.

Select the GPU through the scheduler or `CUDA_VISIBLE_DEVICES`. Checkpoints load through CPU memory and use the current CUDA device. When moving a run, preserve the manifest, order file and their relative paths. Different hardware or library versions can change numerical results.

Use `--deterministic` from the start for same-environment restart checks. This recomputes decoder attention during backpropagation to reduce activation memory and can take longer. Default CUDA kernels can produce small differences between runs.

After the final update, load the exported adapter with its digest. Use a trusted digest when moving weights between systems. Omitting the override selects the pinned release digest.

```bash
python inference.py --host monet --model-path models/Monet-7B-full \
  --adapter-path outputs/monet/adapter.pt \
  --adapter-sha256 "$(cat outputs/monet/adapter.sha256)" \
  --image shapes.jpg --question "Which shape is red?"
```

## Training schedule

Edit [training.json](training.json) to change optimizer intervals. The first two intervals form the initial training stage. Each interval gets a new AdamW optimizer and a new linear warmup and decay schedule. Only the listed parameter groups receive gradients. The adapter group includes expert and intensity parameters. Keep frozen host parameters out of both groups.

With `PYTHONPATH=src`, inspect the schedule without loading a model.

```python
from latent_transition.training.schedule import load_schedule

plan = load_schedule("configs/training.json", "monet")
print(plan.total_steps)
for phase, step, settings in plan.updates():
    if step == 1:
        print(phase.name, phase.batch_size, phase.learning_rates, settings)
```

- Update numbers and piecewise linear guide knots start at one within each interval. The last guide value persists through the end.
- Probe positions start at zero and repeat in order. Short paths cycle through anchor depths first, then spread the remaining updates across the listed depths. An omitted row limit uses the batch size before sample filtering.
- Call `plan.build_optimizer(phase, groups)` once per interval. Pass reusable lists of named parameters under `adapter` and `router`. Clip gradients to `plan.max_grad_norm`, call the optimizer, then advance the scheduler. Its internal counter counts completed updates from zero.
- Changing batch sizes or interval lengths may require regenerating the training sample order and matching anchor annotations. Validate them before training.
