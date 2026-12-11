# Plugging the hybrid fusion into Oscar+ (VinVL)

The VinVL captioning code lives in `oscar/run_captioning.py` of
<https://github.com/microsoft/Oscar>. You change about 10 lines there. Line numbers
drift between commits, so search for the code shown instead.

Do the same edits once and run **both** the baseline (`--fusion_mode none`) and the
hybrid through the same script. That makes the comparison fair.

## 0. Make this repo importable

```bash
git clone https://github.com/microsoft/Oscar.git
cd Oscar && git submodule init && git submodule update   # transformers fork
# from this repo:
export PYTHONPATH=$PYTHONPATH:/path/to/vinvl-dinov2-captioning
```

At the top of `oscar/run_captioning.py`:

```python
from hybrid.oscar_hooks import add_hybrid_args, wrap_model, add_dino_inputs
```

## 1. Arguments — in `main()`, after the last `parser.add_argument(...)`

```python
add_hybrid_args(parser)
args = parser.parse_args()
```

## 2. Wrap the model — in `main()`, right after the model is loaded

Find the place where the Oscar model is built, e.g.
`model = model_class.from_pretrained(checkpoint, config=config)`, and add the line below
**before** `model.to(args.device)`:

```python
model = wrap_model(args, model)
```

## 3. Feed DINOv2 features — in `train()`

The train loop looks like `for step, (img_keys, batch) in enumerate(train_dataloader):`
and builds an `inputs` dict before `outputs = model(**inputs)`. Add just before that call:

```python
inputs = add_dino_inputs(inputs, img_keys, args, args.device)
```

If you use SCST (`--scst`), Oscar calls the model twice inside `scst_train_iter()`
(greedy and sampled decoding). Add the same line before each `model(**inputs)` call
there, and pass `img_keys` into that function.

## 4. Feed DINOv2 features — in `test()`

The test loop is `for step, (img_keys, batch) in tqdm(enumerate(test_dataloader)):`.
Add the same line before `outputs = model(**inputs)`.

## 5. Checkpoints

`save_checkpoint()` calls `model_to_save.save_pretrained(checkpoint_dir)`.
`HybridCaptioner.save_pretrained` writes the Oscar weights **and** `hybrid_fusion.pt`.
When you evaluate with `--eval_model_dir`, `wrap_model` reloads `hybrid_fusion.pt`
automatically.

Oscar's evaluation path also loads the checkpoint with
`model_class.from_pretrained(args.eval_model_dir, config=config)`. Make sure `wrap_model`
is called after that line too.

## 6. Sanity check before a long run

With `--fusion_mode gate_xattn`, step-0 loss must equal the baseline's step-0 loss
(the fusion output layer is zero-initialised). If it doesn't, the features are not
reaching the right place.
