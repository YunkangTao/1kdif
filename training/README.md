# Training

Run from the repository root with Python 3.10+. CIFAR-10 downloads on first use.

```sh
python -m pip install -r training/requirements.txt
python training/train_neural.py --steps 500 --out adapted
# Optional continuation
python training/train_neural.py --resume adapted/last.pt --steps 500
```

Preview `adapted/weights.txt` in the [Neural Edition](../neural.html) under **Weights → Load weights**. Replace the root `weights.txt` to publish. Keep `last.pt` locally. To check the frozen sampler and the new file with Node.js installed, run `python training/check_architecture.py adapted/weights.txt`.

<details>
<summary>Original CUDA training recipes</summary>

Run from `training/`. Landmark fitting also needs a local DINOv3 ViT-L/16 model and Transformers with `DINOv3ViTModel`.

```sh
python fetch_resnet.py
python mentor.py
python teacher_guides.py
python distill_neural.py --recipe A
python landmark_probe.py --encoder /path/to/dinov3-vitl16
python fit_landmarks.py distilled/weights.bin --encoder /path/to/dinov3-vitl16 --out fitted --rounds 10 --examples 24 --batch 240 --seed 357913 --res 1.44 --visual 1.2 --trust .22 --radius 2
```

The separate vector edition uses Node.js for its text codec.

```sh
OPENBLAS_NUM_THREADS=1 python train.py --workers 10 --out cifar1k.bin
python fetch_resnet.py
python search_render.py cuda
python refine.py --out joint --fit 1.3 --seed 740021 --labels 6 4 7 2 3 5 8 9 0 1
python refine.py --out balanced --fit 0.72 --seed 437091 --pool joint --labels 6 4 7 2 3 5 8 9 0 1
python choose_weights.py balanced --out refined.bin
```
</details>
