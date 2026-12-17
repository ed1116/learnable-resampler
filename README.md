# Learned Resampling for Spatial Alignment in Vision-Language-Action Models

**Edward (Minseok) Choi · B.S. thesis · Seoul National University · 2026**

[**paper** (PDF)](https://ed1116.github.io/assets/learned-resampling.pdf) · [Project overview](https://ed1116.github.io/#research)

This repository implements a learned alternative to fixed bilinear downsampling in Spatial Forcing. During π₀.₅ fine-tuning, a Perceiver-style resampler learns which 3D features to combine for each visual token. Across four LIBERO suites in simulation, the policy achieved **94.8%** average success, compared with **91.0%** for the base policy and **90.0%** for fixed alignment.

## Method

A frozen VGGT model produces a 37 × 37 grid of 3D features for each of two camera views. Each view has a two-layer Perceiver-style resampler with 256 learned queries and 2D positional encodings. The resampled features align with projected intermediate π₀.₅ visual tokens through an index-wise cosine loss. Training combines the action loss with 0.5 × the alignment loss. At inference, the policy runs with its usual inputs and action head.

![Training diagram showing frozen 3D features passing through a learned resampler and aligning with projected intermediate VLA tokens.](docs/figures/training-pipeline.webp)

*The π₀.₅-Resampler training pipeline (thesis Fig. 3.3).*

## LIBERO results

Each variant was evaluated on 10 tasks per suite with 10 rollouts per task in simulation. The variants share the π₀.₅ backbone and use rank-8 LoRA, 20,000 training steps, and a global batch size of 32.

| Variant | Spatial | Object | Goal | Long | Average |
| --- | ---: | ---: | ---: | ---: | ---: |
| π₀.₅-Base | 91.0% | 97.0% | 92.0% | 84.0% | 91.0% |
| π₀.₅-SF | 90.0% | 97.0% | 92.0% | 81.0% | 90.0% |
| **π₀.₅-Resampler** | **100.0%** | **99.0%** | **93.0%** | **87.0%** | **94.8%** |

On four RTX 8000 GPUs, the Resampler took **17.3 s per training step** and used **35.1 GB of VRAM per GPU**, compared with 21.1 s and 40.3 GB for SF. This corresponds to 22.0% higher training throughput and 12.9% lower VRAM usage relative to SF.

![Matched LIBERO-Spatial rollouts showing the resampler lifting a bowl from a drawer and the base policy failing to grasp it.](docs/figures/libero-spatial-comparison.webp)

*In a matched LIBERO-Spatial episode, the Resampler lifts the bowl while the Base policy’s gripper is obstructed by the drawer edge (thesis Fig. 4.2).*

## Code and experiment entry points

The [Perceiver resampler implementation](src/openpi/models_pytorch/pi0_perceiver_pytorch.py) contains the learned queries, per-view compression, and alignment loss. The experiment settings are in the [training configuration](src/openpi/training/config.py).

| Variant | Configuration | Training script |
| --- | --- | --- |
| Base | `pi05_libero_lora` | [`train_pytorch.py`](scripts/train_pytorch.py) |
| SF | `pi05_align_libero_lora` | [`train_align_pytorch.py`](scripts/train_align_pytorch.py) |
| Resampler | `pi05_perceiver_libero_lora` | [`train_perceiver_pytorch.py`](scripts/train_perceiver_pytorch.py) |

Use Python 3.11, `uv`, a CUDA environment, and the LIBERO dataset configured in the repository. The Resampler and SF variants expect a converted π₀.₅ base checkpoint at `checkpoints/pi05_base_full_torch/model.safetensors` and VGGT weights at `checkpoints/vggt/model.pt`. See the [π₀.₅ checkpoint converter](examples/convert_jax_model_to_pytorch.py) and [VGGT weights](https://huggingface.co/facebook/VGGT-1B/blob/main/model.pt).

From the repository root, set up the environment and train the Resampler with the thesis’s four-GPU layout.

```bash
GIT_LFS_SKIP_SMUDGE=1 uv sync
cp -r src/openpi/models_pytorch/transformers_replace/* .venv/lib/python3.11/site-packages/transformers/
uv run scripts/compute_norm_stats.py --config-name pi05_perceiver_libero_lora
uv run torchrun --standalone --nnodes=1 --nproc_per_node=4 \
  scripts/train_perceiver_pytorch.py pi05_perceiver_libero_lora --exp_name thesis_resampler
```

Evaluate the resulting checkpoint with the [policy server](scripts/serve_policy.py) and [LIBERO client](examples/libero/main.py). The four client suite names are `libero_spatial`, `libero_object`, `libero_goal`, and `libero_10`. Environment setup is described in the [LIBERO benchmark guide](examples/libero/README.md).

## Acknowledgments

The implementation builds on [OpenPI](https://github.com/Physical-Intelligence/openpi) and [Spatial Forcing](https://arxiv.org/abs/2510.12276). It uses [VGGT](https://github.com/facebookresearch/vggt) for spatial features and adapts the Perceiver Resampler from [Flamingo](https://arxiv.org/abs/2204.14198). Experiments use the [LIBERO benchmark](https://github.com/Lifelong-Robot-Learning/LIBERO).
