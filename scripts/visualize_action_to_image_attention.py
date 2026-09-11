"""Visualize action-token-to-image-token attention for trained PI0.5 variants."""

from __future__ import annotations

import argparse
import copy
import dataclasses
import math
from pathlib import Path
from typing import Any

import jax
import matplotlib.pyplot as plt
import numpy as np
import safetensors.torch
import torch
import torch.nn.functional as functional
from transformers.models.gemma import modeling_gemma

from openpi.models import model as _model
from openpi.models_pytorch import pi0_align_pytorch
from openpi.models_pytorch import pi0_perceiver_pytorch
from openpi.models_pytorch import pi0_pytorch
from openpi.models_pytorch.lora_copilot import apply_lora
import openpi.training.config as _config
import openpi.training.data_loader as _data

plt.switch_backend("Agg")

VIEW_KEYS = {
    "third_person": "base_0_rgb",
    "wrist": "left_wrist_0_rgb",
}


@dataclasses.dataclass(frozen=True)
class VariantSpec:
    name: str
    config_name: str
    ckpt_path: Path
    model_module: Any
    needs_extra_config: bool


@dataclasses.dataclass
class AttentionResult:
    maps: dict[str, dict[int, np.ndarray]]
    token_ranges: dict[str, tuple[int, int]]
    image_grid: tuple[int, int]
    num_heads: int
    num_action_tokens: int
    action_token_indices: list[int]


class AttentionCapture:
    """Temporarily captures Gemma eager attention tensors by layer index."""

    def __init__(self, selected_layer_indices: set[int]):
        self.selected_layer_indices = selected_layer_indices
        self.enabled = False
        self.captured: dict[int, torch.Tensor] = {}
        self._original = None

    def __enter__(self):
        self._original = modeling_gemma.eager_attention_forward

        def wrapped(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
            attn_output, attn_weights = self._original(
                module,
                query,
                key,
                value,
                attention_mask,
                scaling,
                dropout=dropout,
                **kwargs,
            )
            layer_idx = getattr(module, "layer_idx", None)
            if self.enabled and layer_idx in self.selected_layer_indices:
                self.captured[layer_idx] = attn_weights.detach().float().cpu()
            return attn_output, attn_weights

        modeling_gemma.eager_attention_forward = wrapped
        return self

    def __exit__(self, exc_type, exc, tb):
        modeling_gemma.eager_attention_forward = self._original


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize action-token-to-visual-token attention maps for Base, Spatial Forcing, and 3D-Aware VLA models."
    )
    parser.add_argument("--base_ckpt", type=Path, required=True)
    parser.add_argument("--sf_ckpt", type=Path, required=True)
    parser.add_argument("--aware_ckpt", type=Path, required=True)
    parser.add_argument("--num_samples", type=int, default=1)
    parser.add_argument("--sample_indices", type=int, nargs="+", default=None)
    parser.add_argument("--layers", type=int, nargs="+", default=[6, 12, 18])
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/attention_maps"))
    parser.add_argument("--num_denoise_steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def clone_train_config(config_name: str, *, batch_size: int = 1) -> _config.TrainConfig:
    config = copy.deepcopy(_config.get_config(config_name))
    config = dataclasses.replace(config, batch_size=batch_size, num_workers=0, wandb_enabled=False)
    model_cfg = copy.deepcopy(config.model)
    object.__setattr__(model_cfg, "dtype", config.pytorch_training_precision)
    if getattr(model_cfg, "pi05", False):
        # Training scripts force PI0.5 to a 48-token language budget; use the same convention here.
        object.__setattr__(model_cfg, "max_token_len", 48)
    return dataclasses.replace(config, model=model_cfg)


def build_model(spec: VariantSpec, device: torch.device) -> torch.nn.Module:
    config = clone_train_config(spec.config_name)
    model_cfg = config.model
    model = (
        spec.model_module.PI0Pytorch(model_cfg, config)
        if spec.needs_extra_config
        else spec.model_module.PI0Pytorch(model_cfg)
    )
    if config.lora_enabled:
        apply_lora(
            model,
            rank=config.lora_rank,
            alpha=config.lora_alpha,
            dropout=config.lora_dropout,
            target_modules=config.lora_target_modules,
        )

    ckpt_file = spec.ckpt_path / "model.safetensors" if spec.ckpt_path.is_dir() else spec.ckpt_path
    if not ckpt_file.exists():
        raise FileNotFoundError(f"Missing checkpoint file: {ckpt_file}")
    safetensors.torch.load_model(model, ckpt_file, strict=True, device=str(device))
    model.eval()
    model.requires_grad_(requires_grad=False)
    model.to(device)
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    return model


def make_eval_loader(num_samples: int):
    # Same one-environment strategy as sehwa_visualization.py: load already-transformed
    # LIBERO dataset frames through OpenPI's PyTorch data loader, then run model inference locally.
    config = clone_train_config("pi05_libero_lora", batch_size=1)
    return _data.create_data_loader(config, framework="pytorch", shuffle=False, num_batches=num_samples)


def make_indexed_samples(sample_indices: list[int]) -> tuple[list, list[int]]:
    config = clone_train_config("pi05_libero_lora", batch_size=1)
    data_config = config.data.create(config.assets_dirs, config.model)
    dataset = _data.create_torch_dataset(data_config, config.model.action_horizon, config.model)
    dataset = _data.transform_dataset(dataset, data_config)
    dataset_len = len(dataset)

    if len(set(sample_indices)) != len(sample_indices):
        raise ValueError(f"--sample_indices must be unique, got {sample_indices}.")

    samples = []
    for sample_index in sample_indices:
        if sample_index < 0 or sample_index >= dataset_len:
            raise ValueError(f"Sample index {sample_index} is out of range [0, {dataset_len}).")
        sample = dataset[sample_index]
        batch = jax.tree.map(lambda x: torch.as_tensor(np.asarray(x))[None, ...], sample)
        samples.append(_model.Observation.from_dict(batch))
    return samples, sample_indices


def to_device(observation, device: torch.device):
    def move(x):
        if torch.is_tensor(x):
            return x.to(device)
        return x

    return jax.tree.map(move, observation)


def unpack_preprocessed(model: torch.nn.Module, observation):
    processed = model._preprocess_observation(observation, train=False)  # noqa: SLF001
    if len(processed) == 6:
        images, _, img_masks, lang_tokens, lang_masks, state = processed
    else:
        images, _, _, img_masks, lang_tokens, lang_masks, state = processed
    return images, img_masks, lang_tokens, lang_masks, state


def get_model_image(observation, image_key: str) -> np.ndarray:
    image = observation.images[image_key][0].detach().float().cpu()
    if image.ndim == 3 and image.shape[0] == 3:
        image = image.permute(1, 2, 0)
    image = image.numpy()
    if image.min() < 0.0:
        image = (image + 1.0) / 2.0
    return np.clip(image, 0.0, 1.0)


def make_token_ranges(image_keys: list[str], tokens_per_image: int) -> dict[str, tuple[int, int]]:
    token_ranges = {}
    for image_idx, image_key in enumerate(image_keys):
        start = image_idx * tokens_per_image
        token_ranges[image_key] = (start, start + tokens_per_image)
    return token_ranges


def attention_to_maps(
    captured: dict[int, torch.Tensor],
    *,
    selected_layer_indices: list[int],
    token_ranges: dict[str, tuple[int, int]],
    action_token_indices: list[int],
    image_grid: tuple[int, int],
    image_hw_by_view: dict[str, tuple[int, int]],
) -> tuple[dict[str, dict[int, np.ndarray]], int]:
    maps: dict[str, dict[int, np.ndarray]] = {view: {} for view in VIEW_KEYS}
    num_heads = 0

    for layer_idx in selected_layer_indices:
        if layer_idx not in captured:
            raise RuntimeError(f"Did not capture attention for 0-based layer index {layer_idx}.")
        attn = captured[layer_idx]
        if attn.ndim != 4:
            raise RuntimeError(f"Expected attention [batch, heads, query_tokens, key_tokens], got {tuple(attn.shape)}")

        num_heads = attn.shape[1]
        # The captured tensor has shape [batch, heads, suffix_query_tokens, prefix+suffix_key_tokens].
        # First average over heads, then select action-token queries, then average over action tokens.
        head_avg = attn.mean(dim=1)
        action_avg = head_avg[:, action_token_indices, :].mean(dim=1)

        for view_name, image_key in VIEW_KEYS.items():
            start, end = token_ranges[image_key]
            visual_attention = action_avg[0, start:end]
            patch_map = visual_attention.reshape(*image_grid)
            upsampled = functional.interpolate(
                patch_map[None, None],
                size=image_hw_by_view[view_name],
                mode="bilinear",
                align_corners=False,
            )[0, 0]
            upsampled = upsampled.numpy()
            denom = upsampled.max() - upsampled.min()
            if denom > 1e-8:
                upsampled = (upsampled - upsampled.min()) / denom
            maps[view_name][layer_idx] = upsampled

    return maps, num_heads


@torch.no_grad()
def run_inference_and_extract_attention(
    model: torch.nn.Module,
    observation,
    *,
    selected_layer_indices: list[int],
    device: torch.device,
    noise: torch.Tensor,
    num_denoise_steps: int,
) -> AttentionResult:
    images, img_masks, lang_tokens, lang_masks, state = unpack_preprocessed(model, observation)
    prefix_result = model.embed_prefix(images, img_masks, lang_tokens, lang_masks)
    prefix_embs, prefix_pad_masks, prefix_att_masks = prefix_result[:3]

    image_keys = list(observation.images.keys())
    # Visual-key indices are determined from embed_prefix's layout: all image streams are concatenated
    # first in observation.images order (base_0_rgb, then left_wrist_0_rgb), followed by language tokens.
    num_image_tokens = prefix_embs.shape[1] - lang_tokens.shape[1]
    if num_image_tokens % len(image_keys) != 0:
        raise RuntimeError(f"Cannot split {num_image_tokens} visual tokens across image keys {image_keys}.")
    tokens_per_image = num_image_tokens // len(image_keys)
    grid_side = int(math.sqrt(tokens_per_image))
    if grid_side * grid_side != tokens_per_image:
        raise RuntimeError(f"Expected a square image-token grid, got {tokens_per_image} tokens per image.")
    token_ranges = make_token_ranges(image_keys, tokens_per_image)

    prefix_att_2d_masks = pi0_pytorch.make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
    prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
    prefix_att_2d_masks_4d = model._prepare_attention_masks_4d(prefix_att_2d_masks)  # noqa: SLF001

    model.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"  # noqa: SLF001
    model.paligemma_with_expert.gemma_expert.model.config._attn_implementation = "eager"  # noqa: SLF001
    _, past_key_values = model.paligemma_with_expert.forward(
        attention_mask=prefix_att_2d_masks_4d,
        position_ids=prefix_position_ids,
        past_key_values=None,
        inputs_embeds=[prefix_embs, None],
        use_cache=True,
    )

    # In the suffix-query attention tensor, PI0.5 has only action tokens. For non-PI0.5 models the
    # first suffix token would be state, so the action-token query indices start after that state token.
    state_query_tokens = 0 if getattr(model, "pi05", False) else 1
    action_token_indices = list(range(state_query_tokens, state_query_tokens + model.config.action_horizon))

    capture = AttentionCapture(set(selected_layer_indices))
    with capture:
        x_t = noise
        dt = -1.0 / num_denoise_steps
        for step in range(num_denoise_steps):
            timestep = torch.full((state.shape[0],), 1.0 + step * dt, dtype=torch.float32, device=device)
            capture.enabled = True
            v_t = model.denoise_step(state, prefix_pad_masks, past_key_values, x_t, timestep)
            capture.enabled = False
            x_t = x_t + dt * v_t

    image_hw_by_view = {
        view_name: get_model_image(observation, image_key).shape[:2] for view_name, image_key in VIEW_KEYS.items()
    }
    maps, num_heads = attention_to_maps(
        capture.captured,
        selected_layer_indices=selected_layer_indices,
        token_ranges=token_ranges,
        action_token_indices=action_token_indices,
        image_grid=(grid_side, grid_side),
        image_hw_by_view=image_hw_by_view,
    )

    return AttentionResult(
        maps=maps,
        token_ranges={view: token_ranges[key] for view, key in VIEW_KEYS.items()},
        image_grid=(grid_side, grid_side),
        num_heads=num_heads,
        num_action_tokens=len(action_token_indices),
        action_token_indices=action_token_indices,
    )


def save_view_figure(
    *,
    sample_idx: int,
    view_name: str,
    image: np.ndarray,
    layers: list[int],
    variant_results: dict[str, AttentionResult],
    output_dir: Path,
    filename_tag: str | None = None,
) -> Path:
    fig, axes = plt.subplots(len(variant_results), len(layers), figsize=(4.2 * len(layers), 3.6 * len(variant_results)))
    axes = np.asarray(axes).reshape(len(variant_results), len(layers))

    for row, (variant_name, result) in enumerate(variant_results.items()):
        for col, layer in enumerate(layers):
            layer_idx = layer - 1
            ax = axes[row, col]
            ax.imshow(image)
            ax.imshow(result.maps[view_name][layer_idx], cmap="jet", alpha=0.45)
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(f"Layer {layer}")
            if col == 0:
                ax.set_ylabel(variant_name, rotation=90, labelpad=14)

    fig.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    tag = filename_tag or f"sample{sample_idx}"
    path = output_dir / f"attention_{view_name}_{tag}.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    layers = args.layers
    selected_layer_indices = [layer - 1 for layer in layers]
    if any(layer <= 0 for layer in layers):
        raise ValueError(f"--layers are 1-based layer numbers, got {layers}.")
    if args.num_samples < 1:
        raise ValueError("--num_samples must be at least 1.")

    # User-facing layers are 1-based. The model stores decoder layers in a 0-based ModuleList,
    # so layers 6/12/18 map to internal indices 5/11/17.
    specs = [
        VariantSpec(
            name="Base",
            config_name="pi05_libero_lora",
            ckpt_path=args.base_ckpt,
            model_module=pi0_pytorch,
            needs_extra_config=False,
        ),
        VariantSpec(
            name="Spatial Forcing",
            config_name="pi05_align_libero_lora",
            ckpt_path=args.sf_ckpt,
            model_module=pi0_align_pytorch,
            needs_extra_config=True,
        ),
        VariantSpec(
            name="3D-Aware",
            config_name="pi05_perceiver_libero_lora",
            ckpt_path=args.aware_ckpt,
            model_module=pi0_perceiver_pytorch,
            needs_extra_config=True,
        ),
    ]

    if args.sample_indices is None:
        loader = make_eval_loader(args.num_samples)
        samples = [observation for observation, _actions in loader]
        sample_labels = list(range(len(samples)))
    else:
        samples, sample_labels = make_indexed_samples(args.sample_indices)
    base_model_cfg = clone_train_config("pi05_libero_lora").model
    results_by_sample: list[dict[str, AttentionResult]] = [{} for _ in samples]

    for spec in specs:
        print(f"Extracting attention for {spec.name}...")
        model = build_model(spec, device)
        for sample_idx, obs_batch in enumerate(samples):
            sample_label = sample_labels[sample_idx]
            observation = to_device(obs_batch, device)
            generator = torch.Generator(device="cpu").manual_seed(args.seed + sample_label)
            noise = torch.randn(
                (1, base_model_cfg.action_horizon, base_model_cfg.action_dim),
                generator=generator,
                dtype=torch.float32,
            ).to(device)
            results_by_sample[sample_idx][spec.name] = run_inference_and_extract_attention(
                model,
                observation,
                selected_layer_indices=selected_layer_indices,
                device=device,
                noise=noise,
                num_denoise_steps=args.num_denoise_steps,
            )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    saved_paths: list[Path] = []
    for sample_idx, observation in enumerate(samples):
        sample_label = sample_labels[sample_idx]
        variant_results = results_by_sample[sample_idx]
        for view_name, image_key in VIEW_KEYS.items():
            image = get_model_image(observation, image_key)
            saved_paths.append(
                save_view_figure(
                    sample_idx=sample_label,
                    view_name=view_name,
                    image=image,
                    layers=layers,
                    variant_results=variant_results,
                    output_dir=args.output_dir,
                )
            )

    reference = next(iter(results_by_sample[0].values()))
    print("Attention visualization summary")
    print(f"Dataset samples visualized: {len(samples)}")
    print(f"Dataset sample indices: {sample_labels}")
    print(f"Selected layers: {layers} (1-based), internal indices: {selected_layer_indices} (0-based)")
    print(f"Heads averaged: {reference.num_heads}")
    print(f"Action tokens averaged: {reference.num_action_tokens} at suffix query indices {reference.action_token_indices}")
    print(f"Visual patch grid per view: {reference.image_grid[0]}x{reference.image_grid[1]}")
    print(f"Denoise steps: {args.num_denoise_steps}; attention maps use the final denoising step")
    for view_name, token_range in reference.token_ranges.items():
        print(f"{view_name} visual token range: [{token_range[0]}, {token_range[1]})")
    print("Saved outputs:")
    for path in saved_paths:
        print(f"  {path}")


if __name__ == "__main__":
    main()
