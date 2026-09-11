# scripts/visualize_attention.py
"""
PI0 attention visualization (Gemma eager attention monkey-patch)

요구사항 반영:
1) last/mean/raw/norm variant 제거 → "원래 처음 버전" 방식만 사용
   - head mean
   - action horizon mean (denoise)
   - per-sample min-max normalize
2) layer별 파일 저장 금지 → 한 장에 모든 레이어를 "grid"로 합쳐 저장
3) prefix attention도 동일하게 grid로 합쳐 저장
"""

import argparse
import time
from pathlib import Path
import types
import math

import jax
import numpy as np
import torch
from PIL import Image, ImageDraw

import openpi.models.pi0_config as pi0_config
import openpi.models_pytorch.pi0_pytorch as pi0_pytorch
import openpi.training.config as _config
import openpi.training.data_loader as _data

import matplotlib.cm as cm
from transformers.models.gemma import modeling_gemma
from transformers import AutoTokenizer
import torch.nn.functional as F


# ----------------------------
# Recorder (monkey patch)
# ----------------------------
class GemmaAttnRecorder:
    """
    Monkey-patches modeling_gemma.eager_attention_forward to record attn_weights.
    Saves on CPU float32 to avoid GPU OOM.
    """
    def __init__(self, keep_last_n: int = 800):
        self.keep_last_n = keep_last_n
        self.records = []
        self._orig = None
        self.current_step = None   # "prefix" or int denoise step
        self.current_time = None

    def clear(self):
        self.records.clear()

    def _wrap(self, orig_fn):
        def wrapped(module, query, key, value, attention_mask, scaling, dropout: float = 0.0, **kwargs):
            attn_output, attn_weights = orig_fn(
                module, query, key, value, attention_mask, scaling, dropout=dropout, **kwargs
            )
            layer_idx = getattr(module, "_layer_idx", None)
            self.records.append({
                "layer_idx": layer_idx,
                "step": self.current_step,
                "time": self.current_time,
                "attn": attn_weights.detach().to(dtype=torch.float32, device="cpu"),
                "shape": tuple(attn_weights.shape),
            })
            if len(self.records) > self.keep_last_n:
                self.records = self.records[-self.keep_last_n:]
            return attn_output, attn_weights
        return wrapped

    def __enter__(self):
        if self._orig is not None:
            return self
        self._orig = modeling_gemma.eager_attention_forward
        modeling_gemma.eager_attention_forward = self._wrap(self._orig)
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._orig is not None:
            modeling_gemma.eager_attention_forward = self._orig
            self._orig = None


def tag_layer_indices(paligemma_with_expert):
    # paligemma LM layers
    for i, layer in enumerate(paligemma_with_expert.paligemma.language_model.layers):
        layer.self_attn._layer_idx = ("paligemma_lm", i)
    # gemma expert layers
    for i, layer in enumerate(paligemma_with_expert.gemma_expert.model.layers):
        layer.self_attn._layer_idx = ("gemma_expert", i)


# ----------------------------
# Basic image utils
# ----------------------------
def _to_pil_from_tensor(img: torch.Tensor) -> Image.Image:
    """
    img: [C,H,W] torch tensor, value range could be [-1,1] or [0,1] or [0,255]
    """
    img = img.detach().cpu()
    if img.ndim != 3:
        raise ValueError(f"Expected [C,H,W], got {tuple(img.shape)}")

    img = img.permute(1, 2, 0).contiguous()  # CHW -> HWC

    img_min = float(img.min())
    img_max = float(img.max())

    if img_min >= -1.01 and img_max <= 1.01:
        img = img / 2.0 + 0.5
    elif img_min >= 0.0 and img_max <= 1.0:
        pass
    elif img_min >= 0.0 and img_max <= 255.0:
        img = img / 255.0
    else:
        eps = 1e-6
        img = (img - img.min()) / (img.max() - img.min() + eps)

    img = (img.clamp(0, 1) * 255.0).to(torch.uint8).numpy()
    return Image.fromarray(img)


def overlay_to_pil(
    pil_img: Image.Image,
    heatmap_2d: torch.Tensor,
    alpha: float = 0.45,
    label: str | None = None,
) -> Image.Image:
    """
    Create overlay PIL image (no file saving).
    heatmap_2d: [H,W] float32 CPU, normalized [0,1] assumed.
    """
    hm = heatmap_2d.detach().cpu().float().numpy()
    hm = np.clip(hm, 0.0, 1.0)

    colored = cm.viridis(hm)[:, :, :3]  # [H,W,3]
    colored = (colored * 255.0).astype(np.uint8)
    hm_img = Image.fromarray(colored).convert("RGBA")
    hm_img.putalpha(int(alpha * 255))

    base = pil_img.convert("RGBA")
    out = Image.alpha_composite(base, hm_img).convert("RGB")

    if label:
        draw = ImageDraw.Draw(out)
        # label box
        draw.rectangle([0, 0, 260, 22], fill=(0, 0, 0))
        draw.text((4, 4), label, fill=(255, 255, 255))
    return out


def make_grid(
    tiles: list[Image.Image],
    pad: int = 8,
    bg=(0, 0, 0),
    ncols: int | None = None,
) -> Image.Image:
    """
    Arrange tiles into a near-square grid.
    If ncols is None: choose ceil(sqrt(N)).

    All tiles will be pasted into fixed cell size = max(w), max(h).
    """
    if len(tiles) == 0:
        raise ValueError("Empty tiles for grid")

    W = max(t.width for t in tiles)
    H = max(t.height for t in tiles)

    N = len(tiles)
    if ncols is None:
        ncols = int(math.ceil(math.sqrt(N)))
    ncols = max(1, ncols)
    nrows = int(math.ceil(N / ncols))

    canvas_w = ncols * W + (ncols - 1) * pad
    canvas_h = nrows * H + (nrows - 1) * pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), color=bg)

    for idx, tile in enumerate(tiles):
        r = idx // ncols
        c = idx % ncols
        x = c * (W + pad)
        y = r * (H + pad)
        canvas.paste(tile, (x, y))
    return canvas


def append_average_tile(
    tiles: list[Image.Image],
    heatmaps: list[torch.Tensor],
    base_img: Image.Image,
    alpha: float,
    label: str = "AVG all layers",
):
    """
    Append one extra tile: mean heatmap across all layers.
    heatmaps: list of [H,W] tensors.
    """
    if not heatmaps:
        return
    avg_hm = torch.stack([hm.detach().cpu().float() for hm in heatmaps], dim=0).mean(dim=0)
    tiles.append(overlay_to_pil(base_img, avg_hm, alpha=alpha, label=label))


def tokens_to_2d_grid(
    token_values: torch.Tensor,  # [B,N]
    grid_hw=(16, 16),
):
    """
    Convert [B,N] token scores to [B,H,W].
    If N != H*W, resample in 1D to avoid shape mismatch crashes.
    """
    if token_values.ndim != 2:
        raise ValueError(f"Expected [B,N], got {tuple(token_values.shape)}")
    B, N = token_values.shape
    gh, gw = int(grid_hw[0]), int(grid_hw[1])
    target_tokens = gh * gw
    if N == target_tokens:
        return token_values.reshape(B, gh, gw)
    if N == 0:
        return token_values.new_zeros((B, gh, gw))
    resized = F.interpolate(
        token_values[:, None, :], size=target_tokens, mode="linear", align_corners=False
    )[:, 0, :]
    return resized.reshape(B, gh, gw)


# ----------------------------
# Attention record grouping
# ----------------------------
def group_records_by_layer(records, step=None):
    """
    Denoise records only (step is int).
    Return dict: layer_idx -> record (for the target step)
    """
    if not records:
        raise RuntimeError("No attention records captured. Ensure _attn_implementation is 'eager'.")

    steps = [r["step"] for r in records if isinstance(r.get("step", None), int)]
    if step is None:
        step = max(steps) if steps else None

    if step is not None:
        records = [r for r in records if r.get("step") == step]

    out = {}
    for r in records:
        layer_idx = r.get("layer_idx")
        if layer_idx is not None:
            out[layer_idx] = r
    return out, step


def group_prefix_records(records):
    """
    Prefix records only (step == 'prefix')
    Return dict: layer_idx -> record
    """
    prefix_records = [r for r in records if r.get("step") == "prefix"]
    out = {}
    for r in prefix_records:
        layer_idx = r.get("layer_idx")
        if layer_idx is not None:
            out[layer_idx] = r
    return out


# ----------------------------
# Attention -> heatmaps (ORIGINAL-style only)
# ----------------------------
def attn_to_view_heatmaps(
    attn_weights_cpu: torch.Tensor,  # [B,H,Q,K]
    prefix_img_tokens: int = 512,
    view_tokens: int = 256,
    action_horizon: int = 10,
    normalize: bool = True,
    out_hw=(224, 224),
):
    """
    DENOISE:
    - average over heads
    - average over last action_horizon queries
    - take keys within [0:prefix_img_tokens]
    - per-sample min-max normalize
    Returns: list num_views, each [B,out_h,out_w] in [0,1]
    """
    if attn_weights_cpu.ndim != 4:
        raise ValueError(f"Expected [B,H,Q,K], got {tuple(attn_weights_cpu.shape)}")
    B, H, Q, K = attn_weights_cpu.shape
    # print(f"  attn shape: {attn_weights_cpu.shape}, prefix_img_tokens={prefix_img_tokens}, view_tokens={view_tokens}, action_horizon={action_horizon}")
    q0 = max(Q - action_horizon, 0)
    q1 = Q
    # attn shape: torch.Size([1, 8, 51, 611]), prefix_img_tokens=512, view_tokens=256, action_horizon=50

    attn_bqk = attn_weights_cpu.mean(dim=1)  # [B,Q,K]
    k1 = min(prefix_img_tokens, K)
    attn_actions_to_img = attn_bqk[:, q0:q1, :k1]          # [B,Ah,512]
    # img_token_importance = attn_actions_to_img.mean(dim=1) # [B,512]
    img_token_importance = attn_actions_to_img[:, 44:49, :]  # [B,512]
    img_token_importance = img_token_importance.mean(dim=1)  # [B,512]
    num_views = prefix_img_tokens // view_tokens
    heatmaps = []
    for v in range(num_views):
        s = v * view_tokens
        e = (v + 1) * view_tokens
        hm = tokens_to_2d_grid(img_token_importance[:, s:e], grid_hw=(16, 16))
        if normalize:
            hm_min = hm.amin(dim=(1, 2), keepdim=True)
            hm_max = hm.amax(dim=(1, 2), keepdim=True)
            hm = (hm - hm_min) / (hm_max - hm_min + 1e-6)
        hm_up = F.interpolate(hm[:, None, :, :], size=out_hw, mode="bilinear", align_corners=False)[:, 0]
        heatmaps.append(hm_up.contiguous())
    return heatmaps


def suffix_token_to_view_heatmaps(
    attn_weights_cpu: torch.Tensor,  # [B,H,Q,K]
    suffix_token_idx: int = 0,
    prefix_img_tokens: int = 512,
    view_tokens: int = 256,
    normalize: bool = True,
    out_hw=(224, 224),
):
    """
    DENOISE (single suffix token -> image):
    - average over heads
    - select one suffix query token (e.g., robot state token idx 0)
    - take keys within [0:prefix_img_tokens]
    - per-sample min-max normalize
    Returns: list num_views, each [B,out_h,out_w] in [0,1]
    """
    if attn_weights_cpu.ndim != 4:
        raise ValueError(f"Expected [B,H,Q,K], got {tuple(attn_weights_cpu.shape)}")
    B, H, Q, K = attn_weights_cpu.shape
    if not (0 <= suffix_token_idx < Q):
        raise ValueError(f"suffix_token_idx out of range: idx={suffix_token_idx}, Q={Q}")

    attn_bqk = attn_weights_cpu.mean(dim=1)  # [B,Q,K]
    k1 = min(prefix_img_tokens, K)
    img_token_importance = attn_bqk[:, suffix_token_idx, :k1]  # [B,512]

    num_views = prefix_img_tokens // view_tokens
    heatmaps = []
    for v in range(num_views):
        s = v * view_tokens
        e = (v + 1) * view_tokens
        hm = tokens_to_2d_grid(img_token_importance[:, s:e], grid_hw=(16, 16))
        if normalize:
            hm_min = hm.amin(dim=(1, 2), keepdim=True)
            hm_max = hm.amax(dim=(1, 2), keepdim=True)
            hm = (hm - hm_min) / (hm_max - hm_min + 1e-6)
        hm_up = F.interpolate(hm[:, None, :, :], size=out_hw, mode="bilinear", align_corners=False)[:, 0]
        heatmaps.append(hm_up.contiguous())
    return heatmaps


def prefix_attn_to_heatmaps(
    attn_weights_cpu: torch.Tensor,  # [B,H,Q,K]
    view_tokens: int = 256,
    num_views: int = 2,
    normalize: bool = True,
    out_hw=(224, 224),
):
    """
    PREFIX self-attn:
    For each view, sum over all image-key tokens => patch importance
    Returns list per view: [B,out_h,out_w] in [0,1]
    """
    if attn_weights_cpu.ndim != 4:
        raise ValueError(f"Expected [B,H,Q,K], got {tuple(attn_weights_cpu.shape)}")
    B, H, Q, K = attn_weights_cpu.shape

    attn_bqk = attn_weights_cpu.mean(dim=1)  # [B,Q,K]
    prefix_img_tokens = view_tokens * num_views

    heatmaps = []
    for v in range(num_views):
        q_start = v * view_tokens
        q_end = (v + 1) * view_tokens
        view_attn = attn_bqk[:, q_start:q_end, :prefix_img_tokens]  # [B,256,512]
        patch_importance = view_attn.sum(dim=2)  # [B,256]
        hm = tokens_to_2d_grid(patch_importance, grid_hw=(16, 16))
        if normalize:
            hm_min = hm.amin(dim=(1, 2), keepdim=True)
            hm_max = hm.amax(dim=(1, 2), keepdim=True)
            hm = (hm - hm_min) / (hm_max - hm_min + 1e-6)
        hm_up = F.interpolate(hm[:, None, :, :], size=out_hw, mode="bilinear", align_corners=False)[:, 0]
        heatmaps.append(hm_up.contiguous())
    return heatmaps


def prefix_crossview_attn_to_heatmaps(
    attn_weights_cpu: torch.Tensor,  # [B,H,Q,K]
    view_tokens: int = 256,
    num_views: int = 2,
    normalize: bool = True,
    out_hw=(224, 224),
):
    """
    PREFIX cross-view:
    view q -> view k attention mass per query patch (sum over key view tokens)
    Returns dict like 'view0_to_view1': [B,out_h,out_w] normalized [0,1]
    """
    if attn_weights_cpu.ndim != 4:
        raise ValueError(f"Expected [B,H,Q,K], got {tuple(attn_weights_cpu.shape)}")
    B, H, Q, K = attn_weights_cpu.shape
    attn_bqk = attn_weights_cpu.mean(dim=1)

    out = {}
    for q_view in range(num_views):
        for k_view in range(num_views):
            q_start = q_view * view_tokens
            q_end = (q_view + 1) * view_tokens
            k_start = k_view * view_tokens
            k_end = (k_view + 1) * view_tokens
            cross_attn = attn_bqk[:, q_start:q_end, k_start:k_end]  # [B,256,256]
            patch_attn = cross_attn.sum(dim=2)  # [B,256]
            hm = tokens_to_2d_grid(patch_attn, grid_hw=(16, 16))
            if normalize:
                hm_min = hm.amin(dim=(1, 2), keepdim=True)
                hm_max = hm.amax(dim=(1, 2), keepdim=True)
                hm = (hm - hm_min) / (hm_max - hm_min + 1e-6)
            hm_up = F.interpolate(hm[:, None, :, :], size=out_hw, mode="bilinear", align_corners=False)[:, 0]
            out[f"view{q_view}_to_view{k_view}"] = hm_up.contiguous()
    return out


def lang_to_image_attn_heatmaps(
    attn_weights_cpu: torch.Tensor,  # [B,H,Q,K]
    img_tokens: int = 512,
    view_tokens: int = 256,
    num_views: int = 2,
    normalize: bool = True,
    out_hw=(224, 224),
):
    """
    PREFIX lang->img:
    language query tokens attend to image keys
    aggregate over language tokens => image token importance
    Returns list per view: [B,out_h,out_w] normalized [0,1]
    """
    if attn_weights_cpu.ndim != 4:
        raise ValueError(f"Expected [B,H,Q,K], got {tuple(attn_weights_cpu.shape)}")
    B, H, Q, K = attn_weights_cpu.shape
    attn_bqk = attn_weights_cpu.mean(dim=1)

    lang_start = img_tokens
    lang_end = Q
    if lang_end <= lang_start:
        return None

    lang_to_img = attn_bqk[:, lang_start:lang_end, :img_tokens]  # [B,L,512]
    img_importance = lang_to_img.mean(dim=1)  # [B,512]

    heatmaps = []
    for v in range(num_views):
        s = v * view_tokens
        e = (v + 1) * view_tokens
        hm = tokens_to_2d_grid(img_importance[:, s:e], grid_hw=(16, 16))
        if normalize:
            hm_min = hm.amin(dim=(1, 2), keepdim=True)
            hm_max = hm.amax(dim=(1, 2), keepdim=True)
            hm = (hm - hm_min) / (hm_max - hm_min + 1e-6)
        hm_up = F.interpolate(hm[:, None, :, :], size=out_hw, mode="bilinear", align_corners=False)[:, 0]
        heatmaps.append(hm_up.contiguous())
    return heatmaps


# ----------------------------
# Args
# ----------------------------
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("config_name", type=str, help="Preset config name (e.g., pi0_libero)")
    parser.add_argument("--weight_path", type=str, default="/media/hdd1/sehwa18/pi0_libero",
                        help="dir containing model.safetensors")
    parser.add_argument("--out_dir", type=str, default="/home/sehwa18/openpi_view/scripts/attention_outputs")

    # run controls
    parser.add_argument("--num_batches", type=int, default=5)
    parser.add_argument("--max_items_per_batch", type=int, default=1)
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--num_steps", type=int, default=10)

    # saving
    parser.add_argument("--save_original", action="store_true")

    # attention visualization
    parser.add_argument("--save_attn_vis", action="store_true")
    parser.add_argument("--attn_alpha", type=float, default=0.45)
    parser.add_argument("--attn_keep_last_n", type=int, default=900)
    parser.add_argument("--attn_dirname", type=str, default="attention_outputs")
    parser.add_argument(
        "--attn_minmax_norm",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Per-sample min-max normalize heatmaps. Disable for absolute-scale comparison across layers.",
    )

    # which blocks to include
    parser.add_argument("--include_blocks", type=str, default="gemma_expert,paligemma_lm",
                        help='comma-separated: gemma_expert,paligemma_lm (default: both)')

    # grid layout
    parser.add_argument("--grid_pad", type=int, default=8)
    parser.add_argument("--grid_cols", type=int, default=0,
                        help="0 => auto ceil(sqrt(N)), else fixed columns")

    return parser.parse_args()


# ----------------------------
# Main
# ----------------------------
@torch.no_grad()
def main():
    args = parse_args()
    config = _config.get_config(args.config_name)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    loader = _data.create_data_loader(config, framework="pytorch", shuffle=bool(args.shuffle))

    # model config
    if not isinstance(config.model, pi0_config.Pi0Config):
        model_cfg = pi0_config.Pi0Config(
            dtype=config.pytorch_training_precision,
            action_dim=config.model.action_dim,
            action_horizon=config.model.action_horizon,
            max_token_len=config.model.max_token_len,
            paligemma_variant=getattr(config.model, "paligemma_variant", "gemma_2b"),
            action_expert_variant=getattr(config.model, "action_expert_variant", "gemma_300m"),
            pi05=getattr(config.model, "pi05", False),
        )
    else:
        model_cfg = config.model

    # keep float32 for stable attention math / debug
    object.__setattr__(model_cfg, "dtype", "float32")

    model = pi0_pytorch.PI0Pytorch(model_cfg).to(device)
    model.eval()
    tag_layer_indices(model.paligemma_with_expert)

    hf_tokenizer = AutoTokenizer.from_pretrained("google/paligemma-3b-pt-224")

    # load weights
    if args.weight_path is not None:
        import safetensors.torch
        safetensors_path = Path(args.weight_path) / "model.safetensors"
        if not safetensors_path.exists():
            raise FileNotFoundError(f"model.safetensors not found at: {safetensors_path}")
        safetensors.torch.load_model(model, str(safetensors_path))
        print(f"[OK] Loaded weights from {safetensors_path}")

    include_set = {s.strip() for s in args.include_blocks.split(",") if s.strip()}

    total_items = 0
    total_time = 0.0

    for batch_idx, batch in enumerate(loader):
        if batch_idx >= args.num_batches:
            break

        observation, _gt_actions = batch
        observation = jax.tree.map(lambda x: x.to(device), observation)

        bsz = int(observation.state.shape[0])
        k = min(bsz, args.max_items_per_batch)

        for i in range(k):
            obs_i = jax.tree.map(lambda x: x[i:i+1] if torch.is_tensor(x) else x, observation)

            item_dir = out_dir / args.attn_dirname / f"batch{batch_idx:03d}_item{i:02d}"
            item_dir.mkdir(parents=True, exist_ok=True)

            # save original images (optional)
            if args.save_original:
                imgs = getattr(obs_i, "images", None)
                if imgs is not None and isinstance(imgs, dict):
                    for key, t in imgs.items():
                        if torch.is_tensor(t):
                            tt = t[0]
                            if tt.ndim == 3 and tt.shape[0] != 3 and tt.shape[-1] == 3:
                                tt = tt.permute(2, 0, 1).contiguous()
                            _to_pil_from_tensor(tt).save(item_dir / f"{key}_orig.png")

            # preload base/wrist PILs
            key_order = ["base_0_rgb", "left_wrist_0_rgb"]
            pil_images = {}
            for key in key_order:
                if hasattr(obs_i, "images") and key in obs_i.images:
                    timg = obs_i.images[key][0]
                    if timg.ndim == 3 and timg.shape[0] != 3 and timg.shape[-1] == 3:
                        timg = timg.permute(2, 0, 1).contiguous()
                    pil_images[key] = _to_pil_from_tensor(timg)

            # recorder setup
            recorder = None
            orig_denoise_step = None

            if args.save_attn_vis:
                recorder = GemmaAttnRecorder(keep_last_n=int(args.attn_keep_last_n))
                recorder.current_step = "prefix"
                recorder.current_time = None

                orig_denoise_step = model.denoise_step

                def denoise_step_wrapped(self, state, prefix_pad_masks, past_key_values, x_t, timestep):
                    t0 = float(timestep[0].detach().to("cpu")) if torch.is_tensor(timestep) else float(timestep)
                    denoise_step_wrapped.step += 1
                    recorder.current_step = denoise_step_wrapped.step
                    recorder.current_time = t0
                    return orig_denoise_step(state, prefix_pad_masks, past_key_values, x_t, timestep)

                denoise_step_wrapped.step = -1
                model.denoise_step = types.MethodType(denoise_step_wrapped, model)

            # inference
            t0 = time.perf_counter()
            if args.save_attn_vis:
                with recorder:
                    _ = model.sample_actions(device, obs_i, noise=None, num_steps=int(args.num_steps))
            else:
                _ = model.sample_actions(device, obs_i, noise=None, num_steps=int(args.num_steps))

            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0

            total_items += 1
            total_time += dt
            print(f"[OK] batch={batch_idx} item={i} sample_actions time={dt*1000:.1f} ms")

            if args.save_attn_vis and orig_denoise_step is not None:
                model.denoise_step = orig_denoise_step

            # decode task text
            task_text = None
            if hasattr(obs_i, "tokenized_prompt") and obs_i.tokenized_prompt is not None:
                try:
                    tokens = obs_i.tokenized_prompt[0].cpu().numpy()
                    if hasattr(obs_i, "tokenized_prompt_mask") and obs_i.tokenized_prompt_mask is not None:
                        mask = obs_i.tokenized_prompt_mask[0].cpu().numpy()
                        tokens = tokens[mask.astype(bool)]
                    task_text = hf_tokenizer.decode(tokens, skip_special_tokens=True)
                    with open(item_dir / "task.txt", "w") as f:
                        f.write(task_text)
                    print(f"  [task] {task_text}")
                except Exception as e:
                    print(f"  [WARN] decode task failed: {e}")

            if not args.save_attn_vis:
                continue

            # ----------------------------
            # DENOISE: grid of all layers (per view)
            # ----------------------------
            denoise_layer_records, target_step = group_records_by_layer(recorder.records)

            # filter layers
            denoise_selected = []
            for layer_idx, rec in sorted(denoise_layer_records.items()):
                if not (isinstance(layer_idx, tuple) and len(layer_idx) == 2):
                    continue
                name, layer_num = layer_idx
                if name in include_set:
                    denoise_selected.append((layer_idx, rec))

            prefix_img_tokens = 512
            view_tokens = 256
            robot_state_suffix_token_idx = 0
            action_horizon = int(getattr(model_cfg, "action_horizon", 10))

            ncols = None if args.grid_cols <= 0 else int(args.grid_cols)

            for vi, key in enumerate(key_order):
                if key not in pil_images:
                    continue

                tiles = []
                layer_hms = []
                for (name, layer_num), rec in denoise_selected:
                    attn = rec["attn"]
                    hms = attn_to_view_heatmaps(
                        attn,
                        prefix_img_tokens=prefix_img_tokens,
                        view_tokens=view_tokens,
                        action_horizon=action_horizon,
                        normalize=bool(args.attn_minmax_norm),
                        out_hw=(224, 224),
                    )
                    hm = hms[vi][0]
                    layer_hms.append(hm)
                    label = f"{name} L{layer_num:02d}"
                    tiles.append(overlay_to_pil(pil_images[key], hm, alpha=float(args.attn_alpha), label=label))

                if tiles:
                    append_average_tile(
                        tiles,
                        layer_hms,
                        pil_images[key],
                        alpha=float(args.attn_alpha),
                    )
                    grid = make_grid(tiles, pad=int(args.grid_pad), bg=(0, 0, 0), ncols=ncols)
                    out_path = item_dir / f"denoise_grid_all_layers_{key}.png"
                    grid.save(out_path)
                    print(f"  [attn] saved: {out_path}")

                robot_tiles = []
                robot_layer_hms = []
                for (name, layer_num), rec in denoise_selected:
                    attn = rec["attn"]
                    robot_hms = suffix_token_to_view_heatmaps(
                        attn,
                        suffix_token_idx=robot_state_suffix_token_idx,
                        prefix_img_tokens=prefix_img_tokens,
                        view_tokens=view_tokens,
                        normalize=bool(args.attn_minmax_norm),
                        out_hw=(224, 224),
                    )
                    hm = robot_hms[vi][0]
                    robot_layer_hms.append(hm)
                    label = f"{name} L{layer_num:02d}"
                    robot_tiles.append(overlay_to_pil(pil_images[key], hm, alpha=float(args.attn_alpha), label=label))

                if robot_tiles:
                    append_average_tile(
                        robot_tiles,
                        robot_layer_hms,
                        pil_images[key],
                        alpha=float(args.attn_alpha),
                    )
                    robot_grid = make_grid(robot_tiles, pad=int(args.grid_pad), bg=(0, 0, 0), ncols=ncols)
                    out_path = item_dir / f"denoise_robot_state_grid_all_layers_{key}.png"
                    robot_grid.save(out_path)
                    print(f"  [attn] saved: {out_path}")

            # ----------------------------
            # PREFIX: grid of all layers (self-attn, lang->img, cross-view)
            # ----------------------------
            prefix_layer_records = group_prefix_records(recorder.records)
            if prefix_layer_records:
                prefix_selected = []
                for layer_idx, rec in sorted(prefix_layer_records.items()):
                    if not (isinstance(layer_idx, tuple) and len(layer_idx) == 2):
                        continue
                    name, layer_num = layer_idx
                    if name in include_set:
                        prefix_selected.append((layer_idx, rec))

                # (A) prefix self-attn grid (per view)
                for vi, key in enumerate(key_order):
                    if key not in pil_images:
                        continue
                    tiles = []
                    layer_hms = []
                    for (name, layer_num), rec in prefix_selected:
                        attn = rec["attn"]
                        self_hms = prefix_attn_to_heatmaps(
                            attn,
                            view_tokens=view_tokens,
                            num_views=2,
                            normalize=bool(args.attn_minmax_norm),
                            out_hw=(224, 224),
                        )
                        hm = self_hms[vi][0]
                        layer_hms.append(hm)
                        label = f"{name} L{layer_num:02d}"
                        tiles.append(overlay_to_pil(pil_images[key], hm, alpha=float(args.attn_alpha), label=label))

                    if tiles:
                        append_average_tile(
                            tiles,
                            layer_hms,
                            pil_images[key],
                            alpha=float(args.attn_alpha),
                        )
                        grid = make_grid(tiles, pad=int(args.grid_pad), bg=(0, 0, 0), ncols=ncols)
                        out_path = item_dir / f"prefix_self_grid_all_layers_{key}.png"
                        grid.save(out_path)
                        print(f"  [prefix] saved: {out_path}")

                # (B) prefix lang->img grid (per view)
                for vi, key in enumerate(key_order):
                    if key not in pil_images:
                        continue
                    tiles = []
                    layer_hms = []
                    for (name, layer_num), rec in prefix_selected:
                        attn = rec["attn"]
                        lang2img = lang_to_image_attn_heatmaps(
                            attn,
                            img_tokens=prefix_img_tokens,
                            view_tokens=view_tokens,
                            num_views=2,
                            normalize=bool(args.attn_minmax_norm),
                            out_hw=(224, 224),
                        )
                        if lang2img is None:
                            continue
                        hm = lang2img[vi][0]
                        layer_hms.append(hm)
                        label = f"{name} L{layer_num:02d}"
                        tiles.append(overlay_to_pil(pil_images[key], hm, alpha=float(args.attn_alpha), label=label))

                    if tiles:
                        append_average_tile(
                            tiles,
                            layer_hms,
                            pil_images[key],
                            alpha=float(args.attn_alpha),
                        )
                        grid = make_grid(tiles, pad=int(args.grid_pad), bg=(0, 0, 0), ncols=ncols)
                        out_path = item_dir / f"prefix_lang2img_grid_all_layers_{key}.png"
                        grid.save(out_path)
                        print(f"  [prefix] saved: {out_path}")

                # (C) prefix cross-view grid (view0->view1 over base, view1->view0 over wrist)
                # view0_to_view1 (query view0) overlay on base_0_rgb
                if "base_0_rgb" in pil_images:
                    tiles = []
                    layer_hms = []
                    for (name, layer_num), rec in prefix_selected:
                        attn = rec["attn"]
                        cross = prefix_crossview_attn_to_heatmaps(
                            attn,
                            view_tokens=view_tokens,
                            num_views=2,
                            normalize=bool(args.attn_minmax_norm),
                            out_hw=(224, 224),
                        )
                        if "view0_to_view1" not in cross:
                            continue
                        hm = cross["view0_to_view1"][0]
                        layer_hms.append(hm)
                        label = f"{name} L{layer_num:02d}"
                        tiles.append(overlay_to_pil(pil_images["base_0_rgb"], hm, alpha=float(args.attn_alpha), label=label))
                    if tiles:
                        append_average_tile(
                            tiles,
                            layer_hms,
                            pil_images["base_0_rgb"],
                            alpha=float(args.attn_alpha),
                        )
                        grid = make_grid(tiles, pad=int(args.grid_pad), bg=(0, 0, 0), ncols=ncols)
                        out_path = item_dir / "prefix_cross_view0_to_view1_grid_all_layers.png"
                        grid.save(out_path)
                        print(f"  [prefix] saved: {out_path}")

                # view1_to_view0 overlay on left_wrist_0_rgb
                if "left_wrist_0_rgb" in pil_images:
                    tiles = []
                    layer_hms = []
                    for (name, layer_num), rec in prefix_selected:
                        attn = rec["attn"]
                        cross = prefix_crossview_attn_to_heatmaps(
                            attn,
                            view_tokens=view_tokens,
                            num_views=2,
                            normalize=bool(args.attn_minmax_norm),
                            out_hw=(224, 224),
                        )
                        if "view1_to_view0" not in cross:
                            continue
                        hm = cross["view1_to_view0"][0]
                        layer_hms.append(hm)
                        label = f"{name} L{layer_num:02d}"
                        tiles.append(overlay_to_pil(pil_images["left_wrist_0_rgb"], hm, alpha=float(args.attn_alpha), label=label))
                    if tiles:
                        append_average_tile(
                            tiles,
                            layer_hms,
                            pil_images["left_wrist_0_rgb"],
                            alpha=float(args.attn_alpha),
                        )
                        grid = make_grid(tiles, pad=int(args.grid_pad), bg=(0, 0, 0), ncols=ncols)
                        out_path = item_dir / "prefix_cross_view1_to_view0_grid_all_layers.png"
                        grid.save(out_path)
                        print(f"  [prefix] saved: {out_path}")

            # summary meta
            torch.save(
                {
                    "target_step": target_step,
                    "num_records": len(recorder.records),
                    "include_blocks": sorted(list(include_set)),
                    "attn_minmax_norm": bool(args.attn_minmax_norm),
                    "task_text": task_text,
                },
                item_dir / "summary_meta.pt",
            )

    if total_items > 0:
        print("\n=== Summary ===")
        print(f"items: {total_items}")
        print(f"avg sample_actions time: {(total_time/total_items)*1000:.1f} ms")
    print("[DONE]")


if __name__ == "__main__":
    main()