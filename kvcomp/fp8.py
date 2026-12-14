"""Native CUDA FP8 linear projections for the pinned Llama checkpoint."""

from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F


FP8 = torch.float8_e4m3fn
FP8_MAX = torch.finfo(FP8).max
SCHEME = "e4m3fn_per_tensor_weights_dynamic_per_tensor_activations_scaled_mm_v1"


def quantize(tensor):
    values = tensor.float()
    scale = (values.abs().amax() / FP8_MAX).clamp_min(1e-12)
    return (values / scale).clamp(-FP8_MAX, FP8_MAX).to(FP8), scale


class NativeFP8Linear(nn.Module):
    def __init__(self, weight, device):
        super().__init__()
        if any(size % 16 for size in weight.shape):
            raise ValueError(f"FP8 weight dimensions must be multiples of 16: {weight.shape}")
        packed, scale = quantize(weight)
        self.register_buffer("weight", packed.to(device))
        self.register_buffer("scale", scale.to(device))

    def forward(self, x):
        rows = x.reshape(-1, x.shape[-1])
        packed, scale = quantize(rows)
        padding = -packed.shape[0] % 16
        if padding:
            # Copy into a zero-filled aligned FP8 buffer; CUDA GEMM needs aligned rows.
            aligned = torch.empty((packed.shape[0] + padding, packed.shape[1]),
                                  device=x.device, dtype=torch.uint8)
            aligned[:packed.shape[0]].copy_(packed.view(torch.uint8))
            aligned[packed.shape[0]:].zero_()
            packed = aligned.view(FP8)
        y = torch._scaled_mm(packed, self.weight.t(), scale, self.scale,
                             out_dtype=torch.float16)
        return y[:rows.shape[0]].reshape(*x.shape[:-1], self.weight.shape[0])


@torch.no_grad()
def load_llama_fp8(name, revision, config, attention, device):
    """Read one original checkpoint tensor at a time into an FP8/FP16 model."""
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, GenerationConfig
    from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

    device = torch.device(device)
    if config.model_type != "llama" or device.type != "cuda":
        raise ValueError("Native FP8 loader requires a Llama model and CUDA")
    if torch.cuda.get_device_capability(device) < (8, 9):
        raise ValueError("Native CUDA FP8 requires compute capability 8.9 or newer")

    source = Path(name)
    if not source.is_dir():
        source = Path(snapshot_download(name, revision=revision, local_files_only=True))
    shards = sorted(source.glob("model*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No cached safetensors shards in {source}")
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(
            config, torch_dtype=torch.float16, attn_implementation=attention)
    model.model.rotary_emb = LlamaRotaryEmbedding(config, device=device)
    model.generation_config = GenerationConfig.from_pretrained(source)
    targets = dict(model.named_parameters(remove_duplicate=False))
    loaded = set()
    projection_count = 0
    for shard in shards:
        with safe_open(shard, framework="pt", device="cpu") as tensors:
            for key in tensors.keys():
                if key not in targets or key in loaded:
                    raise ValueError(f"Unexpected or repeated checkpoint tensor {key}")
                tensor = tensors.get_tensor(key)
                parent_path, param_name = key.rsplit(".", 1)
                parent = model.get_submodule(parent_path)
                if isinstance(parent, nn.Linear) and parent_path.startswith("model.layers."):
                    if param_name != "weight" or parent.bias is not None:
                        raise ValueError(f"FP8 loader expects bias-free projections: {parent_path}")
                    owner_path, attr = parent_path.rsplit(".", 1)
                    setattr(model.get_submodule(owner_path), attr, NativeFP8Linear(tensor, device))
                    projection_count += 1
                else:
                    setattr(parent, param_name, nn.Parameter(
                        tensor.to(device=device, dtype=torch.float16), requires_grad=False))
                loaded.add(key)

    model.tie_weights()
    if projection_count != 7 * config.num_hidden_layers:
        raise RuntimeError(f"Incomplete FP8 projection load: {projection_count}")
    if any(t.is_meta or t.device != model.device
           for t in (*model.parameters(), *model.buffers())):
        raise RuntimeError("Model still has unmaterialized or off-device tensors")
    if any(isinstance(m, nn.Linear) for m in model.model.layers.modules()):
        raise RuntimeError("Decoder has a non-FP8 linear projection")
    print(f"Loaded {projection_count} native FP8 projections using {SCHEME}", flush=True)
    return model.eval()

