"""Read-only GPU environment check; no training or automatic installation."""
import importlib.metadata
import json
import gpu_common as G
import vl_model as V


def main():
    import torch
    names = ["torch", "torchvision", "transformers", "peft", "accelerate", "bitsandbytes", "Pillow", "huggingface-hub"]
    versions = {name: importlib.metadata.version(name) for name in names}
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA/bfloat16 unavailable")
    if not (G.MODEL / "config.json").is_file():
        raise FileNotFoundError(G.MODEL)
    identity = G.checked_model_identity()
    major, minor = torch.cuda.get_device_capability()
    cuda = tuple(map(int, (torch.version.cuda or "0.0").split(".")[:2]))
    if major >= 12 and cuda < (12, 8):
        raise RuntimeError("Blackwell GPUs require a CUDA 12.8+ PyTorch build; install matched torch/torchvision wheels")
    config = V.check_config()
    processor, one, zero = V.load_processor(config)
    print(json.dumps({"versions": versions, "cuda": torch.version.cuda,
                      "gpu": torch.cuda.get_device_name(), "model": str(G.MODEL),
                      "compute_capability": [major, minor], "model_id": G.FREEZE["model_id"],
                      "model_revision": G.FREEZE["model_revision"], "binary_token_ids": {"1": one, "0": zero},
                      "image_size_limits": dict(processor.image_processor.size),
                      "model_files_verified": len(identity)}, indent=2))


if __name__ == "__main__":
    main()
