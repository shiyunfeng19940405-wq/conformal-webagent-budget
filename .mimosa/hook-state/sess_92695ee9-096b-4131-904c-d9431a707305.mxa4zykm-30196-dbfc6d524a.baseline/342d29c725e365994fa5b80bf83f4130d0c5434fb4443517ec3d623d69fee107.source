"""One Qwen3.5-9B model, official nonthinking template and binary scalar for every phase."""
import importlib.metadata
import math
import os
import re
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import gpu_common as G


def check_config():
    from transformers import AutoConfig, Qwen3_5ForConditionalGeneration
    if not callable(Qwen3_5ForConditionalGeneration.from_pretrained):
        raise RuntimeError("Qwen3.5 conditional-generation loader unavailable")
    for package, version in G.FREEZE["runtime_versions"].items():
        if importlib.metadata.version(package) != version:
            raise RuntimeError(f"{package} must be {version}; install this package's requirements.txt")
    config = AutoConfig.from_pretrained(str(G.MODEL), local_files_only=True)
    text, vision = config.text_config, config.vision_config
    if (config.model_type != G.FREEZE["model_type"] or text.hidden_size != 4096
            or text.num_hidden_layers != 32 or text.vocab_size != 248320
            or vision.patch_size != 16 or vision.spatial_merge_size != 2):
        raise RuntimeError("Expected the declared Qwen3.5-9B multimodal architecture")
    if text.layer_types.count("linear_attention") != 24 or text.layer_types.count("full_attention") != 8:
        raise RuntimeError("Unexpected hybrid attention layout")
    return config


def load_processor(config):
    from transformers import AutoProcessor
    factor = config.vision_config.patch_size * config.vision_config.spatial_merge_size
    spec = G.FREEZE["input"]
    size = {"shortest_edge": spec["min_image_tokens"] * factor**2,
            "longest_edge": spec["max_image_tokens"] * factor**2}
    processor = AutoProcessor.from_pretrained(str(G.MODEL), local_files_only=True, size=size)
    processor.tokenizer.padding_side = "left"
    if dict(processor.image_processor.size) != size:
        raise RuntimeError("Image processor did not apply the declared pixel limits")
    if (processor.image_processor.patch_size != config.vision_config.patch_size
            or processor.image_processor.merge_size != config.vision_config.spatial_merge_size):
        raise RuntimeError("Processor/model patch geometry mismatch")
    ids = [processor.tokenizer.encode(s, add_special_tokens=False) for s in ("1", "0")]
    if any(len(x) != 1 for x in ids) or ids[0] == ids[1]:
        raise RuntimeError("Binary scalar head requires two distinct single-token answers")
    for answer, token in zip(("1", "0"), ids):
        if processor.tokenizer.decode(token) != answer:
            raise RuntimeError("Binary answer token does not round-trip")
    render_prompts(processor, ["Check the candidate."])
    return processor, ids[0][0], ids[1][0]


def render_prompts(processor, texts):
    rendered = []
    for text in texts:
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
        prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                               enable_thinking=False)
        if not prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"):
            raise RuntimeError("Official template did not disable thinking before the binary answer")
        if prompt.count("<|image_pad|>") != 1:
            raise RuntimeError("Each scalar prompt must contain exactly one screenshot placeholder")
        rendered.append(prompt)
    return rendered


def adapter_targets(model, config):
    pattern = G.FREEZE["lora"]["target_modules"]
    matches = [name for name, _ in model.named_modules() if re.fullmatch(pattern, name)]
    counts = {kind: sum(f".{kind}." in name for name in matches)
              for kind in ("linear_attn", "self_attn", "mlp")}
    expected = {"linear_attn": config.text_config.layer_types.count("linear_attention") * 5,
                "self_attn": config.text_config.layer_types.count("full_attention") * 4,
                "mlp": config.text_config.num_hidden_layers * 3}
    if counts != expected or any("visual" in name for name in matches):
        raise RuntimeError(f"LoRA text-module coverage mismatch: {counts}, expected {expected}")
    return counts


def load(training=False):
    import torch
    from transformers import BitsAndBytesConfig, Qwen3_5ForConditionalGeneration
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA with bfloat16 support is required")
    G.checked_model_identity()
    config = check_config()
    processor, one, zero = load_processor(config)
    dtype = torch.bfloat16
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype,
                            llm_int8_skip_modules=G.FREEZE["quantization_skip_modules"])
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        str(G.MODEL), local_files_only=True, quantization_config=bnb, device_map={"": 0},
        dtype=dtype, attn_implementation=G.FREEZE["attention_implementation"])
    coverage = adapter_targets(model, config)
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=training,
              gradient_checkpointing_kwargs={"use_reentrant": False})
    # Keep frozen-base precision identical in training and scoring.
    model.model.visual.to(dtype=dtype)
    if training:
        cfg = G.FREEZE["lora"]
        model = get_peft_model(model, LoraConfig(r=cfg["r"], lora_alpha=cfg["alpha"],
                    lora_dropout=cfg["dropout"], target_modules=cfg["target_modules"], task_type="CAUSAL_LM"))
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        model.train()
    else:
        folder, _ = G.require("train")
        expected_adapter = (folder / "adapter").resolve()
        adapter = os.environ.get("WLX_ADAPTER_DIR")
        if adapter and os.path.realpath(adapter) != str(expected_adapter):
            raise RuntimeError("04 and Oracle require this run's completed adapter")
        model = PeftModel.from_pretrained(model, str(expected_adapter), is_trainable=False)
        model.eval()
    model.config.use_cache = False
    model.config.text_config.use_cache = False
    if any(p.requires_grad and "lora_" not in name for name, p in model.named_parameters()):
        raise RuntimeError("Only declared text LoRA parameters may be trained")
    model.wlx_adapter_coverage = coverage
    return model, processor, one, zero


def model_inputs(processor, img, texts):
    import torch
    if not texts:
        raise ValueError("Empty model batch")
    rendered = render_prompts(processor, texts)
    inputs = processor(text=rendered, images=[img] * len(texts), padding=True,
                       truncation=False, return_tensors="pt")
    grid = inputs.get("image_grid_thw")
    if grid is None or grid.shape != (len(texts), 3) or "pixel_values" not in inputs:
        raise RuntimeError("Screenshot inputs missing or image/batch count mismatch")
    merge = processor.image_processor.merge_size**2
    token_counts = grid.prod(dim=1) // merge
    image_id = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    actual = (inputs["input_ids"] == image_id).sum(dim=1)
    if not torch.equal(actual.cpu(), token_counts.cpu()) or (token_counts > G.FREEZE["input"]["max_image_tokens"]).any():
        raise RuntimeError("Screenshot tokens do not match the grid or exceed the declared budget")
    if inputs["input_ids"].shape[1] > G.FREEZE["input"]["max_prompt_tokens"]:
        raise RuntimeError("Prompt exceeds declared resource limit; no text is silently truncated")
    if not inputs["attention_mask"][:, -1].all() or not torch.isfinite(inputs["pixel_values"]).all():
        raise RuntimeError("Invalid left-padding or nonfinite screenshot pixels")
    return inputs.to("cuda")


def scores(model, processor, one, zero, img, texts):
    import torch
    inputs = model_inputs(processor, img, texts)
    logits = model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1, :]
    result = logits[:, one].float() - logits[:, zero].float()
    if not torch.isfinite(result).all():
        raise FloatingPointError("Nonfinite model scores")
    return result


def score_batch(model, processor, one, zero, img, texts):
    import torch
    with torch.no_grad():
        values = scores(model, processor, one, zero, img, texts).cpu().tolist()
    if len(values) != len(texts) or not all(map(math.isfinite, values)):
        raise RuntimeError("Score batch count/finite check failed")
    return values
