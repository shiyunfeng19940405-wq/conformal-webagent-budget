"""Cloud acceptance on actual training screenshots before publishing any research adapter."""
import random
import gpu_common as G
import vl_model as V


def main():
    import torch
    records, data_manifest = G.load_records("train")
    cfg = G.FREEZE["train"]
    groups = [(rec, G.sample_group(rec, random.Random(G.SEED), cfg)) for rec in records]
    rec, group = max(groups, key=lambda item: sum(len(G.prompt(item[0]["query"], c)) for c in item[1]))
    folder = G.fresh("preflight")
    torch.manual_seed(G.SEED)
    torch.cuda.manual_seed_all(G.SEED)
    torch.cuda.reset_peak_memory_stats()
    model, processor, one, zero = V.load(training=True)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=float(cfg["lr"]))
    img = G.image(rec["shot"])
    try:
        texts = [G.prompt(rec["query"], c) for c in group]
        inputs = V.model_inputs(processor, img, texts)
        input_shape = list(inputs["input_ids"].shape)
        image_grid = inputs["image_grid_thw"].cpu().tolist()
        del inputs
        values = V.scores(model, processor, one, zero, img, texts)
        loss = -torch.log_softmax(values.float(), dim=0)[0]
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite preflight group loss")
        loss.backward()
        gradient_sums = {kind: 0.0 for kind in ("linear_attn", "self_attn", "mlp")}
        for name, parameter in model.named_parameters():
            if not parameter.requires_grad:
                continue
            if parameter.grad is None or not torch.isfinite(parameter.grad).all():
                raise RuntimeError(f"Missing/nonfinite LoRA gradient: {name}")
            for kind in gradient_sums:
                if f".{kind}." in name:
                    gradient_sums[kind] += float(parameter.grad.detach().float().abs().sum())
        if not all(value > 0 for value in gradient_sums.values()):
            raise RuntimeError(f"A text adapter family has no gradient: {gradient_sums}")
        norm = torch.nn.utils.clip_grad_norm_(params, float(cfg["grad_clip"]), error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        model.eval()
        batch = G.FREEZE["input"]["score_batch_size"]
        score_values = V.score_batch(model, processor, one, zero, img, texts[:batch])
        torch.cuda.synchronize()
        report = {"status": "passed", "role": "technical acceptance only; temporary weights discarded",
                  "selection": "largest sampled training-group prompt by character count; no valid selection",
                  "demo": rec["demo"], "turn": rec["turn"], "group_records": len(group),
                  "input_shape": input_shape, "image_grid_thw": image_grid,
                  "binary_token_ids": {"1": one, "0": zero}, "loss": float(loss.detach()),
                  "gradient_norm": float(norm), "gradient_abs_sum_by_family": gradient_sums,
                  "adapter_module_counts": model.wlx_adapter_coverage, "score_batch": score_values,
                  "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                  "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                  "total_device_bytes": torch.cuda.get_device_properties(0).total_memory,
                  "data_manifest": data_manifest, "provenance": G.provenance(),
                  "limits": "One actual training group is exercised; not a full epoch or a quality result. Later OOM/numeric failures still stop the run."}
    finally:
        img.close()
    G.write_json(folder / "model_preflight.json", report)
    G.publish(folder, G.provenance())
    print("PREFLIGHT COMPLETE", report, flush=True)


if __name__ == "__main__":
    main()
