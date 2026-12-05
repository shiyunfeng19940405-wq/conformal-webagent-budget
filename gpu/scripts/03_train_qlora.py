"""QLoRA group CE on corrected screenshots; strict failure and verified adapter publication."""
import json
import math
import random
import gpu_common as G
import vl_model as V


def main():
    train, data_manifest = G.load_records("train")
    valid, _ = G.load_records("valid")
    preflight_folder, preflight_manifest = G.require("preflight")
    with (preflight_folder / "model_preflight.json").open(encoding="utf-8") as stream:
        preflight = json.load(stream)
    if preflight.get("status") != "passed" or preflight.get("data_manifest") != data_manifest:
        raise RuntimeError("Training requires a successful model preflight on this completed dataset")
    folder = G.fresh("train")
    import torch
    random.seed(G.SEED)
    torch.manual_seed(G.SEED)
    torch.cuda.manual_seed_all(G.SEED)
    rng = random.Random(G.SEED)
    cfg = G.FREEZE["train"]
    epochs = int(cfg["epochs"])
    if epochs < 1 or not 0 < float(cfg["warmup_ratio"]) < 1 or not all(math.isfinite(float(cfg[k])) and float(cfg[k]) > 0 for k in ("lr", "grad_clip")):
        raise ValueError("Invalid training configuration")
    for rec in train:
        G.sample_group(rec, random.Random(0), cfg)
    model, processor, one, zero = V.load(training=True)
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise RuntimeError("No trainable adapter parameters")
    opt = torch.optim.AdamW(params, lr=float(cfg["lr"]))
    total = len(train) * epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=float(cfg["lr"]), total_steps=total,
                                               pct_start=float(cfg["warmup_ratio"]))
    probe = random.Random(G.SEED + 1).sample(valid, min(50, len(valid)))
    probes = []

    def run_probe(step):
        model.eval()
        values = []
        for rec in probe:
            img = G.image(rec["shot"])
            pool = sorted(rec["candidates"], key=lambda c: -c["score"])[:20]
            scores = []
            batch = G.FREEZE["input"]["score_batch_size"]
            for index in range(0, len(pool), batch):
                chunk = pool[index:index + batch]
                scores.extend(V.score_batch(model, processor, one, zero, img, [G.prompt(rec["query"], c) for c in chunk]))
            img.close()
            order = sorted(range(len(pool)), key=lambda i: -scores[i])
            values.append(next((1 / rank for rank, i in enumerate(order, 1) if pool[i]["label"]), 0.0))
        if not values:
            raise RuntimeError("Empty validation probe")
        probes.append({"optimizer_step": step, "n": len(values), "mrr20_proxy": sum(values) / len(values)})
        print("PROBE", probes[-1], flush=True)
        model.train()

    step = 0
    run_probe(step)
    with (folder / "training_steps.jsonl").open("x", encoding="utf-8") as log:
        for epoch in range(epochs):
            rng.shuffle(train)
            for rec in train:
                group = G.sample_group(rec, rng, cfg)
                img = G.image(rec["shot"])
                opt.zero_grad(set_to_none=True)
                scores = V.scores(model, processor, one, zero, img, [G.prompt(rec["query"], c) for c in group])
                img.close()
                loss = -torch.log_softmax(scores.float(), dim=0)[0]
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite training loss")
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(params, float(cfg["grad_clip"]), error_if_nonfinite=True)
                opt.step()
                sched.step()
                step += 1
                entry = {"epoch": epoch, "step": step, "demo": rec["demo"], "turn": rec["turn"],
                         "loss": float(loss.detach()), "gradient_norm": float(norm), "group_records": len(group)}
                log.write(json.dumps(entry, allow_nan=False) + "\n")
                log.flush()
                if step % 10 == 0:
                    print(entry, flush=True)
                if step % 800 == 0:
                    run_probe(step)
    if step != total:
        raise AssertionError("Optimizer/scheduler step count mismatch")
    adapter = folder / "adapter"
    model.save_pretrained(str(adapter), safe_serialization=True)
    processor.save_pretrained(str(folder / "processor"))
    if not (adapter / "adapter_config.json").is_file() or not (adapter / "adapter_model.safetensors").is_file():
        raise RuntimeError("Incomplete adapter save")
    G.load_records("train")
    G.load_records("valid")
    G.write_json(folder / "training_report.json", {"optimizer_steps": step, "expected_steps": total,
                 "n_train": len(train), "probes": probes, "probe_role": "observability only; no automatic checkpoint selection",
                 "data_manifest": data_manifest, "preflight_manifest": preflight_manifest,
                 "adapter_module_counts": model.wlx_adapter_coverage, "provenance": G.provenance()})
    G.publish(folder, G.provenance())
    print("03 COMPLETE", flush=True)


if __name__ == "__main__":
    main()
