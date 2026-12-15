"""Train, resume, predict, or evaluate the Santander presence and addition MLPs."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..baselines.data import parquet_batches, read_json, write_csv, write_json
from ..baselines.metrics import top_candidates
from ..experiment_io import atomic_file, atomic_json, package_versions, staged_directory
from .contract import MaskedRankingTotals, PreparedData, rankings_frame, score_rows, update_ranking
from .evaluation import evaluate_artifact
from .nn import ProductMLP, masked_bce


def device_for(name):
    if name != "auto":
        device = torch.device(name)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Use a CUDA-enabled PyTorch build and NVIDIA driver.")
        return device
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def model_for(data, config):
    return ProductMLP(
        len(data.numeric), data.cardinalities, len(data.products), config["hidden_width"], config["dropout"],
        hidden_layers=config.get("hidden_layers"),
    )


def tensor_to_device(values, device, pin_memory=False):
    tensor = torch.from_numpy(values)
    if pin_memory and device.type == "cuda":
        return tensor.pin_memory().to(device, non_blocking=True)
    return tensor.to(device)


def resolve_precision(requested, device):
    if requested == "auto":
        if device.type != "cuda":
            return "fp32"
        return "bf16" if torch.cuda.is_bf16_supported() else "fp16"
    if requested not in {"fp32", "bf16", "fp16"}:
        raise ValueError(f"Unknown training precision {requested}.")
    if requested != "fp32" and device.type != "cuda":
        raise ValueError("FP16 and BF16 training require a CUDA device.")
    if requested == "bf16" and not torch.cuda.is_bf16_supported():
        raise ValueError("This CUDA device does not support BF16. Choose auto or fp16.")
    return requested


def prefetch_batches(batches, enabled):
    if not enabled:
        yield from batches
        return
    batches = iter(batches)
    with ThreadPoolExecutor(max_workers=1) as pool:
        next_batch = pool.submit(next, batches, None)
        while (batch := next_batch.result()) is not None:
            next_batch = pool.submit(next, batches, None)
            yield batch


def predict_batch(model, batch, device, data, *, pin_memory=False):
    values = model(
        tensor_to_device(batch.numeric.copy(), device, pin_memory),
        tensor_to_device(batch.categorical.copy(), device, pin_memory),
    )
    scores = values.sigmoid().cpu().numpy()
    unlearnable = np.asarray(data.manifest["unlearnable_in_train"], dtype=bool)
    scores[:, unlearnable] = np.asarray(data.manifest["fallback_scores"])[unlearnable]
    return scores


def train_epoch(model, optimizer, data, config, target_mode, seed, epoch, device, scaler):
    model.train()
    torch.manual_seed(seed + epoch)
    random = np.random.default_rng(seed + epoch)
    weighted_loss = 0.0
    observed = 0
    skipped = 0
    pin = config.get("pin_memory", False)
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(config["precision"])
    for month in random.permutation(data.manifest["months"]["train"]):
        batches = data.batches(month, config["batch_size"], outcomes=True)
        for batch in prefetch_batches(batches, config.get("prefetch", False)):
            safe, known = batch.targets(target_mode)
            count = int(known.sum())
            if not count:
                skipped += 1
                continue
            order = random.permutation(len(batch.keys))
            x_numeric = tensor_to_device(batch.numeric[order], device, pin)
            x_categorical = tensor_to_device(batch.categorical[order], device, pin)
            y = tensor_to_device(safe[order], device, pin)
            mask = tensor_to_device(known[order], device, pin)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=dtype) if dtype else nullcontext():
                logits = model(x_numeric, x_categorical)
            loss = masked_bce(logits.float(), y, mask)
            value = float(loss.detach().cpu())
            if not np.isfinite(value):
                raise ValueError("A non-finite training loss was observed.")
            if scaler is None:
                loss.backward()
                optimizer.step()
            else:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            weighted_loss += value * count
            observed += count
    if not observed:
        raise ValueError("No supervised positions in the training split.")
    return weighted_loss / observed, observed, skipped


def validate(model, data, config, device):
    model.eval()
    pooled = MaskedRankingTotals(data.products)
    by_month = []
    with torch.inference_mode():
        for month in data.manifest["months"]["valid"]:
            totals = MaskedRankingTotals(data.products)
            batches = data.batches(month, config.get("validation_batch_size", config["batch_size"]), outcomes=True)
            for batch in prefetch_batches(batches, config.get("prefetch", False)):
                scores = predict_batch(model, batch, device, data, pin_memory=config.get("pin_memory", False))
                update_ranking(totals, batch, scores)
            by_month.append({"as_of_month": month, **totals.summary()})
            pooled.add(totals)
    return pooled.summary(), by_month


def run_signature(data, target_mode, seed, config):
    parameters = {key: value for key, value in config.items() if key != "epochs"}
    return {
        "data_sha256": data.manifest["data_fingerprint"]["sha256"],
        "target": target_mode,
        "seed": seed,
        "model_config": parameters,
        "product_order": list(data.products),
        "feature_schema": data.manifest["feature_schema"],
        "training_label_cutoff": data.manifest["training_label_cutoff"],
        "selection_label_cutoff": data.manifest["selection_label_cutoff"],
    }


def read_checkpoint(path, device):
    return torch.load(path, map_location=device, weights_only=True)


def train(data, output, target_mode, seed, config, resume, device):
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output / "checkpoint.pt"
    config_path = output / "config_resolved.json"
    # Selection always uses FP32 scores and pooled complete-case MAP@7.
    config = dict(config, precision=resolve_precision(config.get("precision", "fp32"), device))
    signature = run_signature(data, target_mode, seed, config)
    version_hash = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:12]
    model_version = f"nn-{target_mode}-{version_hash}"
    torch.manual_seed(seed)
    model = model_for(data, config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"],
    )
    scaler = torch.amp.GradScaler("cuda") if config["precision"] == "fp16" else None
    best_score = -np.inf
    best_weights = None
    best_epoch = stale = 0
    history, validation_history = [], []
    start = 1

    if resume and checkpoint_path.is_file():
        checkpoint = read_checkpoint(checkpoint_path, device)
        if checkpoint["signature"] != signature:
            raise ValueError("Resume requires identical dataset, schema, seed, and hyperparameters.")
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if scaler is not None:
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
        best_weights = checkpoint["best_state_dict"]
        best_score = checkpoint["best_score"]
        best_epoch, stale = checkpoint["best_epoch"], checkpoint["stale"]
        history, validation_history = checkpoint["history"], checkpoint["validation_history"]
        start = checkpoint["epoch"] + 1
    elif resume:
        if not config_path.is_file() or read_json(config_path)["signature"] != signature:
            raise ValueError("No checkpoint or matching run configuration was found for resume.")
    elif any(output.iterdir()):
        raise FileExistsError(f"{output} is not empty. Use --resume or choose a new run directory.")

    atomic_json(config_path, {
        **config, "signature": signature, "model_version": model_version,
        "device": str(device), "packages": package_versions("torch", "numpy", "pandas", "pyarrow"),
    })
    for epoch in range(start, config["epochs"] + 1):
        if stale >= config["patience"]:
            break
        cost, observed, skipped = train_epoch(
            model, optimizer, data, config, target_mode, seed, epoch, device, scaler,
        )
        pooled, monthly = validate(model, data, config, device)
        ap = float(pooled["map_at_7"])
        if not np.isfinite(ap):
            raise ValueError("Validation contains no complete-case customers.")
        history.append({
            "epoch": epoch, "train_loss": cost, "labeled_positions": observed,
            "all_masked_batches": skipped, **pooled,
        })
        validation_history.extend({"epoch": epoch, **row} for row in monthly)
        if ap > best_score:
            best_score, best_epoch, stale = ap, epoch, 0
            best_weights = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
        else:
            stale += 1
        checkpoint = {
            "signature": signature, "model_version": model_version,
            "epoch": epoch, "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(), "best_state_dict": best_weights,
            "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
            "best_epoch": best_epoch, "best_score": best_score, "stale": stale,
            "history": history, "validation_history": validation_history,
        }
        atomic_file(checkpoint_path, lambda staging: torch.save(checkpoint, staging))
        print(
            f"Epoch {epoch}: train loss {cost:.6f}, validation MAP@7 {ap:.6f}, "
            f"best epoch {best_epoch}, patience {stale}/{config['patience']}", flush=True,
        )

    write_csv(output / "epochs.csv", pd.DataFrame(history))
    write_csv(output / "validation_by_month.csv", pd.DataFrame(validation_history))
    if best_weights is None:
        raise ValueError("No validation-selected weights were produced.")
    selection = {
        "signature": signature, "model_version": f"{model_version}-epoch{best_epoch}",
        "criterion": "pooled_validation_map_at_7", "best_epoch": best_epoch,
        "best_validation_map_at_7": best_score, "epochs_completed": len(history),
        "stopped_early": stale >= config["patience"] and len(history) < config["epochs"],
    }
    best_path, selection_path = output / "best.pt", output / "selection.json"
    metadata = {key: value for key, value in selection.items() if key != "signature"}
    # Leave a completed checkpoint byte-for-byte intact when resuming an evaluation.
    if not best_path.is_file() or not selection_path.is_file() or read_json(selection_path) != metadata:
        atomic_file(best_path, lambda staging: torch.save(
            {**selection, "model_state_dict": best_weights}, staging,
        ))
        atomic_json(selection_path, metadata)


def predict(data, run, output, split, device):
    recorded = read_checkpoint(run / "checkpoint.pt", device)
    signature = recorded["signature"]
    config = signature["model_config"]
    if signature != run_signature(data, signature["target"], signature["seed"], config):
        raise ValueError("The checkpoint and prepared data do not share the same schema and cutoff.")
    model = model_for(data, config).to(device)
    model.load_state_dict(recorded["best_state_dict"])
    model.eval()
    version = f'{recorded["model_version"]}-epoch{recorded["best_epoch"]}'
    batch_size = config["batch_size"]

    with staged_directory(output) as staged, torch.inference_mode():
        for month in data.manifest["months"][split]:
            with (
                parquet_batches(staged / "scores" / f"{month}.parquet") as write_scores,
                parquet_batches(staged / "rankings" / f"{month}.parquet") as write_rankings,
            ):
                for batch in data.batches(month, batch_size, outcomes=False):
                    scores = predict_batch(model, batch, device, data)
                    ranks = top_candidates(scores, batch.candidates)
                    write_scores(score_rows(batch, data.products, scores, version))
                    write_rankings(rankings_frame(batch, scores, ranks, data.products))
        write_json(staged / "product_order.json", list(data.products))
        write_json(staged / "manifest.json", {
            "data_sha256": signature["data_sha256"], "model_version": version,
            "family": "nn", "target": signature["target"],
            "split": split, "batch_size": batch_size, "months": data.manifest["months"][split],
            "training_label_cutoff": signature["training_label_cutoff"],
            "selection_label_cutoff": signature["selection_label_cutoff"],
        })


def parse():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    training = commands.add_parser("train")
    training.add_argument("--prepared", type=Path, required=True)
    training.add_argument("--target", choices=("presence", "addition"), required=True)
    training.add_argument("--output-dir", type=Path, required=True)
    training.add_argument("--seed", type=int)
    training.add_argument("--batch-size", type=int)
    training.add_argument("--epochs", type=int)
    training.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    training.add_argument("--resume", action="store_true")
    prediction = commands.add_parser("predict")
    prediction.add_argument("--prepared", type=Path, required=True)
    prediction.add_argument("--run-dir", type=Path, required=True)
    prediction.add_argument("--output-dir", type=Path, required=True)
    prediction.add_argument("--split", choices=("valid", "test"), required=True)
    prediction.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("--prepared", type=Path, required=True)
    evaluation.add_argument("--predictions", type=Path, required=True)
    evaluation.add_argument("--output-dir", type=Path, required=True)
    evaluation.add_argument("--split", choices=("valid", "test"), required=True)
    return parser.parse_args()


def main():
    args = parse()
    data = PreparedData(args.prepared)
    if args.action == "train":
        config = data.manifest["config"].copy()
        for key in ("batch_size", "epochs"):
            if getattr(args, key) is not None:
                config[key] = getattr(args, key)
        if min(config["batch_size"], config["epochs"], config["patience"], config["hidden_width"]) < 1:
            raise ValueError("Batch size, epochs, patience, and width must be positive.")
        seed = config["seed"] if args.seed is None else args.seed
        train(data, args.output_dir, args.target, seed, config, args.resume, device_for(args.device))
    elif args.action == "predict":
        predict(data, args.run_dir, args.output_dir, args.split, device_for(args.device))
    else:
        monthly, pooled, by_product = evaluate_artifact(args.predictions, data, args.split)
        with staged_directory(args.output_dir) as output:
            write_csv(output / "metrics_by_month.csv", pd.DataFrame(monthly))
            write_csv(output / "metrics_overall.csv", pd.DataFrame([pooled]))
            write_csv(output / "metrics_by_product.csv", pd.DataFrame(by_product))


if __name__ == "__main__":
    main()
