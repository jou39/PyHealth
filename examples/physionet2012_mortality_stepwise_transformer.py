import copy
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import StepWiseTransformer

T = 48
V = 36
SEEDS = (0, 1, 2)
EMBEDDINGS = ("raw", "direct", "grouped")
MASK_LEVELS = (0.0, 0.1, 0.3, 0.5)
N_TRAIN, N_VAL, N_TEST = 160, 60, 120
EPOCHS = 8
BATCH_SIZE = 32
D_MODEL = 16
SCHEMA = {
    "measurements": "tensor",
    "observed": "tensor",
    "padding_mask": "tensor",
    "static": "tensor",
}


def make_samples(n, seed):
    rng = np.random.default_rng(seed)
    risk = rng.standard_normal(n)
    informative = [11, 15, 5, 8, 30]
    samples = []
    for i in range(n):
        steps = int(rng.integers(10, T + 1))
        observed = (rng.random((T, V)) < 0.25).astype(np.float32)
        observed[steps:] = 0.0
        values = rng.standard_normal((T, V)).astype(np.float32)
        values[:, informative] += 0.8 * risk[i]
        padding_mask = np.zeros(T, dtype=np.float32)
        padding_mask[:steps] = 1.0
        samples.append(
            {
                "patient_id": f"s{seed}-{i}",
                "measurements": (observed * values).astype(np.float32),
                "observed": observed,
                "padding_mask": padding_mask,
                "static": rng.standard_normal(8).astype(np.float32),
                "mortality": int(risk[i] + 0.5 * rng.standard_normal() > 0.8),
            }
        )
    return samples


def make_dataset(samples):
    return create_sample_dataset(
        samples=samples,
        input_schema=SCHEMA,
        output_schema={"mortality": "binary"},
    )


def mask_batch(batch, rate, generator):
    if rate == 0.0:
        return batch
    masked = dict(batch)
    observed = batch["observed"].float()
    drop = (torch.rand(observed.shape, generator=generator) < rate) & (observed > 0)
    keep = (~drop).float()
    masked["observed"] = observed * keep
    masked["measurements"] = batch["measurements"].float() * keep
    return masked


def evaluate(model, batches):
    model.eval()
    probs, labels = [], []
    with torch.no_grad():
        for batch in batches:
            out = model(**batch)
            probs.append(out["y_prob"].reshape(-1).cpu())
            labels.append(out["y_true"].reshape(-1).cpu())
    y_prob = torch.cat(probs).numpy()
    y_true = torch.cat(labels).numpy()
    return (
        average_precision_score(y_true, y_prob),
        roc_auc_score(y_true, y_prob),
    )


def train(model, train_loader, val_batches):
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    best_score, best_state = -1.0, None
    for _ in range(EPOCHS):
        model.train()
        for batch in train_loader:
            optimizer.zero_grad()
            model(**batch)["loss"].backward()
            optimizer.step()
        score, _ = evaluate(model, val_batches)
        if score > best_score:
            best_score, best_state = score, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model


def main():
    train_ds = make_dataset(make_samples(N_TRAIN, seed=100))
    val_ds = make_dataset(make_samples(N_VAL, seed=200))
    test_ds = make_dataset(make_samples(N_TEST, seed=300))
    val_batches = list(get_dataloader(val_ds, batch_size=BATCH_SIZE))
    test_batches = list(get_dataloader(test_ds, batch_size=BATCH_SIZE))

    results = {}
    info = {}
    for kind in EMBEDDINGS:
        for seed in SEEDS:
            torch.manual_seed(seed)
            np.random.seed(seed)
            model = StepWiseTransformer(
                train_ds, embedding_type=kind, d_model=D_MODEL
            )
            train_loader = get_dataloader(
                train_ds, batch_size=BATCH_SIZE, shuffle=True
            )
            start = time.time()
            model = train(model, train_loader, val_batches)
            elapsed = time.time() - start
            n_params = sum(p.numel() for p in model.parameters())
            info.setdefault(kind, []).append((n_params, elapsed))
            for rate in MASK_LEVELS:
                generator = torch.Generator().manual_seed(int(rate * 1000) + 7)
                masked = [mask_batch(b, rate, generator) for b in test_batches]
                results.setdefault((kind, rate), []).append(evaluate(model, masked))

    print(f"{'model':<10}{'mask':>6}{'AUPRC':>16}{'AUROC':>16}")
    for kind in EMBEDDINGS:
        for rate in MASK_LEVELS:
            scores = np.array(results[(kind, rate)])
            print(
                f"{kind:<10}{rate:>6.1f}"
                f"{scores[:, 0].mean():>10.3f}+-{scores[:, 0].std():.3f}"
                f"{scores[:, 1].mean():>10.3f}+-{scores[:, 1].std():.3f}"
            )
    print()
    for kind in EMBEDDINGS:
        params = info[kind][0][0]
        seconds = np.mean([t for _, t in info[kind]])
        print(f"{kind:<10}params={params:>8}  train_seconds={seconds:.1f}")


if __name__ == "__main__":
    main()