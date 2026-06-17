#!/usr/bin/env python3
"""
Step 2: Train layer-wise probing classifiers on GPU and evaluate.

Uses PyTorch L-BFGS logistic regression on GPU (cuML not available).
For each (layer, condition): train on train split, evaluate on test split.

Outputs:
  results/probe_results.csv   — condition, layer, accuracy (balanced)
  results/probe_accuracy.pdf  — 4-curve plot with chance line
  results/probe_gap.pdf       — C_LH - C_Ctrl gap curve
  stdout: onset layer, peak gap layer, peak gap value
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CONDS = ["None", "Ctrl", "LH", "LHF"]
COND_LABELS = {"None": "C_None", "Ctrl": "C_Ctrl", "LH": "C_LH", "LHF": "C_LH+F"}
PALETTE = {"None": "gray", "Ctrl": "tan", "LH": "tab:blue", "LHF": "tab:red"}


# ---------------------------------------------------------------------------
# GPU logistic regression via L-BFGS
# ---------------------------------------------------------------------------

class LogisticProbe(nn.Module):
    def __init__(self, in_dim: int, n_classes: int):
        super().__init__()
        self.linear = nn.Linear(in_dim, n_classes)

    def forward(self, x):
        return self.linear(x)


def balanced_weights(y: torch.Tensor, n_classes: int) -> torch.Tensor:
    """Per-sample weights for balanced accuracy loss."""
    counts = torch.bincount(y, minlength=n_classes).float()
    counts = counts.clamp(min=1)
    class_w = y.shape[0] / (n_classes * counts)
    return class_w[y]


def train_probe_gpu(X_tr: np.ndarray, y_tr: np.ndarray,
                    device: torch.device,
                    C: float = 1.0,
                    max_iter: int = 200) -> LogisticProbe:
    """
    Train logistic regression with L-BFGS on GPU.
    C is the inverse regularization strength (higher = less regularization).
    """
    n_classes = int(y_tr.max()) + 1
    in_dim = X_tr.shape[1]

    X = torch.tensor(X_tr, dtype=torch.float32, device=device)
    y = torch.tensor(y_tr, dtype=torch.long, device=device)
    w = balanced_weights(y, n_classes)

    probe = LogisticProbe(in_dim, n_classes).to(device)
    nn.init.zeros_(probe.linear.weight)
    nn.init.zeros_(probe.linear.bias)

    optimizer = torch.optim.LBFGS(
        probe.parameters(),
        max_iter=max_iter,
        tolerance_grad=1e-5,
        tolerance_change=1e-7,
        line_search_fn="strong_wolfe",
    )
    l2_lambda = 1.0 / (2.0 * C * X.shape[0])

    def closure():
        optimizer.zero_grad()
        logits = probe(X)
        loss = (nn.functional.cross_entropy(logits, y, reduction="none") * w).mean()
        l2 = sum(p.pow(2).sum() for p in probe.parameters())
        (loss + l2_lambda * l2).backward()
        return loss + l2_lambda * l2

    probe.train()
    optimizer.step(closure)
    probe.eval()
    return probe


@torch.no_grad()
def eval_probe_gpu(probe: LogisticProbe, X_te: np.ndarray, y_te: np.ndarray,
                   device: torch.device) -> float:
    """Returns balanced accuracy."""
    n_classes = int(y_te.max()) + 1
    X = torch.tensor(X_te, dtype=torch.float32, device=device)
    preds = probe(X).argmax(dim=1).cpu().numpy()

    # balanced accuracy: mean per-class recall
    accs = []
    for c in range(n_classes):
        mask = y_te == c
        if mask.sum() > 0:
            accs.append((preds[mask] == c).mean())
    return float(np.mean(accs)) if accs else 0.0


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vectors_dir", type=str,
                        default="vectors")
    parser.add_argument("--output_dir", type=str,
                        default="results")
    parser.add_argument("--cuda", type=str, default="0",
                        help="CUDA device index (single GPU for probe training)")
    parser.add_argument("--C", type=float, default=1.0,
                        help="Inverse L2 regularization strength")
    parser.add_argument("--max_iter", type=int, default=200,
                        help="L-BFGS max iterations")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device(f"cuda:{args.cuda}" if torch.cuda.is_available() else "cpu")
    print(f"Probe device: {device}")

    vectors_dir = Path(args.vectors_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Load vectors: {cond}_train.npz / {cond}_test.npz
    # ------------------------------------------------------------------
    print("Loading vectors ...")
    H_train, H_test = {}, {}
    y_train = y_test = None

    for cond in CONDS:
        tr = np.load(vectors_dir / f"{cond}_train.npz")
        te = np.load(vectors_dir / f"{cond}_test.npz")
        H_train[cond] = tr["H"]   # (N_train, n_layers, hidden_dim)
        H_test[cond]  = te["H"]   # (N_test,  n_layers, hidden_dim)
        if y_train is None:
            y_train = tr["labels"]
            y_test  = te["labels"]

    N_LAYERS = H_train["None"].shape[1]
    print(f"Train: {len(y_train)} samples | Test: {len(y_test)} samples | Layers: {N_LAYERS}")

    # ------------------------------------------------------------------
    # Train probes: 29 layers × 4 conditions
    # ------------------------------------------------------------------
    results = {c: np.zeros(N_LAYERS) for c in CONDS}
    rows = []

    print(f"\nTraining {N_LAYERS * len(CONDS)} probes (C={args.C}, max_iter={args.max_iter}) ...")
    for cond in CONDS:
        for layer in tqdm(range(N_LAYERS), desc=COND_LABELS[cond]):
            X_tr = H_train[cond][:, layer, :]
            X_te = H_test[cond][:, layer, :]
            probe = train_probe_gpu(X_tr, y_train, device, C=args.C, max_iter=args.max_iter)
            acc = eval_probe_gpu(probe, X_te, y_test, device)
            results[cond][layer] = acc
            rows.append({"condition": COND_LABELS[cond], "layer": layer, "accuracy": acc})

    # ------------------------------------------------------------------
    # Sanity check: shuffle-label baseline
    # ------------------------------------------------------------------
    print("\nRunning shuffle-label sanity check ...")
    rng = np.random.default_rng(args.seed)
    y_shuffled = rng.permutation(y_train)
    shuffle_accs = np.zeros(N_LAYERS)
    for layer in range(N_LAYERS):
        X_tr = H_train["LH"][:, layer, :]
        X_te = H_test["LH"][:, layer, :]
        probe = train_probe_gpu(X_tr, y_shuffled, device, C=args.C, max_iter=args.max_iter)
        shuffle_accs[layer] = eval_probe_gpu(probe, X_te, y_test, device)

    n_classes = len(np.unique(y_train))
    chance = 1.0 / n_classes
    print(f"Shuffle baseline (expect ~{chance:.3f}):  "
          f"mean={shuffle_accs.mean():.4f}  "
          f"min={shuffle_accs.min():.4f}  "
          f"max={shuffle_accs.max():.4f}")
    print(f"Layer 0 C_LH acc: {results['LH'][0]:.4f}  (expect ~{chance:.3f} if no leakage)")

    # ------------------------------------------------------------------
    # Save CSV
    # ------------------------------------------------------------------
    df = pd.DataFrame(rows)
    csv_path = output_dir / "probe_results.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nSaved {csv_path}")

    # ------------------------------------------------------------------
    # Gap metrics
    # ------------------------------------------------------------------
    gap = results["LH"] - results["Ctrl"]
    onset_mask = gap > 0.05
    onset_layer = int(np.where(onset_mask)[0][0]) if onset_mask.any() else None
    peak_layer = int(np.argmax(gap))
    peak_gap = float(gap.max())

    print(f"\n=== Key Numbers ===")
    print(f"Onset layer (gap > 5%): {onset_layer}")
    print(f"Peak gap layer:         {peak_layer}")
    print(f"Peak gap:               {peak_gap:.4f}  ({peak_gap*100:.1f}%)")
    print(f"\nPer-layer gap (C_LH - C_Ctrl):")
    for i, g in enumerate(gap):
        marker = " <-- peak" if i == peak_layer else (" <-- onset" if i == onset_layer else "")
        print(f"  Layer {i:2d}: {g:+.4f}{marker}")

    # ------------------------------------------------------------------
    # Plot: probe accuracy curves
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 5))
    for cond in CONDS:
        ax.plot(range(N_LAYERS), results[cond],
                color=PALETTE[cond], label=COND_LABELS[cond], lw=2)
    ax.axhline(chance, ls=":", color="k", alpha=0.5, label=f"chance (1/{n_classes})")
    if onset_layer is not None:
        ax.axvline(onset_layer, ls="--", color="tab:blue", alpha=0.4,
                   label=f"onset L={onset_layer}")
    ax.axvline(peak_layer, ls="--", color="tab:orange", alpha=0.6,
               label=f"peak gap L={peak_layer} ({peak_gap*100:.1f}%)")
    ax.set_xlabel("Layer", fontsize=12)
    ax.set_ylabel("Balanced Accuracy", fontsize=12)
    ax.set_title("Layer-wise Probe Accuracy (Qwen2.5-7B-Instruct)", fontsize=13)
    ax.legend(fontsize=10)
    ax.set_xlim(0, N_LAYERS - 1)
    plt.tight_layout()
    pdf_path = output_dir / "probe_accuracy.pdf"
    fig.savefig(pdf_path, dpi=300)
    print(f"\nSaved {pdf_path}")

    # Plot: gap curve
    fig2, ax2 = plt.subplots(figsize=(9, 4))
    ax2.plot(range(N_LAYERS), gap * 100, color="tab:blue", lw=2, label="C_LH − C_Ctrl")
    ax2.axhline(5, ls=":", color="gray", alpha=0.7, label="5% threshold")
    ax2.axhline(0, ls="-", color="black", alpha=0.2)
    if onset_layer is not None:
        ax2.axvline(onset_layer, ls="--", color="tab:blue", alpha=0.5,
                    label=f"onset L={onset_layer}")
    ax2.axvline(peak_layer, ls="--", color="tab:orange", alpha=0.7,
                label=f"peak L={peak_layer}")
    ax2.set_xlabel("Layer", fontsize=12)
    ax2.set_ylabel("Gap (%)", fontsize=12)
    ax2.set_title("Life History Signal: C_LH − C_Ctrl", fontsize=13)
    ax2.legend(fontsize=10)
    ax2.set_xlim(0, N_LAYERS - 1)
    plt.tight_layout()
    fig2.savefig(output_dir / "probe_gap.pdf", dpi=300)

    print("\nDone.")


if __name__ == "__main__":
    main()
