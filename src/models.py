"""PyTorch MLP and its training loop."""
import copy, random, time
import numpy as np
import torch
from torch import nn
from sklearn.metrics import average_precision_score


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


class ResidualBottleneck(nn.Module):
    """x + f(x), f: LayerNorm -> narrow layer -> GELU -> Dropout -> wide layer."""
    def __init__(self, width, bottleneck, dropout):
        super().__init__()
        self.body = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, bottleneck), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(bottleneck, width), nn.Dropout(dropout))

    def forward(self, x):
        return x + self.body(x)


class FlowMLP(nn.Module):
    def __init__(self, n_features, width=192, bottleneck=96, blocks=2, dropout=0.15):
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(n_features, width), nn.LayerNorm(width), nn.GELU(), nn.Dropout(dropout))
        self.blocks = nn.Sequential(*[ResidualBottleneck(width, bottleneck, dropout) for _ in range(blocks)])
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, x):
        return self.head(self.blocks(self.stem(x))).squeeze(-1)


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=0.75):
        super().__init__(); self.gamma, self.alpha = gamma, alpha

    def forward(self, logit, y):
        bce = nn.functional.binary_cross_entropy_with_logits(logit, y, reduction="none")
        p_t = torch.exp(-bce)
        a_t = self.alpha * y + (1 - self.alpha) * (1 - y)
        return (a_t * (1 - p_t) ** self.gamma * bce).mean()


@torch.no_grad()
def predict_mlp(model, X, batch=65536):
    model.eval()
    X = torch.as_tensor(X)
    return torch.cat([torch.sigmoid(model(X[i:i + batch])) for i in range(0, len(X), batch)]).numpy()


def train_mlp(Xtr, ytr, Xva, yva, seed=42, lr=1e-3, weight_decay=1e-2, loss="weighted_bce",
              batch=2048, max_epochs=30, patience=5, verbose=False, **arch):
    """AdamW + cosine schedule; early stopping on validation PR-AUC, best checkpoint restored."""
    set_seed(seed)
    Xt, yt = torch.as_tensor(Xtr), torch.as_tensor(ytr, dtype=torch.float32)
    model = FlowMLP(Xtr.shape[1], **arch)
    pos_weight = torch.tensor(float((ytr == 0).sum() / (ytr == 1).sum()))
    crit = {"weighted_bce": nn.BCEWithLogitsLoss(pos_weight=pos_weight),
            "plain_bce": nn.BCEWithLogitsLoss(), "focal": FocalLoss()}[loss]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=lr * .01)
    best, best_state, bad, hist = -1.0, None, 0, []
    yv = torch.as_tensor(yva, dtype=torch.float32)
    t0 = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        model.train(); total = 0.0
        perm = torch.randperm(len(Xt))          # shuffles batches inside Train only
        for i in range(0, len(Xt) - batch + 1, batch):
            idx = perm[i:i + batch]
            opt.zero_grad(set_to_none=True)
            l = crit(model(Xt[idx]), yt[idx])
            l.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); total += l.item()
        p = predict_mlp(model, Xva)
        ap = average_precision_score(yva, p)
        logit = torch.logit(torch.as_tensor(p), eps=1e-7)
        hist.append({"epoch": epoch, "train_loss": total / (len(Xt) // batch),
                     "val_loss": crit(logit, yv).item(), "val_pr_auc": ap, "lr": opt.param_groups[0]["lr"]})
        sched.step()
        if verbose:
            print(hist[-1])
        if ap > best + 1e-5:
            best, best_state, bad = ap, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, {"history": hist, "best_val_pr_auc": best, "train_s": time.perf_counter() - t0,
                   "best_epoch": int(np.argmax([h["val_pr_auc"] for h in hist])) + 1}


def n_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
