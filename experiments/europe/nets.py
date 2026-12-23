import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


def get_device() -> torch.device:
    return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")


class ResBlock(nn.Module):
    def __init__(self, d: int, dropout: float = 0.15):
        super().__init__()
        self.block = nn.Sequential(
            nn.BatchNorm1d(d),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d, d),
            nn.BatchNorm1d(d),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d, d),
        )

    def forward(self, x):
        return x + self.block(x)


class TabMLP(nn.Module):
    def __init__(self, d_in: int, d_hid: int = 192, dropout: float = 0.15):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d_hid),
            nn.BatchNorm1d(d_hid),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_hid, d_hid),
            nn.BatchNorm1d(d_hid),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_hid, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class TabResNet(nn.Module):
    def __init__(self, d_in: int, d_hid: int = 192, n_blocks: int = 2, dropout: float = 0.15):
        super().__init__()
        self.inp = nn.Linear(d_in, d_hid)
        self.blocks = nn.Sequential(*[ResBlock(d_hid, dropout) for _ in range(n_blocks)])
        self.out = nn.Sequential(nn.BatchNorm1d(d_hid), nn.SiLU(), nn.Linear(d_hid, 1))

    def forward(self, x):
        return self.out(self.blocks(self.inp(x))).squeeze(-1)


class QuadHeadFloodNet(nn.Module):
    def __init__(self, d_in: int, d_hid: int = 192, n_blocks: int = 3, dropout: float = 0.15):
        super().__init__()
        self.inp = nn.Linear(d_in, d_hid)
        self.blocks = nn.Sequential(*[ResBlock(d_hid, dropout) for _ in range(n_blocks)])
        self.norm = nn.Sequential(nn.BatchNorm1d(d_hid), nn.SiLU())
        self.head_occ = nn.Sequential(nn.Linear(d_hid, 64), nn.SiLU(), nn.Linear(64, 1))
        self.head_frec = nn.Sequential(nn.Linear(d_hid, 64), nn.SiLU(), nn.Linear(64, 1))
        self.head_acum = nn.Sequential(nn.Linear(d_hid, 64), nn.SiLU(), nn.Linear(64, 1))
        self.head_dep = nn.Sequential(nn.Linear(d_hid, 64), nn.SiLU(), nn.Linear(64, 1))

    def forward(self, x):
        h = self.norm(self.blocks(self.inp(x)))
        return (
            self.head_occ(h).squeeze(-1),
            self.head_frec(h).squeeze(-1),
            self.head_acum(h).squeeze(-1),
            self.head_dep(h).squeeze(-1),
        )


def train_single(model_cls, X_tr, y_tr, X_pred, is_clf: bool, epochs=16, bs=2048, lr=2e-3, seed=17):
    torch.manual_seed(seed)
    dev = get_device()
    model = model_cls(X_tr.shape[1]).to(dev)
    ds = TensorDataset(
        torch.from_numpy(X_tr.astype(np.float32)), torch.from_numpy(y_tr.astype(np.float32))
    )
    dl = DataLoader(ds, batch_size=bs, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.BCEWithLogitsLoss() if is_clf else nn.MSELoss()
    model.train()
    for _ in range(epochs):
        for xb, yb in dl:
            xb, yb = xb.to(dev), yb.to(dev)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
        sched.step()
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X_pred), 16384):
            xb = torch.from_numpy(X_pred[i : i + 16384].astype(np.float32)).to(dev)
            o = model(xb)
            if is_clf:
                o = torch.sigmoid(o)
            preds.append(o.cpu().numpy())
    return np.concatenate(preds)


def train_quad_head(
    X_tr, y_bin, y_fr, y_ac, y_dw, X_pred, epochs=20, bs=2048, lr=2e-3, seed=17, coefficient=2.0
):
    torch.manual_seed(seed)
    dev = get_device()
    model = QuadHeadFloodNet(X_tr.shape[1]).to(dev)
    ds = TensorDataset(
        torch.from_numpy(X_tr.astype(np.float32)),
        torch.from_numpy(y_bin.astype(np.float32)),
        torch.from_numpy(y_fr.astype(np.float32)),
        torch.from_numpy(y_ac.astype(np.float32)),
        torch.from_numpy(y_dw.astype(np.float32)),
    )
    dl = DataLoader(ds, batch_size=bs, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    bce = nn.BCEWithLogitsLoss()
    model.train()
    for _ in range(epochs):
        for xb, yb, yf, ya, yd in dl:
            xb, yb, yf, ya, yd = xb.to(dev), yb.to(dev), yf.to(dev), ya.to(dev), yd.to(dev)
            opt.zero_grad(set_to_none=True)
            lo, lf, la, ld = model(xb)
            l_occ = bce(lo, yb)
            m = yb > 0.5
            if m.any():
                l_frec = torch.mean((lf[m] - yf[m]) ** 2)
                l_acum = torch.mean((la[m] - ya[m]) ** 2)
                l_dep = torch.mean((ld[m] - yd[m]) ** 2)
            else:
                z = torch.tensor(0.0, device=dev)
                l_frec = l_acum = l_dep = z
            loss = l_occ + 0.5 * l_frec + 0.3 * l_acum + coefficient * l_dep
            loss.backward()
            opt.step()
        sched.step()
    model.eval()
    po, pf, pa, pd_ = [], [], [], []
    with torch.no_grad():
        for i in range(0, len(X_pred), 16384):
            xb = torch.from_numpy(X_pred[i : i + 16384].astype(np.float32)).to(dev)
            lo, lf, la, ld = model(xb)
            po.append(torch.sigmoid(lo).cpu().numpy())
            pf.append(lf.cpu().numpy())
            pa.append(la.cpu().numpy())
            pd_.append(ld.cpu().numpy())
    return np.concatenate(po), np.concatenate(pf), np.concatenate(pa), np.concatenate(pd_)
