"""Modelos do surrogate (Fase 3): MLP sobre curva comprimida por PCA e GRU ciclo a ciclo,
com ensemble para a incerteza."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from degrada.surrogate.generator import spaces


def encode_inputs(X: np.ndarray, mode: str = "cycle") -> np.ndarray:
    """Normaliza as entradas para [0, 1] (log10 nos parâmetros de degradação).

    ``mode``: "cycle" (uso genérico) ou "severson" (protocolo de carga rápida do Severson).
    """
    usage, degr = spaces(mode)
    ranges = {**usage, **degr}
    out = np.empty_like(X, dtype=np.float32)
    for i, k in enumerate(ranges):
        r = ranges[k]
        if r.log:
            out[:, i] = (np.log10(X[:, i]) - np.log10(r.lo)) / (np.log10(r.hi) - np.log10(r.lo))
        else:
            out[:, i] = (X[:, i] - r.lo) / (r.hi - r.lo)
    return out


class PCA:
    def __init__(self, k: int = 8):
        self.k = k

    def fit(self, Y):
        self.mean = Y.mean(0)
        _, s, vt = np.linalg.svd(Y - self.mean, full_matrices=False)
        self.comp = vt[: self.k]
        self.explained = (s[: self.k] ** 2).sum() / (s ** 2).sum()
        return self

    def transform(self, Y):
        return (Y - self.mean) @ self.comp.T

    def inverse(self, Z):
        return Z @ self.comp + self.mean


class MLP(nn.Module):
    def __init__(self, n_in, n_out, width=128, depth=3):
        super().__init__()
        layers, d = [], n_in
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.SiLU()]
            d = width
        layers.append(nn.Linear(d, n_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class CurveGRU(nn.Module):
    """Avança o estado da bateria ciclo a ciclo. A cada passo recebe as condições daquele ciclo
    (podem mudar no meio do caminho) e devolve a perda de SOH do ciclo (sempre >= 0)."""

    def __init__(self, n_in, hidden=64):
        super().__init__()
        self.gru = nn.GRU(n_in + 1, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden, 32), nn.SiLU(), nn.Linear(32, 1))
        self.scale = 1e-3

    def forward(self, x_seq):  # x_seq: (B, T, n_in)
        B, T, _ = x_seq.shape
        soh = torch.ones(B, 1, device=x_seq.device)
        h = None
        out = []
        for t in range(T):
            inp = torch.cat([x_seq[:, t], soh], dim=1).unsqueeze(1)
            o, h = self.gru(inp, h)
            dsoh = nn.functional.softplus(self.head(o[:, 0])) * self.scale
            soh = soh - dsoh
            out.append(soh)
        return torch.cat(out, dim=1)


def _train(model, xb, yb, epochs, lr, weight_decay=1e-5, batch=64, seed=0, verbose=False):
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    n = len(xb)
    for ep in range(epochs):
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            loss = nn.functional.mse_loss(model(xb[idx]), yb[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        sched.step()
        if verbose and ep % max(epochs // 5, 1) == 0:
            print(ep, tot / n)
    return model


class _Banded:
    """Faixa conformal (split): ``k * (dp do ensemble + folga)``, com ``k`` tirado de
    simulações que as redes não viram no treino. Sem calibrar, usa 1,96 dp."""

    k_band: float = 1.96
    sd_floor: float = 0.0

    def calibrate(self, X, Y, alpha: float = 0.05, sd_floor: float = 1e-3):
        mu, sd = self.predict(X)
        step = getattr(self, "stride", 1)
        Yc = Y[:, step - 1::step] if step > 1 else Y
        s = (np.abs(Yc - mu) / (sd + sd_floor + 1e-12)).ravel()
        q = min(1.0, np.ceil((len(s) + 1) * (1 - alpha)) / len(s))
        self.k_band, self.sd_floor, self.alpha = float(np.quantile(s, q)), sd_floor, alpha
        return self

    def predict_band(self, X):
        """Média, limite inferior e superior da faixa."""
        mu, sd = self.predict(X)
        w = self.k_band * (sd + self.sd_floor)
        return mu, mu - w, mu + w


class PCAMLPEnsemble(_Banded):
    """Entradas -> coeficientes PCA da curva de SOH; 5 redes com sementes diferentes."""

    def __init__(self, n_members=5, k=8, width=128, depth=3, epochs=800, lr=2e-3,
                 mode: str = "cycle"):
        self.n_members, self.k, self.width, self.depth = n_members, k, width, depth
        self.epochs, self.lr, self.mode = epochs, lr, mode

    def fit(self, X, Y):
        self.pca = PCA(self.k).fit(Y)
        Z = self.pca.transform(Y)
        self.zmu, self.zsd = Z.mean(0), Z.std(0) + 1e-12
        xb = torch.tensor(encode_inputs(X, self.mode))
        yb = torch.tensor(((Z - self.zmu) / self.zsd).astype(np.float32))
        self.members = []
        for s in range(self.n_members):
            torch.manual_seed(s)
            m = MLP(xb.shape[1], self.k, self.width, self.depth)
            self.members.append(_train(m, xb, yb, self.epochs, self.lr, seed=s).eval())
        return self

    @torch.no_grad()
    def predict_members(self, X) -> np.ndarray:
        xb = torch.tensor(encode_inputs(X, getattr(self, "mode", "cycle")))
        outs = [m(xb).numpy() * self.zsd + self.zmu for m in self.members]
        return np.stack([self.pca.inverse(z) for z in outs])  # (M, N, T)

    def predict(self, X):
        p = self.predict_members(X)
        return p.mean(0), p.std(0)


class GRUEnsemble(_Banded):
    def __init__(self, n_members=5, hidden=64, epochs=150, lr=3e-3, stride=5,
                 mode: str = "cycle"):
        self.n_members, self.hidden, self.epochs, self.lr = n_members, hidden, epochs, lr
        self.mode = mode
        self.stride = stride  # um passo do GRU = ``stride`` ciclos

    def _seq(self, X, T):
        x = encode_inputs(X, getattr(self, "mode", "cycle"))
        return torch.tensor(np.repeat(x[:, None, :], T, axis=1))

    def fit(self, X, Y):
        Ys = Y[:, self.stride - 1::self.stride]
        self.T = Ys.shape[1]
        xb, yb = self._seq(X, self.T), torch.tensor(Ys.astype(np.float32))
        self.members = []
        for s in range(self.n_members):
            torch.manual_seed(s)
            m = CurveGRU(xb.shape[2], self.hidden)
            self.members.append(_train(m, xb, yb, self.epochs, self.lr, seed=s, batch=32).eval())
        return self

    @torch.no_grad()
    def predict_members(self, X, x_seq=None) -> np.ndarray:
        xb = self._seq(X, self.T) if x_seq is None else torch.tensor(x_seq, dtype=torch.float32)
        return np.stack([m(xb).numpy() for m in self.members])

    def predict(self, X):
        p = self.predict_members(X)
        return p.mean(0), p.std(0)


class SurrogateBundle:
    """O que a API carrega: o modelo treinado, os parâmetros calibrados e metadados."""

    def __init__(self, model, calibrated: dict, meta: dict):
        self.model, self.calibrated, self.meta = model, calibrated, meta
