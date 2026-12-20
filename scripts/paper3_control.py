"""Paper 3, amendment 11: the test in a third setting, a generated control world (docs/PAPER3_PLAN.md).

  python scripts/paper3_control.py --out <folder> --shape stiction --strength 1.0 --seed 101 [--versions ...]

240 carts on a track, 300 steps of 0.1 s. A hidden wind pushes each cart; an operator pushes harder into a headwind,
so in the history big pushes go with little movement. The models see each step's position change (from a noisy
position sensor) and push; some versions also get the measured velocity (the state). Fit on steps 1 to 280, forecast
the position change over steps 281 to 288 under the operator's own pushes and five held-out push plans, scored
against the known change under the same wind and noise. Writes <out>/ctrl_<shape>_s<strength>_<seed>_<version>.json.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

CARTS, STEPS, ORIGIN, HORIZON, DT = 240, 300, 280, 8, 0.1
RHO, WIND, POS_NOISE, VEL_NOISE, PROC_NOISE = 0.95, 0.5, 0.005, 0.05, 0.2
PLANS = ["push_80", "push_100", "steady_30", "light_15", "no_push"]
CAP = np.log(20.0)
LAGS = 3

WM_GRID = [f"wm_d{d}_s{s}_h{h}" for d in (16, 32, 64) for s in (500, 2000) for h in (13, 26)]
LGB_GRID = [f"lgb_l{l}_r{r}_m{m}" for l in (7, 31, 127) for r in (100, 500) for m in (20, 100)]
GRID = WM_GRID + LGB_GRID + ["linear"]
VARIANTS = ["wm_jepa", "wm_latent", "wm_latent7", "wm_state", "wm_rule", "lgb_state", "lgb_rule", "linear_state",
            "linear_rule"]
RULES = ["wm_rule", "lgb_rule", "linear_rule"]
BASE_WM = "wm_d32_s2000_h26"
BASE_LGB = "lgb_l31_r500_m20"


def actuator(a: np.ndarray, shape: str) -> np.ndarray:
    if shape == "linear":
        return 2.0 * a
    return np.where(a < 0.1, 0.0, 1.2 * np.minimum((a - 0.1) / 0.5, 1.0))


class World:
    """Carts, wind, operator and physics. The truth for any push plan uses the same wind and noise draws."""

    def __init__(self, shape: str, strength: float, seed: int):
        rng = np.random.default_rng(seed)
        self.shape = shape
        w = np.zeros((CARTS, STEPS))
        w[:, 0] = rng.normal(size=CARTS)
        for t in range(1, STEPS):
            w[:, t] = RHO * w[:, t - 1] + np.sqrt(1 - RHO ** 2) * rng.normal(size=CARTS)
        self.wind = w
        head = -w
        give = rng.random((CARTS, STEPS)) < 1 / (1 + np.exp(-(-1.0 + strength * head)))
        size = 0.1 + 0.5 / (1 + np.exp(-(strength * head + rng.normal(0, 0.5, (CARTS, STEPS)))))
        self.push = np.where(give, size, 0.0)
        self.proc = rng.normal(0, PROC_NOISE, (CARTS, STEPS))
        self.pos_noise = rng.normal(0, POS_NOISE, (CARTS, STEPS + 1))
        self.vel_noise = rng.normal(0, VEL_NOISE, (CARTS, STEPS))
        self.v = self.velocity(self.push)
        x = np.concatenate([np.zeros((CARTS, 1)), np.cumsum(DT * self.v, axis=1)], axis=1) + self.pos_noise
        self.dx = np.diff(x, axis=1)  # observed position change per step (sensor noise)
        self.vmeas = self.v + self.vel_noise  # the recorded velocity (the state)

    def velocity(self, push: np.ndarray, start: int = 0, v0: np.ndarray | None = None) -> np.ndarray:
        v = np.zeros((CARTS, STEPS))
        prev = np.zeros(CARTS) if v0 is None else v0
        if start:
            v[:, :start] = self.v[:, :start]
            prev = self.v[:, start - 1]
        g = actuator(push, self.shape)
        for t in range(start, STEPS):
            drag = 0.6 * prev if self.shape == "linear" else 0.3 * prev * np.abs(prev)
            prev = prev + DT * (g[:, t] - drag + WIND * self.wind[:, t] + self.proc[:, t])
            v[:, t] = prev
        return v

    def true_change(self, push: np.ndarray) -> np.ndarray:
        """Expected position change per step over the forecast window (same wind and noise, no sensor noise)."""
        v = self.velocity(push, start=ORIGIN)
        return DT * v[:, ORIGIN:ORIGIN + HORIZON]

    def plan(self, kind: str) -> np.ndarray:
        p = self.push.copy()
        win = slice(ORIGIN, ORIGIN + HORIZON)
        test = p[:, win]
        if kind in ("push_80", "push_100"):
            test = np.where(test > 0, 0.8 if kind == "push_80" else 1.0, 0.0)
        elif kind == "steady_30":
            test = np.full_like(test, 0.3)
        elif kind == "no_push":
            test = np.zeros_like(test)
        elif kind == "light_15":  # every planned push set to 0.15, lighter than most given
            test = np.where(test > 0, 0.15, 0.0)
        p[:, win] = test
        return p


# ----------------------------------------------------------------------------------------------- one-step models
def features(dx, push, vel, t, use_state):
    """Features for predicting step t from information up to t-1 and the push at t."""
    cols = [push[:, t]] + [dx[:, t - k] for k in range(1, LAGS + 1)] + [push[:, t - k] for k in range(1, LAGS + 1)]
    if use_state:
        cols.append(vel[:, t - 1])
    return np.stack(cols, axis=1)


class OneStep:
    """LightGBM or a linear regression on one step, rolled forward over the window. With the state it predicts the
    next velocity and turns it into a position change (x' = x + 0.1 v'); without, it predicts the position change."""

    def __init__(self, kind, use_state=False, rule=False, leaves=31, rounds=500, min_leaf=20, seed=0):
        self.kind, self.use_state, self.rule = kind, use_state, rule
        self.leaves, self.rounds, self.min_leaf, self.seed = leaves, rounds, min_leaf, seed

    def fit(self, w: World):
        X, y = [], []
        for t in range(LAGS + 1, ORIGIN):
            X.append(features(w.dx, w.push, w.vmeas, t, self.use_state))
            y.append(w.vmeas[:, t] if self.use_state else w.dx[:, t])
        X, y = np.concatenate(X), np.concatenate(y)
        if self.kind == "lgb":
            import lightgbm as lgb
            mono = [1 if self.rule else 0] + [0] * (X.shape[1] - 1)
            self.m = lgb.LGBMRegressor(num_leaves=self.leaves, n_estimators=self.rounds, min_child_samples=self.min_leaf,
                                       learning_rate=0.05, monotone_constraints=mono, random_state=self.seed,
                                       n_jobs=1, verbose=-1).fit(X, y)
        else:
            from scipy.optimize import lsq_linear
            A = np.column_stack([X, np.ones(len(X))])
            lo = np.full(A.shape[1], -np.inf)
            if self.rule:
                lo[0] = 0.0
            self.coef = lsq_linear(A, y, bounds=(lo, np.inf)).x
        return self

    def _pred(self, X):
        if self.kind == "lgb":
            return self.m.predict(X)
        return np.column_stack([X, np.ones(len(X))]) @ self.coef

    def predict(self, w: World, push: np.ndarray) -> np.ndarray:
        dx, vel = w.dx.copy(), w.vmeas.copy()
        out = np.zeros((CARTS, HORIZON))
        for j, t in enumerate(range(ORIGIN, ORIGIN + HORIZON)):
            y = self._pred(features(dx, push, vel, t, self.use_state))
            if self.use_state:
                vel[:, t] = y
                dx[:, t] = DT * y
            else:
                dx[:, t] = y
            out[:, j] = dx[:, t]
        return out


# --------------------------------------------------------------------------------------------------- world model
class WorldModel:
    """Encoder GRU over the last h steps, GRU cell rolled forward under the planned pushes, readout per step.

    rule: the cell no longer sees the push; the push enters the change in velocity only through a monotone term,
    drag only opposes motion, and the position change is 0.1 x velocity, starting from the measured velocity."""

    def __init__(self, d=32, steps=2000, hist=26, use_state=False, rule=False, jepa=0, latent=0.0, latent_k=1,
                 seed=0):
        self.d, self.steps, self.hist, self.use_state, self.rule = d, steps, hist, use_state or rule, rule
        self.jepa, self.latent, self.latent_k, self.seed = jepa, latent, latent_k, seed

    def _build(self):
        import torch
        from torch import nn
        torch.manual_seed(self.seed)
        n_in = 3 if self.use_state else 2
        d = self.d
        self.enc = nn.GRU(n_in, d, batch_first=True)
        self.cell = nn.GRUCell(1, d)  # with the rule it is fed zeros, so the push cannot enter through it
        self.read = nn.Linear(d, 1)
        self.pred = nn.Sequential(nn.Linear(d + HORIZON, d), nn.ReLU(), nn.Linear(d, d))  # JEPA predictor
        mods = [self.enc, self.cell, self.read, self.pred]
        if self.rule:
            k = 8
            self.g_a = nn.Parameter(torch.zeros(k))       # slopes on push (made non-negative)
            self.g_b = nn.Parameter(torch.randn(k) * 0.1)
            self.g_h = nn.Parameter(torch.zeros(k))       # heights (made non-negative)
            self.g_v = nn.Linear(1, k)                    # velocity shifts the curve, not its direction
            self.drag = nn.Parameter(torch.zeros(2))      # linear and quadratic drag (non-negative)
            mods.append(self.g_v)
            self.extra = [self.g_a, self.g_b, self.g_h, self.drag]
        else:
            self.extra = []
        self.mods = nn.ModuleList(mods)

    def _inputs(self, w, t0, idx):
        sl = slice(t0 - self.hist, t0)
        cols = [w.dx[idx, sl] / self.sx, w.push[idx, sl]]
        if self.use_state:
            cols.append(w.vmeas[idx, sl] / self.sv)
        return np.stack(cols, axis=-1)

    def _roll(self, h, push, v0):
        import torch
        from torch.nn.functional import softplus
        outs, lat = [], []
        v = v0
        for j in range(HORIZON):
            a = push[:, j:j + 1]
            if self.rule:
                h = self.cell(torch.zeros_like(a), h)
                gain = (softplus(self.g_h) * torch.sigmoid(softplus(self.g_a) * 10 * a + self.g_b
                                                           + self.g_v(v * self.sv))).sum(1, keepdim=True)
                vr = v * self.sv
                drag = softplus(self.drag[0]) * vr + softplus(self.drag[1]) * vr * vr.abs()
                vr = vr + DT * (gain - drag + self.read(h))
                v = vr / self.sv
                outs.append(DT * vr / self.sx)
            else:
                h = self.cell(a, h)
                outs.append(self.read(h))
            lat.append(h)
        return torch.cat(outs, 1), lat

    def _encode(self, x):
        import torch
        _, h = self.enc(torch.as_tensor(x, dtype=torch.float32))
        return h[0]

    def fit(self, w: World):
        import copy

        import torch
        torch.set_num_threads(1)
        rng = np.random.default_rng(self.seed)
        self.sx = float(w.dx[:, :ORIGIN].std())
        self.sv = float(w.vmeas[:, :ORIGIN].std())
        self._build()
        opt = torch.optim.Adam(list(self.mods.parameters()) + self.extra, lr=3e-3)
        lo, hi = self.hist + 1, ORIGIN - HORIZON - max(self.latent_k, 1)

        def batch(n=128):
            idx = rng.integers(0, CARTS, n)
            t0 = rng.integers(lo, hi + 1, n)
            x = np.stack([self._inputs(w, t, np.array([i]))[0] for t, i in zip(t0, idx)])
            a = np.stack([w.push[i, t:t + HORIZON] for t, i in zip(t0, idx)])
            y = np.stack([w.dx[i, t:t + HORIZON] for t, i in zip(t0, idx)]) / self.sx
            v0 = np.array([w.vmeas[i, t - 1] for t, i in zip(t0, idx)]) / self.sv
            return idx, t0, (torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(a, dtype=torch.float32),
                             torch.as_tensor(y, dtype=torch.float32), torch.as_tensor(v0[:, None], dtype=torch.float32))

        if self.jepa:  # predict the latent of the window eight steps on, from a slowly moving copy of the encoder
            target = copy.deepcopy(self.enc)
            for p in target.parameters():
                p.requires_grad_(False)
            for _ in range(self.jepa):
                idx, t0, (x, a, _, _) = batch()
                x2 = torch.as_tensor(np.stack([self._inputs(w, t + HORIZON, np.array([i]))[0]
                                               for t, i in zip(t0, idx)]), dtype=torch.float32)
                z = self._encode(x)
                with torch.no_grad():
                    zt = target(x2)[1][0]
                loss = ((self.pred(torch.cat([z, a], 1)) - zt) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                with torch.no_grad():
                    for p, q in zip(target.parameters(), self.enc.parameters()):
                        p.mul_(0.99).add_(0.01 * q)
        for _ in range(self.steps):
            idx, t0, (x, a, y, v0) = batch()
            h = self._encode(x)
            out, lat = self._roll(h, a, v0)
            loss = ((out - y) ** 2).mean()
            if self.latent:  # the rolled state after k steps should match the encoder's reading of the true window
                k = self.latent_k
                xk = torch.as_tensor(np.stack([self._inputs(w, t + k, np.array([i]))[0]
                                               for t, i in zip(t0, idx)]), dtype=torch.float32)
                with torch.no_grad():
                    zk = self._encode(xk)
                loss = loss + self.latent * ((lat[k - 1] - zk) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        return self

    def predict(self, w: World, push: np.ndarray) -> np.ndarray:
        import torch
        idx = np.arange(CARTS)
        with torch.no_grad():
            x = self._inputs(w, ORIGIN, idx)
            a = torch.as_tensor(push[:, ORIGIN:ORIGIN + HORIZON], dtype=torch.float32)
            v0 = torch.as_tensor(w.vmeas[:, ORIGIN - 1:ORIGIN] / self.sv, dtype=torch.float32)
            out, _ = self._roll(self._encode(x), a, v0)
        return out.numpy() * self.sx


def build(name: str, seed: int):
    if name.startswith("wm_d"):
        d, s, h = (int(p[1:]) for p in name.split("_")[1:])
        return WorldModel(d=d, steps=s, hist=h, seed=seed)
    if name.startswith("lgb_l"):
        l, r, m = (int(p[1:]) for p in name.split("_")[1:])
        return OneStep("lgb", leaves=l, rounds=r, min_leaf=m, seed=seed)
    base = {"d": 32, "steps": 2000, "hist": 26, "seed": seed}
    return {
        "linear": lambda: OneStep("linear"),
        "wm_jepa": lambda: WorldModel(**base, jepa=500),
        "wm_latent": lambda: WorldModel(**base, latent=0.1, latent_k=1),
        "wm_latent7": lambda: WorldModel(**base, latent=0.1, latent_k=7),
        "wm_state": lambda: WorldModel(**base, use_state=True),
        "wm_rule": lambda: WorldModel(**base, use_state=True, rule=True),
        "lgb_state": lambda: OneStep("lgb", use_state=True, seed=seed),
        "lgb_rule": lambda: OneStep("lgb", use_state=True, rule=True, seed=seed),
        "linear_state": lambda: OneStep("linear", use_state=True),
        "linear_rule": lambda: OneStep("linear", use_state=True, rule=True),
    }[name]()


def score(w: World, model) -> dict:
    obs = model.predict(w, w.push)
    truth_obs = w.true_change(w.push)
    actual = w.dx[:, ORIGIN:ORIGIN + HORIZON]
    naive = np.sqrt(np.mean(np.diff(w.dx[:, :ORIGIN], axis=1) ** 2))
    rec = {"rmsse": float(np.sqrt(np.mean((obs - actual) ** 2)) / naive),
           "rmse_expected": float(np.sqrt(np.mean((obs - truth_obs) ** 2)) / naive)}
    errs = []
    for k in PLANS:
        p = w.plan(k)
        dp = float((model.predict(w, p) - obs).sum())
        dt = float((w.true_change(p) - truth_obs).sum())
        ratio = dp / dt if abs(dt) > 1e-9 else float("nan")
        err = CAP if not np.isfinite(ratio) or ratio <= 0 else min(abs(np.log(ratio)), CAP)
        rec[f"ratio_{k}"], rec[f"err_{k}"] = ratio, float(err)
        errs.append(err)
    rec["err_mean"] = float(np.mean(errs))
    return rec


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--shape", choices=["linear", "stiction"], required=True)
    p.add_argument("--strength", type=float, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--versions", nargs="*")
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    w = World(a.shape, a.strength, a.seed)
    for name in a.versions or GRID + VARIANTS:
        f = out / f"ctrl_{a.shape}_s{a.strength}_{a.seed}_{name}.json"
        if f.exists():
            continue
        t0 = time.time()
        model = build(name, a.seed).fit(w)
        rec = {"shape": a.shape, "strength": a.strength, "seed": a.seed, "version": name, **score(w, model),
               "seconds": round(time.time() - t0, 1)}
        f.write_text(json.dumps(rec))
        print(name, round(rec["rmsse"], 3), round(rec["err_mean"], 3), rec["seconds"], flush=True)


if __name__ == "__main__":
    main()
