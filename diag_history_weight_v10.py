"""
diag_history_weight_v10.py -- history 길이 T_p와 최근 강조 가중치가 2차 외삽(ManifoldPoly2) 예측에 주는 영향 (학습 없음)
  v10 κ = 1 test. 공정 비교를 위해 모든 조건이 같은 예측 시점·같은 잡음을 쓰도록 T_p = 40 윈도우를 만들고,
  짧은 history는 그중 최근 T_p개만 사용 (인과적 정규화·잡음은 같은 윈도우 그대로).
  Doppler 잔차 회전 제거는 선형 위상이라 2차 외삽(1차 항 포함)의 오차에 영향 없음.
  가중치: 관측 시각 o = −(T_p−1)…0에 w(o) = exp(o / τ)  (τ = ∞: 균등 = 현재 방식, 작을수록 최근 강조)
          위상 2차·진폭 1차 최소제곱 모두 같은 가중치. 빔 방향은 사용한 T_p개 관측으로 추정.
  출력: runs/diag_history_weight_v10.json
"""
import json
import math

import numpy as np
import torch

import csi_models as cm
from data import Split, Windows, rescale_doppler_rate

D = "./csi_dataset_FDD_DL_Kaband_Urban_SCS60kHz_dt1ms_v10"
TPMAX, TF, KS = 40, 16, [1, 4, 16]
TPS = [10, 20, 30, 40]
TAUS = [math.inf, 20.0, 10.0, 5.0]
C128 = torch.complex128


def wpoly_extrap(s, k, tau):
    """s (N, Tp) -> 가중 최소제곱 위상 2차 / 진폭 1차 외삽 (N,)."""
    Tp = s.shape[-1]
    o = torch.arange(Tp, device=s.device, dtype=torch.float64) - (Tp - 1)
    w = torch.ones_like(o) if math.isinf(tau) else torch.exp(o / tau)
    ang = torch.angle(s)
    dd = torch.remainder(ang[:, 1:] - ang[:, :-1] + math.pi, 2 * math.pi) - math.pi
    ph = torch.cat([ang[:, :1], ang[:, :1] + torch.cumsum(dd, -1)], -1)
    V = lambda x, deg: torch.stack([x ** i for i in range(deg, -1, -1)], -1)
    tk = torch.tensor([float(k)], device=s.device, dtype=torch.float64)

    def fit(y, deg):
        A = V(o, deg); Aw = A * w[:, None]
        coef = ((y * w) @ A) @ torch.linalg.inv(A.T @ Aw)            # 가중 최소제곱: (AᵀWA)⁻¹ AᵀW y (행렬 대칭)
        return (coef @ V(tk, deg).T)[:, 0]
    return torch.clamp(fit(s.abs(), 1), min=0) * torch.exp(1j * fit(ph, 2))


def main():
    te = Split(D, "test"); rescale_doppler_rate(te, 1.0)
    conds = [(tp, tau) for tp in TPS for tau in TAUS if not (tp == 10 and tau == 5.0)]
    num = {c: np.zeros(len(KS)) for c in conds}; den = np.zeros(len(KS))
    with torch.no_grad():
        for d in Windows(te, TPMAX, TF).eval_batches(16):
            H = d["hist_n"].to(C128)                                   # (B, S, 40, 256)
            B, S = H.shape[:2]
            beams = {}
            for tp in TPS:
                Ht = H[:, :, -tp:].reshape(B * S, tp, 256)
                a = cm.manifold_beam(Ht.reshape(-1, tp, 16, 16)).reshape(B * S, 256).to(C128)
                beams[tp] = (torch.einsum("ntd,nd->nt", Ht, a.conj()), a)
            for j, k in enumerate(KS):
                Y = d["fut"][:, :, k - 1].to(C128).reshape(B * S, 256)
                den[j] += float((Y.abs() ** 2).sum())
                for tp, tau in conds:
                    s, a = beams[tp]
                    P = wpoly_extrap(s, k, tau)[:, None] * a
                    num[(tp, tau)][j] += float(((P - Y).abs() ** 2).sum())
    out = {}
    print("===== v10 κ = 1 test: 2차 외삽 NMSE [dB] (같은 예측 시점·같은 잡음) =====")
    print(f"{'T_p':>5s} {'τ':>6s}" + "".join(f"   k={k:<4d}" for k in KS))
    for tp, tau in conds:
        v = [10 * np.log10(num[(tp, tau)][j] / den[j]) for j in range(len(KS))]
        out[f"Tp{tp}_tau{tau}"] = dict(zip(map(str, KS), v))
        print(f"{tp:5d} {('∞' if math.isinf(tau) else f'{tau:g}'):>6s}" + "".join(f"{x:10.2f}" for x in v))
    json.dump(out, open("runs/diag_history_weight_v10.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
