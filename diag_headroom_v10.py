"""
diag_headroom_v10.py -- v10 κ = 1에서 2차 외삽(ManifoldPoly2) 오차의 원인 진단 (학습 없음)
  ① 부반송파별, 잡음 관측           : 현재 ManifoldPoly2
  ② 부반송파별, 잡음 없는 관측      : 관측 잡음을 완전히 없앴을 때의 한계 (①과의 차이 = 잡음으로 인한 추정 오차)
  ③ 빔 방향만 12 부반송파 공동 추정 : 방향은 부반송파 공통 -> 윈도우의 12 x Tp 관측 전체로 매니폴드 빔 추정
  ④ 빔 방향 + 위상 1·2차 계수 공동  : Doppler·Doppler 변화율(위상 1·2차 계수)도 공통으로 최소제곱 (부반송파별 위상 오프셋·진폭은 개별)
  ⑤ ④를 잡음 없는 관측으로          : 공동 추정의 잡음 없는 한계
  NMSE: v10 test 전체, evaluate.py와 같은 고정 시드 배치(16 윈도우), pooled; 전체 / LOS / NLOS
  출력: runs/diag_headroom_v10.json
"""
import json
import math

import numpy as np
import torch

import csi_models as cm
from data import Split, Windows, rescale_doppler_rate

D = "./csi_dataset_FDD_DL_Kaband_Urban_SCS60kHz_dt1ms_v10"
TP, TF, KS = 20, 16, [1, 2, 4, 8, 12, 16]
C128 = torch.complex128


def unwrap(s):
    """s (..., Tp) 복소 -> 언랩 위상 (..., Tp) (poly2_extrapolate와 같은 방식)."""
    ang = torch.angle(s)
    dd = torch.remainder(ang[..., 1:] - ang[..., :-1] + math.pi, 2 * math.pi) - math.pi
    return torch.cat([ang[..., :1], ang[..., :1] + torch.cumsum(dd, -1)], -1)


def amp_lin(s, k, o):
    """진폭 1차 최소제곱 외삽 (>= 0). s (..., Tp)."""
    V = torch.stack([o, torch.ones_like(o)], -1)                    # (Tp, 2)
    coef = s.abs() @ torch.linalg.pinv(V).T                          # (..., 2)
    return torch.clamp(coef[..., 0] * k + coef[..., 1], min=0)


def joint_phase(s, k, o):
    """s (B, S, Tp): 위상 1·2차 계수는 부반송파 공통, 오프셋은 부반송파별로 최소제곱 -> t = k 위상 (B, S)."""
    ph = unwrap(s)
    om, o2 = o.mean(), (o ** 2).mean()
    X = torch.stack([o - om, o ** 2 - o2], -1)                       # (Tp, 2)
    Y = ph - ph.mean(-1, keepdim=True)                               # (B, S, Tp)
    A = X.T @ X                                                      # (2, 2) (부반송파마다 같음)
    b = torch.einsum("tc,bst->bc", X, Y) / s.shape[1]                # (B, 2)
    c = torch.linalg.solve(A, b.T).T                                 # (B, 2)  [c1, c2]
    a0 = ph.mean(-1) - c[:, None, 0] * om - c[:, None, 1] * o2       # (B, S)
    return a0 + c[:, None, 0] * k + c[:, None, 1] * k ** 2


@torch.no_grad()
def predict(H, k, o, joint_beam, joint_ph):
    """H (B, S, Tp, 256) -> 예측 (B, S, 256)."""
    B, S = H.shape[:2]
    if joint_beam:
        a = cm.manifold_beam(H.reshape(B, S * TP, 16, 16)).reshape(B, 1, 256).expand(B, S, 256).to(C128)
    else:
        a = cm.manifold_beam(H.reshape(B * S, TP, 16, 16)).reshape(B, S, 256).to(C128)
    s = torch.einsum("bstd,bsd->bst", H, a.conj())                   # 빔 계수 (B, S, Tp)
    if joint_ph:
        sk = amp_lin(s, k, o) * torch.exp(1j * joint_phase(s, k, o))
    else:
        sk = cm.poly2_extrapolate(s.reshape(B * S, TP), k).reshape(B, S)
    return sk[..., None] * a


def main():
    te = Split(D, "test"); rescale_doppler_rate(te, 1.0)
    los = ~np.asarray(te.nlos)
    o = torch.arange(TP, device="cuda", dtype=torch.float64) - (TP - 1)
    M = {"① 부반송파별 (현재 ManifoldPoly2)": ("noisy", False, False), "② 부반송파별, 잡음 없음": ("clean", False, False),
         "③ 빔 방향 공동": ("noisy", True, False), "④ 빔 방향 + 위상 계수 공동": ("noisy", True, True),
         "⑤ ④ + 잡음 없음": ("clean", True, True)}
    num = {m: np.zeros((te.E, len(KS))) for m in M}; den = np.zeros((te.E, len(KS)))
    for d in Windows(te, TP, TF).eval_batches(16, want_clean_hist=True):
        e = d["e"].cpu().numpy()
        H = {"noisy": d["hist_n"].to(C128), "clean": d["hist"].to(C128)}
        for j, k in enumerate(KS):
            Y = d["fut"][:, :, k - 1].to(C128)
            np.add.at(den[:, j], e, (Y.abs() ** 2).sum(dim=(1, 2)).cpu().numpy())
            for m, (src, jb, jp) in M.items():
                P = predict(H[src], k, o, jb, jp)
                np.add.at(num[m][:, j], e, ((P - Y).abs() ** 2).sum(dim=(1, 2)).cpu().numpy())
    out = {}
    for grp, mk in (("전체", np.ones(te.E, bool)), ("LOS", los), ("NLOS", ~los)):
        print(f"\n===== v10 κ = 1 test, {grp}: NMSE [dB] =====")
        print(f"{'':32s}" + "".join(f"  k={k:<4d}" for k in KS))
        for m in M:
            v = [10 * np.log10(num[m][mk, j].sum() / den[mk, j].sum()) for j in range(len(KS))]
            out.setdefault(grp, {})[m] = dict(zip(map(str, KS), v))
            print(f"{m:32s}" + "".join(f"{x:8.2f}" for x in v))
    json.dump(out, open("runs/diag_headroom_v10.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
