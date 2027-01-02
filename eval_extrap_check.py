"""
eval_extrap_check.py -- 학습 horizon(최대 k=16)을 넘는 시점의 1 ms 갱신(외삽) 점검 (재학습 없음)
  (1) 정확한 13° 조건: τ_ue = 4 ms, L = P = 3 ms에서 J0 = ⌈D⌉ = 18 (J = {18,19,20})인 에피소드만 골라
      BSC-UNet-P(k=16 + 비율 외삽)와 baseline의 유효 NMSE (test+guard, J0별 분해 포함)
  (2) 외삽 손실 추정: 시점 j를 '직접 학습한 k=j 모델'로 맞힌 NMSE vs 'k<j 모델 + 비율 외삽 (j−k) ms'로 맞힌 NMSE
      (예: j=16에서 k=16 직접 vs k=12 + 4 ms) -> k=16 + 2~4 ms 외삽(13°)의 손실을 가늠
출력: runs/extrap_check_v9b_kappa1.json, results_extrap_check.md
"""
import json
import time

import numpy as np
import torch

from baselines import Baselines
from data import Split, Windows, rescale_doppler_rate
from eval_latency_aware import j_sets, parse_scen
from eval_latency_update import collect
from eval_system_level import BASE_DEFAULT, FINAL_KS, V9B, load_ckpts

SCEN = "U1_ue4:1:3:3:4"


@torch.no_grad()
def main():
    dev, Tp, ks = "cuda", 20, FINAL_KS
    sc = parse_scen(SCEN)
    t0 = time.time()
    sp = {s: Split(V9B, s, 25, dev) for s in ("train", "val", "test", "guard")}
    for s in sp.values():
        rescale_doppler_rate(s, 1.0)
    Jmax = 22
    Tf = max(Jmax, sp["train"].Tf_file)
    ck = load_ckpts([f"BSC-UNet-P_k{k}=./runs/v9b_Tp20_bscP_kappa1_k{k}ms/best_G.pt:{k}" for k in ks], Tp, sp["train"].dt_ms, 0.5, dev)
    bl = Baselines(Tp, list(range(1, Jmax + 1)), sp["train"].dt_ms, dev).fit(Windows(sp["train"], Tp, Tf), Windows(sp["val"], Tp, Tf))
    D = {s: collect(Windows(sp[s], Tp, Tf, 2), bl, ck, ks, BASE_DEFAULT, Jmax, Tp) for s in ("test", "guard")}
    print(f"collected {time.time()-t0:.1f}s", flush=True)
    R = {"scenario": SCEN, "ks": ks}
    L = ["# 학습 horizon(k ≤ 16)을 넘는 시점의 외삽 점검\n"]

    # (1) J0별 (τ_ue = 4 ms): k = J 중심에 가장 가까운 학습 k (최대 16)
    L.append("## (1) τ_ue = 4 ms, P = 3 ms: 담당 시작 시점 J0별 유효 NMSE [dB] (test+guard)\n")
    L.append("| J0 (J) | 에피소드 | 고각 범위 | 사용 k | 외삽 거리 | BSC-UNet-P (1 ms 갱신) | Poly2_blind | 최고 baseline | Δ vs 최고 |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    rows = {}
    for s in ("test", "guard"):
        Jl, _ = j_sets(sp[s], sc)
        el = sp[s].meta["elevDeg"].astype(float)
        eid = D[s]["eid"]
        for e in np.unique(eid):
            J = Jl[e]; j0 = J[0]
            ki = int(np.argmin([abs(k - np.mean(J)) for k in ks]))
            w = eid == e
            jj = np.array(J) - 1
            nU = D[s]["errU"][w][:, ki][:, jj].sum(); dd = D[s]["den"][w][:, jj].sum()
            nB = D[s]["errB"][w][:, :, jj].sum(axis=(0, 2))
            r = rows.setdefault(j0, {"n": 0, "el": [], "k": set(), "nU": 0.0, "nB": np.zeros(len(BASE_DEFAULT)), "d": 0.0})
            r["n"] += 1; r["el"].append(el[e]); r["k"].add(ks[ki]); r["nU"] += nU; r["nB"] += nB; r["d"] += dd
    R["by_J0"] = {}
    for j0 in sorted(rows):
        r = rows[j0]
        u = 10 * np.log10(r["nU"] / r["d"]); b = 10 * np.log10(r["nB"] / r["d"])
        bi = int(np.argmin(b)); pi = BASE_DEFAULT.index("Poly2_blind")
        kk = sorted(r["k"]); ext = f"{max(0, j0 - max(kk))}–{max(0, j0 + 2 - max(kk))} ms" if j0 + 2 > max(kk) else "0 (보간)"
        R["by_J0"][j0] = {"n_ep": r["n"], "elev": [min(r["el"]), max(r["el"])], "k": kk, "bsc_update": u,
                          "baselines": dict(zip(BASE_DEFAULT, b.tolist())), "best": BASE_DEFAULT[bi]}
        L.append(f"| {j0} ({{{j0},{j0+1},{j0+2}}}) | {r['n']} | {min(r['el']):.1f}–{max(r['el']):.1f}° | {','.join(map(str, kk))} | {ext} | "
                 f"{u:.2f} | {b[pi]:.2f} | {b[bi]:.2f} ({BASE_DEFAULT[bi]}) | {u - b[bi]:+.2f} |")

    # (2) 외삽 손실: 시점 j에서 직접 k=j 모델 vs k<j 모델 + (j−k) ms 비율 외삽 (test, guard 각각 pooled)
    L.append("\n## (2) 외삽 손실 추정: 시점 j NMSE [dB], 직접 학습 모델 vs 더 짧은 k 모델 + 비율 외삽\n")
    L.append("| split | 시점 j | 직접 (k = j) | k + 외삽 | 외삽 거리 | 손실 [dB] |")
    L.append("|---|---|---|---|---|---|")
    R["extrap_loss"] = []
    for s in ("test", "guard"):
        E = D[s]; den = E["den"].sum(0)
        nm = lambda ki, j: 10 * np.log10(E["errU"][:, ki, j - 1].sum() / den[j - 1])
        for j, kf in ((2, 1), (4, 2), (8, 4), (12, 8), (16, 12), (16, 8)):
            a = nm(ks.index(j), j); c = nm(ks.index(kf), j)
            R["extrap_loss"].append({"split": s, "j": j, "k_from": kf, "direct": a, "extrap": c, "loss": c - a})
            L.append(f"| {s} | {j} | {a:.2f} | {c:.2f} (k={kf}) | {j - kf} ms | {c - a:+.2f} |")
        # k=16 + 외삽 (직접 모델 없음): 참고값
        for j in (17, 18, 19, 20, 21):
            c = nm(ks.index(16), j)
            R["extrap_loss"].append({"split": s, "j": j, "k_from": 16, "direct": None, "extrap": c})
            L.append(f"| {s} | {j} | (k={j} 모델 없음) | {c:.2f} (k=16) | {j - 16} ms | – |")
    json.dump(R, open("runs/extrap_check_v9b_kappa1.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    open("results_extrap_check.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
