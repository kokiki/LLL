"""
eval_latency_update.py -- 재학습 없는 1 ms 갱신 방식의 지연 반영 성능 (eval_latency_aware.py의 '예측 유지' 운용 대비)
===============================================================================
문제: 예측 주기 P > 1 ms이면 예측 하나를 P ms 동안 유지하게 되고, 1 ms 사이에도 채널 위상이 크게 변해 오차가 커진다.
갱신 방식 (모두 시각 t까지의 관측만 사용; 지연 D·담당 시점 J는 eval_latency_aware.py와 같음)
  - BSC-UNet-P: 주기마다 모델을 1회 실행해 ĥ_k(t) (k: 담당 구간 J 중심에 가장 가까운 학습 horizon)를 얻고,
    J의 각 시점 j에는 같은 history의 빔 계수 2차 외삽 비율로 앞/뒤로 옮긴 값을 쓴다:
        ĥ(t + j) = ĥ_k(t) · s_p(j) / s_p(k),   s_p(·) = 매니폴드 빔 계수 history의 위상 2차·진폭 1차 외삽 (모델 내부와 같은 식)
    추가 연산은 1 ms마다 2차 외삽 1회 (bench: 윈도우당 약 0.06 ms) -> 1 ms 주기 안에 들어간다.
    비율은 |s_p(k)|가 매우 작으면 위상만 쓰고, 크기 비는 [0, AMP_CLIP]으로 제한.
  - baseline: 계산이 가벼우므로 시점 j마다 horizon j로 직접 다시 계산 (각 방법이 할 수 있는 가장 좋은 운용).
비교용으로 '유지' 운용(eval_latency_aware.py의 적응 k)도 같은 실행에서 함께 계산.
지표: 유효 NMSE (pooled, 에피소드 bootstrap Δ), 링크 적응 유효 처리율 (백오프 δ는 val에서 선택).
추가 표: 지연을 k가 정확히 보상할 때 (J = {k, …, k+P−1}), 같은 k에서 P = 1 / 3 / 7 비교.
출력: runs/latency_update_v9b_kappa1_{split}.json, results_latency_update_{split}.md
"""
import argparse
import json
import time

import numpy as np
import torch

import csi_models as cm
from baselines import Baselines
from data import Split, Windows, from_model_out, rescale_doppler_rate, to_model_io
from eval_latency_aware import SCEN_DEFAULT, eff_nmse, j_mask, j_sets, la_eval, parse_scen
from eval_system_level import BASE_DEFAULT, FINAL_KS, V9B, boot_ci, ep_mean, load_ckpts

C64, C128 = torch.complex64, torch.complex128
AMP_CLIP = 3.0


@torch.no_grad()
def collect(W, bl_all, ck, ks, base_names, Jmax, Tp):
    """윈도우별 시점 j(1..Jmax) 예측의 오차·링크 적응 이득.
    baseline (직접 horizon j): errB (Nw,nb,J), pgB/agB (Nw,S,nb,J)
    BSC-UNet-P: 갱신 errU (Nw,nk,J), pgU/agU (Nw,S,nk,J);  유지 errH, pgH, agH (같은 모양)."""
    nb, nk = len(base_names), len(ks)
    out = {x: [] for x in ("errB", "pgB", "agB", "errU", "pgU", "agU", "errH", "pgH", "agH", "den", "eid")}
    ck_by_k = {kc: G for _, G, kc in ck}

    def stats(P, Y, beta):                                    # P (B,S,M,J,N), Y (B,S,J,N)
        err = ((P - Y[:, :, None]).abs() ** 2).sum(dim=(1, 4))                          # (B,M,J)
        nh = (P.abs() ** 2).sum(-1).clamp_min(1e-30)                                    # (B,S,M,J)
        ip = (P.conj() * Y[:, :, None]).sum(-1).abs() ** 2
        b = beta[:, None, None, None]
        return err.cpu(), (nh / b).cpu(), (ip / nh / b).cpu()

    for d in W.eval_batches(16, want_clean_hist=True):
        B, S = d["hist_n"].shape[:2]
        Y = d["fut"][:, :, :Jmax].to(C64)                                                # (B,S,J,N)
        beta = (d["hist"].to(C128).abs() ** 2).sum(-1).mean(dim=(1, 2)).float()
        Pb = bl_all.predict(d)                                                           # m -> (B,S,Jmax,N)
        PB = torch.stack([Pb[m].to(C64) for m in base_names], 2)                         # (B,S,nb,J,N)
        e, p, g = stats(PB, Y, beta)
        out["errB"].append(e); out["pgB"].append(p); out["agB"].append(g)
        # 모델 내부와 같은 매니폴드 빔 계수 history -> 2차 외삽 s_p(j), j = 1..Jmax
        Hc = d["hist_n"].reshape(B * S, Tp, 16, 16)
        a = cm.manifold_beam(Hc)
        s = torch.einsum("ntij,nij->nt", Hc, a.conj())
        sp = torch.stack([cm.poly2_extrapolate(s, j) for j in range(1, Jmax + 1)], -1).reshape(B, S, Jmax).to(C64)
        rms = (s.abs() ** 2).mean(-1).sqrt().reshape(B, S)
        PU = torch.empty(B, S, nk, Jmax, Y.shape[-1], dtype=C64, device=Y.device)
        PH = torch.empty_like(PU)
        for ki, k in enumerate(ks):
            x, _ = to_model_io(d, k)
            pk = from_model_out(ck_by_k[k](x), B, S).to(C64)                             # (B,S,N)
            den_k = sp[:, :, k - 1:k]
            ratio = sp / torch.where(den_k.abs() > 1e-3 * rms[..., None], den_k, torch.ones_like(den_k))
            small = den_k.abs() <= 1e-3 * rms[..., None]
            ratio = torch.where(small, torch.polar(torch.ones_like(ratio.real), torch.angle(sp) - torch.angle(den_k)), ratio)
            mag = ratio.abs().clamp(max=AMP_CLIP)
            ratio = torch.polar(mag, torch.angle(ratio))
            PU[:, :, ki] = pk[:, :, None, :] * ratio[..., None]
            PH[:, :, ki] = pk[:, :, None, :].expand(-1, -1, Jmax, -1)
        for tag, P in (("U", PU), ("H", PH)):
            e, p, g = stats(P, Y, beta)
            out["err" + tag].append(e); out["pg" + tag].append(p); out["ag" + tag].append(g)
        out["den"].append((Y.abs() ** 2).sum(dim=(1, 3)).cpu())
        out["eid"].append(d["e"].cpu())
    return {x: torch.cat(v).numpy() for x, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["test", "guard"])
    ap.add_argument("--baselines", nargs="*", default=BASE_DEFAULT)
    ap.add_argument("--scenarios", nargs="*", default=SCEN_DEFAULT)
    ap.add_argument("--Tp", type=int, default=20)
    ap.add_argument("--win_stride", type=int, default=2)
    ap.add_argument("--snr_db", type=float, nargs="*", default=[0, 10, 20])
    ap.add_argument("--la_margins", type=float, nargs="*", default=[x / 2 for x in range(0, 13)])
    ap.add_argument("--n_boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--md", default=None)
    a = ap.parse_args()
    a.out = a.out or f"runs/latency_update_v9b_kappa1_{a.split}.json"
    a.md = a.md or f"results_latency_update_{a.split}.md"
    dev, Tp, ks = "cuda", a.Tp, FINAL_KS
    rng = np.random.default_rng(a.seed)
    scens = [parse_scen(s) for s in a.scenarios]
    t0 = time.time()
    tr, va, ev = (Split(V9B, s, 25, dev) for s in ("train", "val", a.split))
    for sp in (tr, va, ev):
        rescale_doppler_rate(sp, 1.0)
    Js = {sc["name"]: {nm: j_sets(sp, sc) for nm, sp in (("val", va), ("eval", ev))} for sc in scens}
    Jmax = max(max(max(J) for J in Js[s][nm][0]) for s in Js for nm in Js[s])
    Jmax = max(Jmax, max(ks) + max(sc["P"] for sc in scens) - 1)
    Tf = max(Jmax, tr.Tf_file)
    ck = load_ckpts([f"BSC-UNet-P_k{k}=./runs/v9b_Tp20_bscP_kappa1_k{k}ms/best_G.pt:{k}" for k in ks], Tp, tr.dt_ms, 0.5, dev)
    ks_all = list(range(1, Jmax + 1))
    bl_all = Baselines(Tp, ks_all, tr.dt_ms, dev).fit(Windows(tr, Tp, Tf), Windows(va, Tp, Tf))
    print(f"load+fit {time.time()-t0:.1f}s  Jmax={Jmax}", flush=True)
    t0 = time.time()
    V = collect(Windows(va, Tp, Tf, a.win_stride), bl_all, ck, ks, a.baselines, Jmax, Tp)
    E = collect(Windows(ev, Tp, Tf, a.win_stride), bl_all, ck, ks, a.baselines, Jmax, Tp)
    print(f"collected val {len(V['eid'])} / {a.split} {len(E['eid'])} windows  {time.time()-t0:.1f}s", flush=True)
    mar = np.asarray(a.la_margins); ar = np.arange(len(a.snr_db))
    kad = lambda Jl, eid_: np.array([int(np.argmin([abs(k - np.mean(Jl[e])) for k in ks])) for e in eid_])
    METH = list(a.baselines) + ["BSC-UNet-P (유지)", "BSC-UNet-P (1 ms 갱신)"]
    PROPS = ["BSC-UNet-P (1 ms 갱신)", "BSC-UNet-P (유지)"]

    def arrays(D, m, kidx):
        """방법 m의 (err (Nw,J), pg (Nw,S,J), ag (Nw,S,J))."""
        if m in a.baselines:
            i = a.baselines.index(m)
            return D["errB"][:, i], D["pgB"][:, :, i], D["agB"][:, :, i]
        t = "U" if "갱신" in m else "H"
        w_ = np.arange(len(kidx))
        return D["err" + t][w_, kidx], D["pg" + t][w_, :, kidx], D["ag" + t][w_, :, kidx]

    R = {"config": {**vars(a), "ks": ks, "Jmax": Jmax, "n_windows": int(len(E["eid"])), "amp_clip": AMP_CLIP}, "scenarios": {}, "same_k": {}}
    eid = E["eid"]; eps = np.unique(eid)
    for sc in scens:
        nm = sc["name"]
        Jv, _ = Js[nm]["val"]; Je, rtt = Js[nm]["eval"]
        mv, me = j_mask(V["eid"], Jv, Jmax), j_mask(eid, Je, Jmax)
        kv, ke = kad(Jv, V["eid"]), kad(Je, eid)
        Rs = R["scenarios"][nm] = {"def": sc, "rtt_ms": [float(rtt.min()), float(rtt.max())],
                                   "J_range": [int(min(min(J) for J in Je)), int(max(max(J) for J in Je))], "methods": {}, "paired": {}}
        per_w, la_w = {}, {}
        for m in METH:
            ev_, pv, gv = arrays(V, m, kv); ee, pe, ge = arrays(E, m, ke)
            num, den = eff_nmse(ee, E["den"], me)
            per_w[m] = (num, den)
            tpv, _ = la_eval(pv, gv, mv, a.snr_db, mar)
            msel = mar[np.argmax(tpv.mean(0), axis=1)]
            tp, bler = la_eval(pe, ge, me, a.snr_db, mar)
            jm = np.searchsorted(mar, msel)
            la_w[m] = tp[:, ar, jm]
            Rs["methods"][m] = {"nmse_db": 10 * np.log10(num.sum() / den.sum()), "la_throughput": la_w[m].mean(0).tolist(),
                                "la_bler": bler[ar, jm].tolist(), "la_margin_db": msel.tolist()}
        for p in PROPS:
            for m in a.baselines:
                nP = np.bincount(eid, per_w[p][0], ev.E)[eps]; nB = np.bincount(eid, per_w[m][0], ev.E)[eps]
                dd = np.bincount(eid, per_w[p][1], ev.E)[eps]
                sel = rng.integers(0, len(eps), (a.n_boot, len(eps)))
                bs = 10 * np.log10(nP[sel].sum(1) / dd[sel].sum(1)) - 10 * np.log10(nB[sel].sum(1) / dd[sel].sum(1))
                dl = boot_ci(ep_mean(la_w[p] - la_w[m], eid), a.n_boot, rng)
                Rs["paired"].setdefault(p, {})[m] = {"nmse_delta_db": Rs["methods"][p]["nmse_db"] - Rs["methods"][m]["nmse_db"],
                                                     "nmse_ci95": np.percentile(bs, [2.5, 97.5]).tolist(),
                                                     "la_delta": dl[0].tolist(), "la_ci95": [dl[1].tolist(), dl[2].tolist()]}
        print(f"[{nm}] J={Rs['J_range']} | 유효 NMSE  " + "  ".join(f"{m}:{v['nmse_db']:.2f}" for m, v in Rs["methods"].items()), flush=True)
    # 같은 k: 지연을 k가 정확히 보상, J = {k, …, k+P−1}
    for P in sorted({1} | {sc["P"] for sc in scens}):
        for ki, k in enumerate(ks):
            msk = np.zeros((len(eid), Jmax), bool); msk[:, k - 1:k - 1 + P] = True
            kidx = np.full(len(eid), ki)
            for m in METH:
                e_, _, _ = arrays(E, m, kidx)
                n_, d_ = eff_nmse(e_, E["den"], msk)
                R["same_k"].setdefault(str(P), {}).setdefault(m, {})[str(k)] = 10 * np.log10(n_.sum() / d_.sum())
    json.dump(R, open(a.out, "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    write_md(R, a, METH, PROPS)
    print(f"Saved {a.out}, {a.md}")


def write_md(R, a, METH, PROPS):
    L = []; w = L.append
    sig = lambda lo, hi: "*" if lo > 0 or hi < 0 else ""
    ks = R["config"]["ks"]
    w(f"# 재학습 없는 1 ms 갱신 방식 — {a.split}\n")
    w("BSC-UNet-P (1 ms 갱신): 주기마다 모델 1회 실행 후, 담당 시점 j마다 같은 history의 2차 외삽 비율 s_p(j)/s_p(k)로 예측을 옮긴다 (재학습 없음). "
      "BSC-UNet-P (유지): 같은 예측을 P ms 동안 그대로 사용. baseline: 시점 j마다 horizon j로 직접 다시 계산. "
      "모두 시각 t까지의 관측만 사용. 모델 horizon k는 담당 구간 J 중심에 가장 가까운 값. "
      f"평가 윈도우 {R['config']['n_windows']}개. * = 에피소드 bootstrap 95% CI가 0을 포함하지 않음.\n")
    w("## 같은 k에서 비교 (지연을 k가 정확히 보상, J = {k, …, k+P−1}): NMSE [dB]\n")
    for P, byM in R["same_k"].items():
        w(f"### P = {P} ms\n")
        w("| 방법 | " + " | ".join(f"k={k}" for k in ks) + " |")
        w("|---|" + "---|" * len(ks))
        for m in METH:
            w(f"| {m} | " + " | ".join(f"{byM[m][str(k)]:.2f}" for k in ks) + " |")
        w("")
    sc = list(R["scenarios"])
    w("## 지연 시나리오: 유효 NMSE [dB]\n")
    w("| 방법 | " + " | ".join(f"{s} (J {R['scenarios'][s]['J_range'][0]}–{R['scenarios'][s]['J_range'][1]})" for s in sc) + " |")
    w("|---|" + "---|" * len(sc))
    for m in METH:
        w(f"| {m} | " + " | ".join(f"{R['scenarios'][s]['methods'][m]['nmse_db']:.2f}" for s in sc) + " |")
    for p in PROPS:
        cells = []
        for s in sc:
            M = R["scenarios"][s]["methods"]; b = min(a.baselines, key=lambda m: M[m]["nmse_db"])
            e = R["scenarios"][s]["paired"][p][b]
            cells.append(f"{e['nmse_delta_db']:+.2f}{sig(*e['nmse_ci95'])} ({b})")
        w(f"| **Δ {p} − 최고 baseline** | " + " | ".join(cells) + " |")
    w("")
    for j, snr in enumerate(a.snr_db):
        w(f"## 지연 시나리오: 링크 적응 유효 처리율 [bit/s/Hz], SNR = {snr:g} dB (괄호: 실패율)\n")
        w("| 방법 | " + " | ".join(sc) + " |")
        w("|---|" + "---|" * len(sc))
        for m in METH:
            w(f"| {m} | " + " | ".join(f"{R['scenarios'][s]['methods'][m]['la_throughput'][j]:.3f} "
                                       f"({100 * R['scenarios'][s]['methods'][m]['la_bler'][j]:.1f}%)" for s in sc) + " |")
        for p in PROPS:
            cells = []
            for s in sc:
                M = R["scenarios"][s]["methods"]; b = max(a.baselines, key=lambda m: M[m]["la_throughput"][j])
                e = R["scenarios"][s]["paired"][p][b]
                cells.append(f"{e['la_delta'][j]:+.3f}{sig(e['la_ci95'][0][j], e['la_ci95'][1][j])} ({b})")
            w(f"| **Δ {p} − 최고 baseline** | " + " | ".join(cells) + " |")
        w("")
    open(a.md, "w", encoding="utf-8").write("\n".join(L))


if __name__ == "__main__":
    main()
