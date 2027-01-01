"""
eval_latency_aware.py -- 보고·처리 지연과 예측 주기를 반영한 유효 성능 (연산 시간을 무시한 evaluate.py의 NMSE 보완)
===============================================================================
운용 모형 (관측은 1 ms마다 버퍼에 저장, 예측은 주기 P마다 1회; 모델 입력 간격은 1 ms 그대로라 재학습 없음)
  단말이 시각 t에 CSI-RS로 관측한 채널 h(t)는 보고되어 위성에 t + τ_rep에 도착한다. 위성은 처리 지연 L 뒤 프리코딩을 시작하고,
  그 신호는 다시 전파 지연 τ_p 뒤 단말에서 채널을 겪는다. 따라서 t까지의 관측으로 만든 예측이 처음 쓰이는 채널 시점은
      t + D,   D = 2τ_p(ε) + τ_ue + L   (왕복 전파 + 단말 CSI 계산·보고 대기 + 위성 처리)
  다음 예측이 나올 때까지 P ms 동안 같은 예측을 쓰므로, 예측 하나가 담당하는 채널 시점은
      J = { ⌈D⌉, ⌈D⌉+1, …, ⌈D⌉+P−1 }  [ms]
  τ_p(ε) = 경사 거리 d(ε)/c,  d(ε) = √((R+h)² − R²cos²ε) − R sinε  (R = 6371 km, h = 위성 고도, ε = 에피소드 고각)
  모든 방법(제안·baseline)은 같은 운용: 학습된 horizon 중 하나 k* ∈ {1,2,4,8,12,16}의 예측 ĥ_k*(t)를 J 동안 유지.
  k*는 방법·시나리오마다 val split의 유효 NMSE가 최소인 값으로 선택 (test 누수 없음).

지표
  - 유효 NMSE = Σ_w Σ_{j∈J_w} ||ĥ_k*(w) − h(w+j)||² / Σ_w Σ_{j∈J_w} ||h(w+j)||²  (pooled), 에피소드 bootstrap Δ (95% CI)
  - 링크 적응 유효 처리율 (eval_system_level.py와 같은 정의: MRT, CQI 표 1, 10% BLER 문턱, 백오프 δ는 val에서 선택)
    시점 j마다 예측 SNR ρ||ĝ_k*||² (유지)로 MCS를 고르고 실제 SNR ρ|g(w+j)ᵀŵ|²로 성공 판정, J 평균.
    Perfect CSI = 매 시점 실제 채널을 지연 없이 아는 상한.

시나리오 (--scenarios로 바꿀 수 있음; L·P는 bench_e2e_latency.py로 측정한 원래 코드의 T_busy 99% 분위를 올림)
  ideal        : τ 무시, L = 0, P = 1           (= 지금까지의 k = 1 결과와 같은 조건, 검증용)
  proc_U1      : τ 무시, L = 3, P = 3           (단말 1명, 처리 지연만)
  full_U1      : 왕복 전파 + τ_ue + L = 3, P = 3 (단말 1명)
  full_U8      : 왕복 전파 + τ_ue + L = 7, P = 7 (단말 8명 동시 처리)
출력: runs/latency_aware_v9b_kappa1_{split}.json, results_latency_aware_{split}.md

Usage: python eval_latency_aware.py --preset final
"""
import argparse
import json
import math
import time

import numpy as np
import torch

from baselines import Baselines
from data import Split, Windows, from_model_out, rescale_doppler_rate, to_model_io
from eval_system_level import (BASE_DEFAULT, CQI_SE, CQI_THR_DB, FINAL_KS, V9B, boot_ci, ep_mean, load_ckpts,
                               model_family)

C64, C128 = torch.complex64, torch.complex128
R_E, C_LIGHT = 6371e3, 299792458.0
SCEN_DEFAULT = ["ideal:0:0:1:0", "proc_U1:0:3:3:0", "full_U1:1:3:3:1", "full_U8:1:7:7:1"]   # 이름:전파(0/1):L:P:τ_ue


def slant_range(elev_deg, alt):
    e = np.deg2rad(elev_deg)
    return np.sqrt((R_E + alt) ** 2 - (R_E * np.cos(e)) ** 2) - R_E * np.sin(e)


def parse_scen(s):
    name, prop, L, P, ue = s.split(":")
    return dict(name=name, prop=bool(int(prop)), L=float(L), P=int(P), ue=float(ue))


def j_sets(sp, scen):
    """에피소드별 담당 시점 J (리스트) [관측 인덱스 = ms]."""
    rtt = 2 * slant_range(sp.meta["elevDeg"].astype(float), sp.meta["satAlt"].astype(float)) / C_LIGHT * 1e3 \
        if scen["prop"] else np.zeros(sp.E)
    D = rtt + scen["ue"] + scen["L"]
    j0 = np.maximum(1, np.ceil(D - 1e-9)).astype(int)
    return [list(range(j, j + scen["P"])) for j in j0], rtt


@torch.no_grad()
def collect(W, bl, ck, ks, base_names, Jmax):
    """윈도우별 (방법, k, 시점 j) 오차·링크 적응 이득을 모은다 (CPU float32).
    err (Nw, M, nk, J), den (Nw, J), pg (Nw, S, M, nk), ag (Nw, S, M, nk, J), pg_perf (Nw, S, J), eid (Nw,)."""
    names = list(base_names) + sorted({model_family(c[0]) for c in ck})
    nk = len(ks)
    out = {x: [] for x in ("err", "den", "pg", "ag", "pgp", "eid")}
    for d in W.eval_batches(16, want_clean_hist=True):
        B, S = d["hist_n"].shape[:2]
        Y = d["fut"][:, :, :Jmax].to(C64)                                          # (B,S,J,N)
        beta = (d["hist"].to(C128).abs() ** 2).sum(-1).mean(dim=(1, 2)).float()  # (B,)
        P = bl.predict(d)
        preds = torch.zeros(B, S, len(names), nk, Y.shape[-1], dtype=C64, device=Y.device)
        for i, m in enumerate(base_names):
            preds[:, :, i] = P[m].to(C64)
        for name, G, kc in ck:
            x, _ = to_model_io(d, kc)
            preds[:, :, names.index(model_family(name)), ks.index(kc)] = from_model_out(G(x), B, S).to(C64)
        dif = preds[:, :, :, :, None] - Y[:, :, None, None]                       # (B,S,M,nk,J,N)
        out["err"].append((dif.abs() ** 2).sum(dim=(1, 5)).cpu())
        out["den"].append((Y.abs() ** 2).sum(dim=(1, 3)).cpu())
        nh = (preds.abs() ** 2).sum(-1).clamp_min(1e-30)                           # (B,S,M,nk)
        ip = (preds.conj()[:, :, :, :, None] * Y[:, :, None, None]).sum(-1).abs() ** 2   # (B,S,M,nk,J)
        out["pg"].append((nh / beta[:, None, None, None]).cpu())
        out["ag"].append((ip / nh[..., None] / beta[:, None, None, None, None]).cpu())
        out["pgp"].append(((Y.abs() ** 2).sum(-1) / beta[:, None, None]).cpu())  # Perfect CSI: 예측 = 실제
        out["eid"].append(d["e"].cpu())
    o = {x: torch.cat(v).numpy() for x, v in out.items()}
    return names, o


def j_mask(eid, J, Jmax):
    m = np.zeros((len(eid), Jmax), bool)
    for w, e in enumerate(eid):
        m[w, [j - 1 for j in J[e]]] = True
    return m


def la_eval(pg, ag, mask, snr_db, margins):
    """pg (Nw,S) 유지되는 예측 이득 [또는 (Nw,S,J): 시점별, Perfect CSI용], ag (Nw,S,J), mask (Nw,J)
    -> 윈도우별 처리율 (Nw, n_snr, n_mar), 실패율 (n_snr, n_mar)."""
    sn = np.asarray(snr_db)[None, None, :, None]; mg = np.asarray(margins)[None, None, None, :]

    def select(p):
        g_hat = sn + 10 * np.log10(np.maximum(p, 1e-30))[..., None, None] - mg
        idx = np.searchsorted(CQI_THR_DB, g_hat, side="right") - 1
        ic = np.clip(idx, 0, len(CQI_SE) - 1)
        return idx >= 0, CQI_THR_DB[ic], CQI_SE[ic]
    per_j = pg.ndim == 3
    if not per_j:
        tx, thr, se = select(pg)
    shp = (len(snr_db), len(margins))
    tp = np.zeros((pg.shape[0],) + shp); nf = np.zeros(shp); nt = np.zeros(shp)
    cnt = mask.sum(1)[:, None, None]
    for j in range(mask.shape[1]):
        mj = mask[:, j]
        if not mj.any():
            continue
        if per_j:
            tx, thr, se = select(pg[:, :, j])
        g_act = sn + 10 * np.log10(np.maximum(ag[:, :, j], 1e-30))[..., None, None]
        ok = tx & (g_act >= thr)
        tp += np.where(mj[:, None, None], np.where(ok, se, 0.0).mean(1), 0.0)
        nt += (tx & mj[:, None, None, None]).sum(axis=(0, 1)); nf += (tx & ~ok & mj[:, None, None, None]).sum(axis=(0, 1))
    return tp / np.maximum(cnt, 1), np.where(nt > 0, nf / np.maximum(nt, 1), 0.0)


def eff_nmse(err, den, mask):
    """err (Nw,J), den (Nw,J), mask -> 윈도우별 (num, den)."""
    return (err * mask).sum(1), (den * mask).sum(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=["final"], default="final")
    ap.add_argument("--split", default="test", choices=["test", "guard"])
    ap.add_argument("--baselines", nargs="*", default=BASE_DEFAULT)
    ap.add_argument("--scenarios", nargs="*", default=SCEN_DEFAULT, help="이름:왕복전파(0/1):L[ms]:P[ms]:τ_ue[ms]")
    ap.add_argument("--Tp", type=int, default=20)
    ap.add_argument("--win_stride", type=int, default=2)
    ap.add_argument("--snr_db", type=float, nargs="*", default=[0, 10, 20])
    ap.add_argument("--la_margins", type=float, nargs="*", default=[x / 2 for x in range(0, 13)])
    ap.add_argument("--n_boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--md", default=None)
    a = ap.parse_args()
    a.out = a.out or f"runs/latency_aware_v9b_kappa1_{a.split}.json"
    a.md = a.md or f"results_latency_aware_{a.split}.md"
    dev, Tp, ks = "cuda", a.Tp, FINAL_KS
    rng = np.random.default_rng(a.seed)
    scens = [parse_scen(s) for s in a.scenarios]
    t0 = time.time()
    tr, va, ev = (Split(V9B, s, 25, dev) for s in ("train", "val", a.split))
    for sp in (tr, va, ev):
        rescale_doppler_rate(sp, 1.0)
    Js = {sc["name"]: {nm: j_sets(sp, sc) for nm, sp in (("val", va), ("eval", ev))} for sc in scens}
    Jmax = max(max(max(J) for J in Js[s][nm][0]) for s in Js for nm in Js[s])
    Tf = max(Jmax, tr.Tf_file)
    ck = load_ckpts([f"BSC-UNet-P_k{k}=./runs/v9b_Tp20_bscP_kappa1_k{k}ms/best_G.pt:{k}" for k in ks], Tp, tr.dt_ms, 0.5, dev)
    bl = Baselines(Tp, ks, tr.dt_ms, dev).fit(Windows(tr, Tp, tr.Tf_file), Windows(va, Tp, tr.Tf_file))
    print(f"load+fit {time.time()-t0:.1f}s  Jmax={Jmax}  Tf={Tf}", flush=True)
    t0 = time.time()
    names, V = collect(Windows(va, Tp, Tf, a.win_stride), bl, ck, ks, a.baselines, Jmax)
    _, E = collect(Windows(ev, Tp, Tf, a.win_stride), bl, ck, ks, a.baselines, Jmax)
    print(f"collected val {len(V['eid'])} / {a.split} {len(E['eid'])} windows  {time.time()-t0:.1f}s", flush=True)
    props = [m for m in names if m not in a.baselines]
    mar = np.asarray(a.la_margins)
    R = {"config": {**vars(a), "ks": ks, "Tf": Tf, "n_windows": int(len(E["eid"]))}, "scenarios": {}}
    for sc in scens:
        nm = sc["name"]
        Jv, _ = Js[nm]["val"]; Je, rtt = Js[nm]["eval"]
        mv, me = j_mask(V["eid"], Jv, Jmax), j_mask(E["eid"], Je, Jmax)
        el = ev.meta["elevDeg"].astype(float)
        Rs = R["scenarios"][nm] = {"def": sc, "rtt_ms": [float(rtt.min()), float(rtt.max())],
                                   "J_range": [int(min(min(J) for J in Je)), int(max(max(J) for J in Je))], "methods": {}}
        tpp, _ = la_eval(E["pgp"], E["pgp"], me, a.snr_db, mar)                              # Perfect CSI (지연 없음)
        Rs["perfect_la_throughput"] = tpp[:, :, 0].mean(0).tolist()
        eid = E["eid"]; eps = np.unique(eid)
        # 유지할 예측의 horizon 선택 정책
        #   global  : 방법마다 하나의 k* (val 유효 NMSE 최소)
        #   adaptive: 에피소드마다 담당 구간 J의 중심에 가장 가까운 k (위성은 단말 고각 -> 지연을 안다; 규칙이라 val 불필요)
        kad = lambda Jl, eid_: np.array([int(np.argmin([abs(k - np.mean(Jl[e])) for k in ks])) for e in eid_])
        for pol in ("global", "adaptive"):
            Rp = Rs[pol] = {"methods": {}, "paired": {}}
            per_w, la_w = {}, {}
            for i, m in enumerate(names):
                if pol == "global":
                    vn = [eff_nmse(V["err"][:, i, j], V["den"], mv) for j in range(len(ks))]
                    ksel = int(np.argmin([10 * np.log10(n.sum() / d.sum()) for n, d in vn]))
                    kv, ke = np.full(len(V["eid"]), ksel), np.full(len(eid), ksel)
                else:
                    kv, ke = kad(Jv, V["eid"]), kad(Je, eid)
                av, ae = np.arange(len(kv)), np.arange(len(ke))
                num, den = eff_nmse(E["err"][ae, i, ke], E["den"], me)
                per_w[m] = (num, den)
                tpv, _ = la_eval(V["pg"][av, :, i, kv], V["ag"][av, :, i, kv], mv, a.snr_db, mar)
                msel = mar[np.argmax(tpv.mean(0), axis=1)]                                   # (n_snr,) val로 δ 선택
                tp, bler = la_eval(E["pg"][ae, :, i, ke], E["ag"][ae, :, i, ke], me, a.snr_db, mar)
                jm = np.searchsorted(mar, msel); ar = np.arange(len(a.snr_db))
                la_w[m] = tp[:, ar, jm]
                Rp["methods"][m] = {"k_star": ks[ke[0]] if pol == "global" else "J 중심", "nmse_db": 10 * np.log10(num.sum() / den.sum()),
                                    "la_throughput": la_w[m].mean(0).tolist(), "la_bler": bler[ar, jm].tolist(),
                                    "la_margin_db": msel.tolist()}
            for p in props:
                for m in a.baselines:
                    # 유효 NMSE Δ: 에피소드 bootstrap (evaluate.py와 같은 pooled 비율)
                    nP = np.bincount(eid, per_w[p][0], ev.E)[eps]; nB = np.bincount(eid, per_w[m][0], ev.E)[eps]
                    dd = np.bincount(eid, per_w[p][1], ev.E)[eps]
                    sel = rng.integers(0, len(eps), (a.n_boot, len(eps)))
                    bs = 10 * np.log10(nP[sel].sum(1) / dd[sel].sum(1)) - 10 * np.log10(nB[sel].sum(1) / dd[sel].sum(1))
                    dl = boot_ci(ep_mean(la_w[p] - la_w[m], eid), a.n_boot, rng)
                    Rp["paired"].setdefault(p, {})[m] = {
                        "nmse_delta_db": Rp["methods"][p]["nmse_db"] - Rp["methods"][m]["nmse_db"],
                        "nmse_ci95": np.percentile(bs, [2.5, 97.5]).tolist(),
                        "la_delta": dl[0].tolist(), "la_ci95": [dl[1].tolist(), dl[2].tolist()]}
            line = "  ".join(f"{m}:{v['nmse_db']:.2f}" for m, v in Rp["methods"].items())
            print(f"[{nm}/{pol}] J={Rs['J_range']} RTT={Rs['rtt_ms'][0]:.1f}–{Rs['rtt_ms'][1]:.1f}ms | 유효 NMSE  {line}", flush=True)
    # 유지(hold) 비용: horizon k 모델의 예측을 k, k+1, …, k+P−1 시점에 그대로 쓸 때의 pooled NMSE (지연은 k가 정확히 보상한다고 가정)
    Pmax = max(sc["P"] for sc in scens)
    R["hold"] = {}
    for i, m in enumerate(names):
        for ki, k in enumerate(ks):
            cur = []
            for dlt in range(Pmax):
                jj = k - 1 + dlt
                cur.append(10 * np.log10(E["err"][:, i, ki, jj].sum() / E["den"][:, jj].sum()) if jj < Jmax else None)
            held = {str(P): (10 * np.log10(E["err"][:, i, ki, k - 1:k - 1 + P].sum() / E["den"][:, k - 1:k - 1 + P].sum())
                             if k - 1 + P <= Jmax else None) for P in sorted({1} | {sc["P"] for sc in scens})}
            R["hold"].setdefault(m, {})[str(k)] = {"by_offset": cur, "held": held}
    json.dump(R, open(a.out, "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    write_md(R, a, names, props)
    print(f"Saved {a.out}, {a.md}")


def write_md(R, a, names, props):
    L = []; w = L.append
    sig = lambda lo, hi: "*" if lo > 0 or hi < 0 else ""
    w(f"# 지연 반영 유효 성능 — {a.split}\n")
    w("v9b κ = 1, BSC-UNet-P와 baseline 7종. 관측은 1 ms마다, 예측은 주기 P마다 1회. t까지의 관측으로 만든 예측이 처음 쓰이는 채널 시점은 "
      "t + D (D = 왕복 전파 2τ_p(고각) + 단말 보고 τ_ue + 위성 처리 L)이고 다음 갱신까지 P ms 동안 유지된다. "
      "모든 방법이 같은 운용을 따르며, 유지할 예측의 horizon은 두 정책(적응 k: 에피소드 지연에 맞춤 / 고정 k*: val로 선택) 중 하나, 링크 적응 백오프 δ는 val에서 고른다. "
      "L·P는 원래 코드로 측정한 T_busy 99% 분위(단말 1명 2.80 ms, 8명 6.81 ms, RTX 2080 Ti)를 올림한 값. "
      f"평가 윈도우 {R['config']['n_windows']}개 (간격 {a.win_stride}). * = 에피소드 bootstrap 95% CI가 0을 포함하지 않음.\n")
    w("## 시나리오\n")
    w("| 시나리오 | 왕복 전파 | τ_ue | L | P | 담당 시점 J [ms] |")
    w("|---|---|---|---|---|---|")
    for nm, s in R["scenarios"].items():
        d = s["def"]
        rt = f"{s['rtt_ms'][0]:.1f}–{s['rtt_ms'][1]:.1f} ms" if d["prop"] else "무시"
        w(f"| {nm} | {rt} | {d['ue']:g} ms | {d['L']:g} ms | {d['P']} ms | {s['J_range'][0]}–{s['J_range'][1]} |")
    sc = list(R["scenarios"])
    Ps = sorted({int(x) for x in next(iter(next(iter(R["hold"].values())).values()))["held"]})
    w("\n## 같은 horizon k에서 비교: 예측을 P ms 동안 유지할 때의 NMSE [dB]\n")
    w("k ms 뒤를 학습한 모델의 예측을 k, k+1, …, k+P−1 ms 시점에 그대로 쓴다 (지연은 k가 정확히 보상한다고 가정). "
      "P = 1은 지금까지의 결과표와 같은 조건 (유지 없음).\n")
    for P in Ps:
        w(f"### P = {P} ms\n")
        w("| 방법 | " + " | ".join(f"k={k}" for k in R["config"]["ks"]) + " |")
        w("|---|" + "---|" * len(R["config"]["ks"]))
        for m in names:
            w(f"| {m} | " + " | ".join(
                (f"{v:.2f}" if (v := R['hold'][m][str(k)]['held'][str(P)]) is not None else "–") for k in R["config"]["ks"]) + " |")
        w("")
    POL = {"adaptive": "적응 k (에피소드마다 담당 구간 J 중심에 가장 가까운 k)", "global": "고정 k* (방법마다 val로 하나 선택)"}
    for pol, title in POL.items():
        w(f"\n## 유효 NMSE [dB] — {title}\n")
        w("| 방법 | " + " | ".join(sc) + " |")
        w("|---|" + "---|" * len(sc))
        for m in names:
            cell = lambda s: (f"{R['scenarios'][s][pol]['methods'][m]['nmse_db']:.2f}"
                              + (f" (k*={R['scenarios'][s][pol]['methods'][m]['k_star']})" if pol == "global" else ""))
            w(f"| {m} | " + " | ".join(cell(s) for s in sc) + " |")
        for p in props:
            cells = []
            for s in sc:
                M = R["scenarios"][s][pol]["methods"]
                b = min(a.baselines, key=lambda m: M[m]["nmse_db"])
                e = R["scenarios"][s][pol]["paired"][p][b]
                cells.append(f"{e['nmse_delta_db']:+.2f}{sig(*e['nmse_ci95'])} ({b})")
            w(f"| **Δ {p} − 최고 baseline** | " + " | ".join(cells) + " |")
        w("")
        for jj, snr in enumerate(a.snr_db):
            w(f"### 링크 적응 유효 처리율 [bit/s/Hz] — {title}, SNR = {snr:g} dB (괄호: 실패율)\n")
            w("| 방법 | " + " | ".join(sc) + " |")
            w("|---|" + "---|" * len(sc))
            w("| Perfect CSI (지연 없음) | " + " | ".join(f"{R['scenarios'][s]['perfect_la_throughput'][jj]:.3f}" for s in sc) + " |")
            for m in names:
                w(f"| {m} | " + " | ".join(
                    f"{R['scenarios'][s][pol]['methods'][m]['la_throughput'][jj]:.3f} ({100 * R['scenarios'][s][pol]['methods'][m]['la_bler'][jj]:.1f}%)"
                    for s in sc) + " |")
            for p in props:
                cells = []
                for s in sc:
                    M = R["scenarios"][s][pol]["methods"]
                    b = max(a.baselines, key=lambda m: M[m]["la_throughput"][jj])
                    e = R["scenarios"][s][pol]["paired"][p][b]
                    cells.append(f"{e['la_delta'][jj]:+.3f}{sig(e['la_ci95'][0][jj], e['la_ci95'][1][jj])} ({b})")
                w(f"| **Δ {p} − 최고 baseline** | " + " | ".join(cells) + " |")
            w("")
    open(a.md, "w", encoding="utf-8").write("\n".join(L))


if __name__ == "__main__":
    main()
