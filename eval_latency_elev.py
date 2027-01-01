"""
eval_latency_elev.py -- 고각별 지연 반영 성능 (재생성 없음): 1 ms 갱신, 예측 주기 P = 3 ms, 단말 1개 (full_U1)
===============================================================================
운용 (eval_latency_update.py의 full_U1과 같은 정의)
  지연 D = 왕복 전파 2τ_p(고각) + 단말 보고 τ_ue(1 ms) + 처리 L(3 ms),  담당 시점 J = {⌈D⌉, …, ⌈D⌉+P−1}, P = 3
  (bench_e2e_update: U=1, P=3에서 T_busy p99 2.83 ms ≤ 3 ms)
  BSC-UNet-P: 주기마다 모델 1회(k = J 중심에 가장 가까운 학습 horizon) + 1 ms마다 2차 외삽 비율 갱신
  BSC-UNet-P (유지): 같은 예측을 3 ms 유지 (비교용),  baseline: 시점 j마다 horizon j로 직접 다시 계산
고각 묶음 (v9b는 고각 10–90° 연속 sin sweep이므로 기존 에피소드를 split 구간별로 묶음)
  test + guard(test 경계 완충 구간, 학습 미사용): 12.5–14.5, 20.5–24.5, 40.5–44.5, 60.5–64.5, 81–83° (guard는 가장 가까운 test 구간에)
  val (참고): 30–35, 50–55, 70–75° -- val은 체크포인트·링크 적응 백오프 선택에 쓰였으므로 낙관적일 수 있음
지표: 묶음별 유효 NMSE (pooled), Δ(BSC-UNet-P 갱신 − 최고 baseline)와 에피소드 bootstrap 95% CI,
      링크 적응 유효 처리율 (SNR 10 dB, 백오프는 val 전체에서 방법별 선택)
출력: runs/latency_elev_v9b_kappa1.json, results_latency_elev.md
"""
import argparse
import json
import time

import numpy as np
import torch

from baselines import Baselines
from data import Split, Windows, rescale_doppler_rate
from eval_latency_aware import eff_nmse, j_mask, j_sets, la_eval, parse_scen
from eval_latency_update import collect
from eval_system_level import BASE_DEFAULT, FINAL_KS, V9B, load_ckpts

BANDS_TEST = [(12.5, 14.5), (20.5, 24.5), (40.5, 44.5), (60.5, 64.5), (81.0, 83.0)]
BANDS_VAL = [(30.0, 35.0), (50.0, 55.0), (70.0, 75.0)]
PROP_U, PROP_H = "BSC-UNet-P (1 ms 갱신)", "BSC-UNet-P (유지)"


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="full_U1:1:3:3:1", help="이름:왕복전파(0/1):L:P:τ_ue")
    ap.add_argument("--baselines", nargs="*", default=BASE_DEFAULT)
    ap.add_argument("--Tp", type=int, default=20)
    ap.add_argument("--win_stride", type=int, default=2)
    ap.add_argument("--snr_db", type=float, default=10.0)
    ap.add_argument("--la_margins", type=float, nargs="*", default=[x / 2 for x in range(0, 13)])
    ap.add_argument("--n_boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/latency_elev_v9b_kappa1.json")
    ap.add_argument("--md", default="results_latency_elev.md")
    a = ap.parse_args()
    dev, Tp, ks = "cuda", a.Tp, FINAL_KS
    sc = parse_scen(a.scenario)
    rng = np.random.default_rng(a.seed)
    t0 = time.time()
    sp = {s: Split(V9B, s, 25, dev) for s in ("train", "val", "test", "guard")}
    for s in sp.values():
        rescale_doppler_rate(s, 1.0)
    Js = {s: j_sets(sp[s], sc) for s in ("val", "test", "guard")}
    Jmax = max(max(max(J) for J in Js[s][0]) for s in Js)
    Jmax = max(Jmax, max(ks) + sc["P"] - 1)                  # 같은 k 표 (J = k..k+P-1)
    Tf = max(Jmax, sp["train"].Tf_file)
    ck = load_ckpts([f"BSC-UNet-P_k{k}=./runs/v9b_Tp20_bscP_kappa1_k{k}ms/best_G.pt:{k}" for k in ks], Tp, sp["train"].dt_ms, 0.5, dev)
    bl = Baselines(Tp, list(range(1, Jmax + 1)), sp["train"].dt_ms, dev).fit(Windows(sp["train"], Tp, Tf), Windows(sp["val"], Tp, Tf))
    print(f"load+fit {time.time()-t0:.1f}s  Jmax={Jmax}", flush=True)
    D = {s: collect(Windows(sp[s], Tp, Tf, a.win_stride), bl, ck, ks, a.baselines, Jmax, Tp) for s in ("val", "test", "guard")}
    print(f"collected " + ", ".join(f"{s} {len(D[s]['eid'])}" for s in D) + f" windows  {time.time()-t0:.1f}s", flush=True)

    METH = list(a.baselines) + [PROP_H, PROP_U]
    kad = lambda Jl, eid_: np.array([int(np.argmin([abs(k - np.mean(Jl[e])) for k in ks])) for e in eid_])

    def arrays(Dd, m, kidx):
        if m in a.baselines:
            i = a.baselines.index(m)
            return Dd["errB"][:, i], Dd["pgB"][:, :, i], Dd["agB"][:, :, i]
        t = "U" if "갱신" in m else "H"
        w_ = np.arange(len(kidx))
        return Dd["err" + t][w_, kidx], Dd["pg" + t][w_, :, kidx], Dd["ag" + t][w_, :, kidx]

    mar = np.asarray(a.la_margins)
    # 방법별 백오프: val 전체에서 선택 (모든 묶음에 같은 값)
    Jv = Js["val"][0]; mv = j_mask(D["val"]["eid"], Jv, Jmax); kv = kad(Jv, D["val"]["eid"])
    msel = {}
    for m in METH:
        _, pv, gv = arrays(D["val"], m, kv)
        tpv, _ = la_eval(pv, gv, mv, [a.snr_db], mar)
        msel[m] = int(np.argmax(tpv.mean(0)[0]))
    # 윈도우별 (num, den, 처리율), split별
    W = {}
    for s in ("val", "test", "guard"):
        Jl, rtt = Js[s]; eid = D[s]["eid"]; msk = j_mask(eid, Jl, Jmax); kk = kad(Jl, eid)
        W[s] = {"eid": eid, "elev": sp[s].meta["elevDeg"].astype(float), "rtt": rtt, "J": Jl, "k": kk, "m": {}}
        for m in METH:
            e_, pg, ag = arrays(D[s], m, kk)
            num, den = eff_nmse(e_, D[s]["den"], msk)
            tp, _ = la_eval(pg, ag, msk, [a.snr_db], mar)
            W[s]["m"][m] = (num, den, tp[:, 0, msel[m]])

    groups = []
    for lo, hi in BANDS_TEST:
        groups.append(dict(name=f"{lo:g}–{hi:g}°", src="test+guard", lo=lo, hi=hi, parts=[]))
    for lo, hi in BANDS_VAL:
        groups.append(dict(name=f"{lo:g}–{hi:g}° (val, 참고)", src="val", lo=lo, hi=hi, parts=[]))
    cen = np.array([(lo + hi) / 2 for lo, hi in BANDS_TEST])
    for s in ("test", "guard"):
        el = W[s]["elev"]
        for e in np.unique(W[s]["eid"]):
            g = int(np.argmin(np.abs(cen - el[e])))
            groups[g]["parts"].append((s, e))
    for s in ("val",):
        el = W[s]["elev"]
        for e in np.unique(W[s]["eid"]):
            for gi, (lo, hi) in enumerate(BANDS_VAL):
                if lo <= el[e] < hi:
                    groups[len(BANDS_TEST) + gi]["parts"].append((s, e))

    R = {"config": {**vars(a), "scenario_def": sc, "ks": ks, "Jmax": Jmax,
                    "la_margin_db": {m: float(mar[msel[m]]) for m in METH}}, "groups": []}
    for g in groups:
        if not g["parts"]:
            continue
        # 에피소드 단위 합 (num, den, 처리율 합, 윈도우 수)
        ep = {m: [] for m in METH}
        el, rt, Jr, kr = [], [], [], []
        for s, e in g["parts"]:
            w = W[s]["eid"] == e
            el.append(W[s]["elev"][e]); rt.append(W[s]["rtt"][e]); Jr += W[s]["J"][e]; kr.append(ks[int(W[s]["k"][w][0])])
            for m in METH:
                num, den, tp = W[s]["m"][m]
                ep[m].append((num[w].sum(), den[w].sum(), tp[w].sum(), w.sum()))
        ep = {m: np.array(v) for m, v in ep.items()}
        nm = lambda m, idx=slice(None): 10 * np.log10(ep[m][idx, 0].sum(-1) / ep[m][idx, 1].sum(-1))
        tpm = lambda m, idx=slice(None): ep[m][idx, 2].sum(-1) / ep[m][idx, 3].sum(-1)
        res = {"name": g["name"], "src": g["src"], "n_ep": len(g["parts"]), "n_win": int(ep[METH[0]][:, 3].sum()),
               "elev": [float(min(el)), float(max(el))], "rtt_ms": [float(min(rt)), float(max(rt))],
               "J": [int(min(Jr)), int(max(Jr))], "k_used": sorted(set(kr)),
               "nmse_db": {m: float(nm(m)) for m in METH}, "la_tp": {m: float(tpm(m)) for m in METH}}
        best = min(a.baselines, key=lambda m: res["nmse_db"][m])
        bestla = max(a.baselines, key=lambda m: res["la_tp"][m])
        sel = rng.integers(0, len(g["parts"]), (a.n_boot, len(g["parts"])))
        bs = nm(PROP_U, sel) - nm(best, sel)
        bl_ = tpm(PROP_U, sel) - tpm(bestla, sel)
        res.update(best=best, d_nmse=res["nmse_db"][PROP_U] - res["nmse_db"][best], d_nmse_ci=np.percentile(bs, [2.5, 97.5]).tolist(),
                   best_la=bestla, d_la=res["la_tp"][PROP_U] - res["la_tp"][bestla], d_la_ci=np.percentile(bl_, [2.5, 97.5]).tolist())
        R["groups"].append(res)
        print(f"{g['name']:>22s} n_ep={res['n_ep']:3d} RTT {res['rtt_ms'][0]:.1f}–{res['rtt_ms'][1]:.1f} J {res['J']} k {res['k_used']} | "
              f"갱신 {res['nmse_db'][PROP_U]:.2f}  유지 {res['nmse_db'][PROP_H]:.2f}  {best} {res['nmse_db'][best]:.2f}  Δ {res['d_nmse']:+.2f} "
              f"[{res['d_nmse_ci'][0]:+.2f},{res['d_nmse_ci'][1]:+.2f}] | LA {res['la_tp'][PROP_U]:.3f} vs {bestla} {res['la_tp'][bestla]:.3f}", flush=True)
    # ---- 같은 k (왕복지연 미고려, 지연은 k가 정확히 보상): J = {k, …, k+P−1}, P = 1 / 3, 모든 고각 묶음에 같은 k 모델
    R["same_k"] = {}
    for P in (1, sc["P"]):
        for ki, k in enumerate(ks):
            per = {}
            for s in ("val", "test", "guard"):
                eid = D[s]["eid"]
                msk = np.zeros((len(eid), Jmax), bool); msk[:, k - 1:k - 1 + P] = True
                kidx = np.full(len(eid), ki)
                per[s] = {m: eff_nmse(arrays(D[s], m, kidx)[0], D[s]["den"], msk) for m in METH}
            for g in groups:
                if not g["parts"]:
                    continue
                ep = {m: np.array([(per[s][m][0][D[s]["eid"] == e].sum(), per[s][m][1][D[s]["eid"] == e].sum())
                                   for s, e in g["parts"]]) for m in METH}
                nm = lambda m, idx=slice(None): 10 * np.log10(ep[m][idx, 0].sum(-1) / ep[m][idx, 1].sum(-1))
                vals = {m: float(nm(m)) for m in METH}
                best = min(a.baselines, key=lambda m: vals[m])
                sel = rng.integers(0, len(g["parts"]), (a.n_boot, len(g["parts"])))
                bs = nm(PROP_U, sel) - nm(best, sel)
                R["same_k"].setdefault(str(P), {}).setdefault(g["name"], {})[str(k)] = {
                    "nmse_db": vals, "best": best, "d": vals[PROP_U] - vals[best], "d_ci": np.percentile(bs, [2.5, 97.5]).tolist()}
        print(f"[same_k P={P}] " + " | ".join(
            f"{gn}: " + " ".join(f"k{k}:{v['nmse_db'][PROP_U]:.1f}({v['d']:+.1f})" for k, v in d.items())
            for gn, d in R["same_k"][str(P)].items()), flush=True)
    json.dump(R, open(a.out, "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    write_md(R, a, METH)
    print(f"Saved {a.out}, {a.md}")


def write_md(R, a, METH):
    L = []
    w = L.append
    sc = R["config"]["scenario_def"]
    w("# 고각별 지연 반영 성능 — 1 ms 갱신, 예측 주기 P = 3 ms, 단말 1개\n")
    w(f"지연 D = 왕복 전파 2τ_p(고각) + 단말 보고 {sc['ue']:g} ms + 처리 {sc['L']:g} ms, 담당 시점 J = {{⌈D⌉, …, ⌈D⌉+{sc['P']-1}}}. "
      "BSC-UNet-P: 3 ms마다 모델 1회 + 1 ms마다 2차 외삽 비율 갱신 (재학습 없음). baseline: 시점마다 직접 재계산. "
      "test 묶음에는 같은 구간 경계의 guard 에피소드(학습 미사용)를 합쳤다. val 묶음은 체크포인트·백오프 선택에 쓰였으므로 참고용. "
      f"* = 에피소드 bootstrap 95% CI가 0을 포함하지 않음. 링크 적응: SNR {a.snr_db:g} dB, 백오프는 val 전체에서 방법별 선택.\n")
    w("## 묶음 정보와 핵심 비교\n")
    w("| 고각 묶음 | 에피소드 | 왕복지연 [ms] | 담당 시점 J [ms] | 사용 k | 1 ms 갱신 | 유지 | 최고 baseline | Δ 갱신 − baseline [dB] | 처리율 갱신 / baseline |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for g in R["groups"]:
        st = "*" if (g["d_nmse_ci"][0] > 0 or g["d_nmse_ci"][1] < 0) else ""
        sl = "*" if (g["d_la_ci"][0] > 0 or g["d_la_ci"][1] < 0) else ""
        w(f"| {g['name']} | {g['n_ep']} | {g['rtt_ms'][0]:.1f}–{g['rtt_ms'][1]:.1f} | {g['J'][0]}–{g['J'][1]} | {','.join(map(str, g['k_used']))} | "
          f"{g['nmse_db'][PROP_U]:.2f} | {g['nmse_db'][PROP_H]:.2f} | {g['nmse_db'][g['best']]:.2f} ({g['best']}) | "
          f"{g['d_nmse']:+.2f}{st} [{g['d_nmse_ci'][0]:+.2f}, {g['d_nmse_ci'][1]:+.2f}] | "
          f"{g['la_tp'][PROP_U]:.3f} / {g['la_tp'][g['best_la']]:.3f} ({g['d_la']:+.3f}{sl}) |")
    w("\n## 모든 방법: 유효 NMSE [dB]\n")
    w("| 방법 | " + " | ".join(g["name"] for g in R["groups"]) + " |")
    w("|---|" + "---|" * len(R["groups"]))
    for m in METH:
        w(f"| {m} | " + " | ".join(f"{g['nmse_db'][m]:.2f}" for g in R["groups"]) + " |")
    w(f"\n## 모든 방법: 링크 적응 유효 처리율 [bit/s/Hz], SNR {a.snr_db:g} dB\n")
    w("| 방법 | " + " | ".join(g["name"] for g in R["groups"]) + " |")
    w("|---|" + "---|" * len(R["groups"]))
    for m in METH:
        w(f"| {m} | " + " | ".join(f"{g['la_tp'][m]:.3f}" for g in R["groups"]) + " |")
    for P, d in R.get("same_k", {}).items():
        ks_ = list(next(iter(d.values())).keys())
        w(f"\n## 같은 k (왕복지연 미고려, 지연은 k가 정확히 보상), P = {P} ms, J = {{k, …, k+{int(P)-1}}}: NMSE [dB]\n")
        w("셀: BSC-UNet-P" + (" (1 ms 갱신)" if int(P) > 1 else "") + " / 최고 baseline (Δ, * = 95% CI가 0 미포함)\n")
        w("| 고각 묶음 | " + " | ".join(f"k={k}" for k in ks_) + " |")
        w("|---|" + "---|" * len(ks_))
        for gn, row in d.items():
            cells = []
            for k in ks_:
                v = row[k]
                st = "*" if (v["d_ci"][0] > 0 or v["d_ci"][1] < 0) else ""
                cells.append(f"{v['nmse_db'][PROP_U]:.2f} / {v['nmse_db'][v['best']]:.2f} ({v['d']:+.2f}{st})")
            w(f"| {gn} | " + " | ".join(cells) + " |")
        w("\n최고 baseline: " + "; ".join(f"{gn}: " + ",".join(sorted({row[k]['best'] for k in ks_})) for gn, row in d.items()))
    open(a.md, "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
