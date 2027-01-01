"""
eval_system_level.py -- 예측 CSI의 시스템 수준 지표 (NMSE 보완): 빔포밍 이득, 단일 사용자 MRT 전송률, ZF 다중 사용자 합 전송률 (SNR별)
===============================================================================
학습된 모델·baseline의 test 예측값 ĥ(k)를 그대로 써서, 위성이 예측 CSI로 프리코딩했을 때 실제 채널 h(k)에서 얻는 성능을 계산한다.
evaluate.py와 같은 데이터 처리(같은 split·κ·Doppler 잔차 회전 제거·고정 시드 관측 잡음)와 같은 baseline 적합을 쓴다.

채널·SNR 정의 (부반송파 하나, 위성 N = 256 소자, 단말 단일 안테나, 수신 y = hᵀx + n, n ~ CN(0, 1))
  - 대규모 이득 정규화: 윈도우별 β = (1/(S·T_p)) Σ ||h_clean(t)||² (history 구간, 인과적), g = h/√β, ĝ = ĥ/√β
    -> 완전 CSI MRT의 평균 수신 SNR = ρ (전력 제어로 경로 손실을 보상한 것과 같음). ρ를 SNR [dB]로 스윕.
  - 빔포밍 이득 (정규화, 완전 CSI = 0 dB):  η = |ĥᴴh|² / (||ĥ||²·||h||²),  보고값 10·log10(Σ|ĥᴴh|²/||ĥ||² / Σ||h||²) (pooled)
  - 단일 사용자 MRT:  w = ĥ*/||ĥ||,  R_SU = log2(1 + ρ·|gᵀw|²)  [bit/s/Hz], 윈도우·부반송파 평균
  - ZF 다중 사용자 (K명, 같은 부반송파):  Ĝ = [ĝ_1ᵀ; …; ĝ_Kᵀ] (K×N),  W = Ĝᴴ(ĜĜᴴ)⁻¹, 열 정규화, 사용자당 전력 ρ/K
      SINR_k = (ρ/K)|g_kᵀw_k|² / (1 + (ρ/K) Σ_{j≠k} |g_kᵀw_j|²),  R_sum = Σ_k log2(1 + SINR_k), 그룹·부반송파 평균
    사용자 그룹: 서로 다른 에피소드(다른 단말)의 윈도우 K개를 무작위로 묶고, 위성이 이미 가진 마지막 관측(잡음 포함)의
    채널 상관 |ĥ_iᴴĥ_j|/(||ĥ_i||·||ĥ_j||)(부반송파 평균)이 corr_thr 미만인 그룹만 사용 (준직교 사용자 선택, 인과적).
    같은 그룹을 모든 방법·모든 k에 공통으로 사용 (짝지은 비교).
  - Perfect CSI(ĥ = h)는 상한, Persistence(마지막 관측 그대로)는 오래된 CSI.
  - 링크 적응 (MCS 선택) 유효 처리율: 위성이 예측 채널로 k 뒤의 수신 SNR을 예측해 MCS를 고르고, 실제 SNR이 그 MCS의 문턱보다
    낮으면 전송 실패 (처리율 0).  예측 SNR γ̂ = ρ·||ĝ||² (MRT, w = ĥ*/||ĥ||),  실제 SNR γ = ρ·|gᵀw|²
      MCS = 3GPP TS 38.214 CQI 표 1 (Table 5.2.2.1-2)의 15단계 스펙트럼 효율, 10% BLER AWGN SNR 문턱 (CQI_THR_DB, 문헌의 대표값)
      선택: γ̂ − δ ≥ 문턱인 최고 MCS (없으면 전송 안 함),  처리율 = SE·1[γ ≥ 문턱]  (문턱 모형, 부반송파 표본 = 자원 블록 하나)
      백오프 δ (외부 루프 링크 적응의 고정 여유): 방법·k·SNR마다 val split에서 평균 처리율이 최대인 δ ∈ --la_margins를 골라 test에 적용
      (누수 없음). δ = 0 결과도 함께 저장. 진폭(페이딩) 예측 오차가 처리율과 실패율로 직접 나타난다.

통계: 제안(ckpt) − 각 baseline 전송률 차이의 95% 신뢰구간
  SU·링크 적응: 에피소드 bootstrap (윈도우 평균 -> 에피소드 평균, evaluate.py의 NMSE와 같은 단위),  MU: 사용자 그룹 bootstrap.

출력: --out JSON (모든 SNR·k·방법), --md 요약 표 (빔포밍 이득 / SU 전송률 / ZF 합 전송률 / 링크 적응 유효 처리율·실패율)

Usage (최종 구성: v9b, κ = 1, BSC-UNet-P, k = 1–16):
  python eval_system_level.py --preset final
  python eval_system_level.py --data_root <v9b> --doppler_rate_kappa 1 --ckpt BSC-UNet-P_k1=runs/.../best_G.pt:1 ...
"""
import argparse
import json
import math
import time

import numpy as np
import torch

from baselines import Baselines
from csi_models import build_model_from_state_dict
from data import Split, Windows, from_model_out, rescale_doppler_rate, to_model_io

V9B = "./csi_dataset_FDD_DL_Kaband_Urban_SCS60kHz_dt1ms_v9b"
FINAL_KS = [1, 2, 4, 8, 12, 16]
BASE_DEFAULT = ["Persistence", "LMMSE", "Kalman", "LinReg_eig", "Poly2_blind", "BeamLinReg", "ManifoldLinReg"]   # 표 1과 같은 7종
C64, C128 = torch.complex64, torch.complex128
CQI_SE = np.array([0.1523, 0.2344, 0.3770, 0.6016, 0.8770, 1.1758, 1.4766, 1.9141, 2.4063, 2.7305, 3.3223, 3.9023,
                   4.5234, 5.1152, 5.5547])                              # TS 38.214 Table 5.2.2.1-2 (CQI 1–15) [bit/s/Hz]
CQI_THR_DB = np.array([-6.7, -4.7, -2.3, 0.2, 2.4, 4.3, 5.9, 8.1, 10.3, 11.7, 14.1, 16.3, 18.7, 21.0, 22.7])  # 10% BLER AWGN


def load_ckpts(specs, Tp, dt_ms, dropout, dev):
    """NAME=PATH:K_MS -> [(name, model, k_steps)]. 딥러닝 baseline은 NAME=dl:<model>:PATH:K_MS (evaluate.py와 같은 형식)."""
    out = []
    for spec in specs:
        name, rest = spec.split("=", 1); path, kms = rest.rsplit(":", 1)
        if path.startswith("dl:"):
            from models_dl import build_model
            _, mname, path = path.split(":", 2)
            sd = torch.load(path, map_location=dev, weights_only=True)
            G = build_model(mname, Tp).to(dev)
        else:
            sd = torch.load(path, map_location=dev, weights_only=True)
            G = build_model_from_state_dict(sd, Tp, dropout=dropout).to(dev)
        G.load_state_dict(sd); G.eval()
        out.append((name, G, int(round(float(kms) / dt_ms))))
    return out


def model_family(name):
    """'BSC-UNet-P_k4' -> 'BSC-UNet-P' (k별 체크포인트를 한 방법으로 묶어 표시)."""
    return name.rsplit("_k", 1)[0] if "_k" in name else name


@torch.no_grad()
def collect(Wev, bl, ck, ks, base_names):
    """평가 윈도우마다 정답·예측·β·마지막 관측을 모은다 (CPU complex64).
    Returns true[k] (Nw,S,N), pred[method][k] (Nw,S,N), beta (Nw,), last (Nw,S,N), eid (Nw,)."""
    true = {k: [] for k in ks}
    pred = {}
    beta, last, eid = [], [], []
    for d in Wev.eval_batches(16, want_clean_hist=True):
        B, S = d["hist_n"].shape[:2]
        beta.append((d["hist"].to(C128).abs() ** 2).sum(-1).mean(dim=(1, 2)).cpu())
        last.append(d["hist_n"][:, :, -1].to(C64).cpu())
        eid.append(d["e"].cpu())
        for j, k in enumerate(ks):
            true[k].append(d["fut"][:, :, k - 1].to(C64).cpu())
        P = bl.predict(d)
        for m in base_names:
            for j, k in enumerate(ks):
                pred.setdefault(m, {}).setdefault(k, []).append(P[m][:, :, j].to(C64).cpu())
        for name, G, kc in ck:
            x, _ = to_model_io(d, kc)
            pred.setdefault(model_family(name), {}).setdefault(kc, []).append(from_model_out(G(x), B, S).to(C64).cpu())
    cat = lambda L: torch.cat(L)
    true = {k: cat(v) for k, v in true.items()}
    pred = {m: {k: cat(v) for k, v in byk.items()} for m, byk in pred.items()}
    pred = {"Perfect CSI": dict(true), **pred}
    return true, pred, torch.cat(beta), torch.cat(last), torch.cat(eid).numpy()


def bf_metrics(h, hh, beta, snr_lin, dev, chunk=256):
    """h, hh (Nw,S,N) 정답·예측, beta (Nw,). Returns pooled 빔포밍 이득 [dB], 평균 η, NMSE [dB], 윈도우별 SU 전송률 (Nw, n_snr)."""
    num_bf = den_bf = err = 0.0
    eta_sum = 0.0; cnt = 0
    su = []
    rho = torch.as_tensor(snr_lin, device=dev, dtype=torch.float64)
    for s in range(0, len(h), chunk):
        g = h[s:s + chunk].to(dev, C128); gh = hh[s:s + chunk].to(dev, C128)
        b = beta[s:s + chunk].to(dev, torch.float64)
        ip = (gh.conj() * g).sum(-1).abs() ** 2                           # |ĥᴴh|² (Nc,S)
        nh = (gh.abs() ** 2).sum(-1).clamp_min(1e-30)                      # ||ĥ||²
        nt = (g.abs() ** 2).sum(-1)                                        # ||h||²
        num_bf += float((ip / nh).sum()); den_bf += float(nt.sum())
        eta_sum += float((ip / (nh * nt.clamp_min(1e-30))).sum()); cnt += ip.numel()
        err += float(((gh - g).abs() ** 2).sum())
        gain = ip / nh / b[:, None]                                        # |gᵀw|², w = ĥ*/||ĥ||, g = h/√β
        su.append(torch.log2(1 + gain[..., None] * rho).mean(1).cpu())     # (Nc, n_snr) 부반송파 평균
    nmse = 10 * math.log10(err / den_bf) if err > 0 else None               # Perfect CSI: 오차 0
    return 10 * math.log10(num_bf / den_bf), eta_sum / cnt, nmse, torch.cat(su).numpy()


def la_gains(h, hh, beta, dev, chunk=256):
    """링크 적응용 정규화 이득 (Nw,S): 예측 ||ĝ||², 실제 |gᵀw|² (w = ĥ*/||ĥ||)."""
    pg, ag = [], []
    for s in range(0, len(h), chunk):
        g = h[s:s + chunk].to(dev, C128); gh = hh[s:s + chunk].to(dev, C128)
        b = beta[s:s + chunk].to(dev, torch.float64)[:, None]
        nh = (gh.abs() ** 2).sum(-1).clamp_min(1e-30)
        pg.append((nh / b).cpu()); ag.append(((gh.conj() * g).sum(-1).abs() ** 2 / nh / b).cpu())
    return torch.cat(pg).numpy(), torch.cat(ag).numpy()


def la_throughput(pg, ag, snr_db, margins):
    """pg, ag (Nw,S) -> 윈도우별 유효 처리율 (Nw, n_snr, n_mar), 실패율 (n_snr, n_mar), 전송 시도율 (n_snr, n_mar)."""
    sn = np.asarray(snr_db)[None, None, :, None]; mg = np.asarray(margins)[None, None, None, :]
    g_hat = sn + 10 * np.log10(np.maximum(pg, 1e-30))[..., None, None] - mg      # 예측 SNR − 백오프 [dB]
    g_act = sn + 10 * np.log10(np.maximum(ag, 1e-30))[..., None, None] + 0 * mg  # 실제 SNR [dB]
    idx = np.searchsorted(CQI_THR_DB, g_hat, side="right") - 1                   # 선택 MCS (−1 = 전송 안 함)
    tx = idx >= 0
    ic = np.clip(idx, 0, len(CQI_SE) - 1)
    ok = tx & (g_act >= CQI_THR_DB[ic])
    tp = np.where(ok, CQI_SE[ic], 0.0)                                            # (Nw,S,n_snr,n_mar)
    n_tx = tx.sum(axis=(0, 1))
    bler = np.where(n_tx > 0, (tx & ~ok).sum(axis=(0, 1)) / np.maximum(n_tx, 1), 0.0)
    return tp.mean(1), bler, tx.mean(axis=(0, 1))


@torch.no_grad()
def collect_gains(W, bl, ck, ks, base_names, dev):
    """val 등 백오프 선택용: 배치마다 링크 적응 이득만 계산해 모은다 (전체 예측을 저장하지 않음). gains[m][k] = (pg, ag)."""
    acc = {}
    for d in W.eval_batches(16, want_clean_hist=True):
        B, S = d["hist_n"].shape[:2]
        beta = (d["hist"].to(C128).abs() ** 2).sum(-1).mean(dim=(1, 2))
        P = bl.predict(d)
        items = [("Perfect CSI", k, d["fut"][:, :, k - 1]) for k in ks]
        items += [(m, k, P[m][:, :, j]) for m in base_names for j, k in enumerate(ks)]
        for name, G, kc in ck:
            x, _ = to_model_io(d, kc)
            items.append((model_family(name), kc, from_model_out(G(x), B, S)))
        for m, k, hh in items:
            pg, ag = la_gains(d["fut"][:, :, k - 1], hh, beta, dev)
            e = acc.setdefault(m, {}).setdefault(k, ([], []))
            e[0].append(pg); e[1].append(ag)
    return {m: {k: (np.concatenate(v[0]), np.concatenate(v[1])) for k, v in byk.items()} for m, byk in acc.items()}


def make_groups(last, eid, K, n_groups, corr_thr, rng):
    """서로 다른 에피소드의 윈도우 K개, 마지막 관측 기준 쌍별 채널 상관 < corr_thr인 그룹 n_groups개 (Ng, K) 윈도우 번호."""
    u = last.to("cuda", C128)
    u = u / (u.abs() ** 2).sum(-1, keepdim=True).sqrt().clamp_min(1e-30)    # (Nw,S,N) 단위 벡터
    Call = sum((u[:, s] @ u[:, s].conj().T).abs() for s in range(u.shape[1])) / u.shape[1]   # (Nw,Nw) 부반송파 평균 상관
    Call = Call.cpu()
    by_ep = {e: np.where(eid == e)[0] for e in np.unique(eid)}
    eps = np.array(sorted(by_ep))
    assert len(eps) >= K, f"에피소드 {len(eps)}개 < K={K}"
    Cn = Call.numpy()
    groups, tries = [], 0
    while len(groups) < n_groups and tries < 50 * n_groups:
        # 무작위 순서의 에피소드를 차례로 보며, 이미 고른 사용자 모두와 상관 < corr_thr인 윈도우만 추가 (탐욕적 준직교 선택)
        tries += 1
        g = []
        for e in rng.permutation(eps):
            c = rng.choice(by_ep[e])
            if all(Cn[c, j] < corr_thr for j in g):
                g.append(c)
                if len(g) == K:
                    groups.append(g); break
    if len(groups) < n_groups:
        print(f"  [경고] K={K}: corr<{corr_thr} 그룹 {len(groups)}개만 찾음")
    return np.array(groups[:n_groups], dtype=np.int64).reshape(-1, K)


def zf_sum_rate(h, hh, beta, groups, snr_lin, dev, chunk=128):
    """그룹별 ZF 합 전송률 (Ng, n_snr), 부반송파 평균. 예측 Ĝ로 ZF 프리코더, 실제 G로 SINR."""
    K = groups.shape[1]
    rho = torch.as_tensor(snr_lin, device=dev, dtype=torch.float64)
    out = []
    eye = torch.eye(K, device=dev, dtype=C128)
    for s in range(0, len(groups), chunk):
        idx = torch.from_numpy(groups[s:s + chunk])
        sb = beta[idx].to(dev, torch.float64).sqrt()[:, :, None, None]           # (Ng,K,1,1)
        G = (h[idx].to(dev, C128) / sb).transpose(1, 2)                           # (Ng,S,K,N) 실제 (정규화)
        Gh = (hh[idx].to(dev, C128) / sb).transpose(1, 2)                         # 예측
        M = Gh @ Gh.conj().transpose(-1, -2)                                      # (Ng,S,K,K)
        load = 1e-9 * M.diagonal(dim1=-2, dim2=-1).real.mean(-1).clamp_min(1e-30)  # 수치 안정용 미소 대각 적재
        M = M + load[..., None, None] * eye
        W = torch.linalg.solve(M, Gh).conj().transpose(-1, -2)                    # (Ng,S,N,K) = Ĝᴴ(ĜĜᴴ)⁻¹
        W = W / (W.abs() ** 2).sum(-2, keepdim=True).sqrt().clamp_min(1e-30)      # 열(사용자 빔) 정규화
        A = (G @ W).abs() ** 2                                                    # (Ng,S,K,K) |g_kᵀw_j|²
        sig = A.diagonal(dim1=-2, dim2=-1)                                        # (Ng,S,K)
        itf = A.sum(-1) - sig
        r = rho / K
        sinr = r * sig[..., None] / (1 + r * itf[..., None])                     # (Ng,S,K,n_snr)
        out.append(torch.log2(1 + sinr).sum(2).mean(1).cpu())                     # (Ng, n_snr)
    return torch.cat(out).numpy()


def boot_ci(diff_units, n_boot, rng):
    """단위(에피소드 또는 그룹)별 차이 (U, n_snr) -> 평균 차이와 95% CI (n_snr,)."""
    U = len(diff_units)
    sel = rng.integers(0, U, (n_boot, U))
    bs = diff_units[sel].mean(1)                                               # (n_boot, n_snr)
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    return diff_units.mean(0), lo, hi


def ep_mean(per_win, eid):
    """윈도우별 값 (Nw, n_snr) -> 에피소드 평균 (E', n_snr)."""
    eps = np.unique(eid)
    return np.stack([per_win[eid == e].mean(0) for e in eps])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=["final"], default=None,
                    help="final: v9b, κ = 1, BSC-UNet-P (runs/v9b_Tp20_bscP_kappa1_k{K}ms), k = 1, 2, 4, 8, 12, 16")
    ap.add_argument("--data_root", default=None)
    ap.add_argument("--split", default="test", choices=["test", "guard", "val"])
    ap.add_argument("--ckpt", action="append", default=[], help="NAME_k{K}=PATH:K_MS (여러 번). NAME이 같은 k별 체크포인트는 한 방법으로 묶임")
    ap.add_argument("--baselines", nargs="*", default=BASE_DEFAULT)
    ap.add_argument("--Tp", type=int, default=20)
    ap.add_argument("--doppler_rate_kappa", type=float, default=None)
    ap.add_argument("--poly_tau", type=float, default=None)
    ap.add_argument("--sc_stride", type=int, default=25)
    ap.add_argument("--win_stride", type=int, default=5, help="평가 윈도우 간격 (인접 윈도우는 거의 같은 채널이라 간격을 두어 메모리 절약)")
    ap.add_argument("--dropout", type=float, default=0.5)
    ap.add_argument("--snr_db", type=float, nargs="*", default=list(range(-10, 31, 5)))
    ap.add_argument("--users", type=int, nargs="*", default=[2, 4],
                    help="ZF 동시 사용자 수 K (v9b test는 단말 고각이 5개 구간에 몰려 있고 방위각이 고정이라 상관 < 0.5인 단말은 최대 5명)")
    ap.add_argument("--n_groups", type=int, default=2000)
    ap.add_argument("--corr_thr", type=float, default=0.5)
    ap.add_argument("--n_boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--md_snr", type=float, nargs="*", default=[0, 10, 20], help="요약 표에 넣을 SNR [dB]")
    ap.add_argument("--la_margins", type=float, nargs="*", default=[x / 2 for x in range(0, 13)],
                    help="링크 적응 백오프 후보 δ [dB] (val에서 방법·k·SNR별 선택)")
    ap.add_argument("--no_la", action="store_true", help="링크 적응 평가 생략")
    ap.add_argument("--out", default=None)
    ap.add_argument("--md", default=None)
    a = ap.parse_args()
    if a.preset == "final":
        a.data_root = a.data_root or V9B
        a.doppler_rate_kappa = 1.0 if a.doppler_rate_kappa is None else a.doppler_rate_kappa
        a.ckpt = a.ckpt or [f"BSC-UNet-P_k{k}=./runs/v9b_Tp20_bscP_kappa1_k{k}ms/best_G.pt:{k}" for k in FINAL_KS]
        a.out = a.out or f"runs/syslevel_v9b_kappa1_{a.split}.json"
        a.md = a.md or f"results_system_level_{a.split}.md"
    assert a.data_root and a.ckpt, "--preset final 또는 --data_root와 --ckpt 지정"
    a.out = a.out or f"runs/syslevel_{a.split}.json"
    dev = "cuda"
    rng = np.random.default_rng(a.seed)
    t0 = time.time()
    tr, va, ev = (Split(a.data_root, s, a.sc_stride, dev) for s in ("train", "val", a.split))
    if a.doppler_rate_kappa is not None:
        for sp in (tr, va, ev):
            rescale_doppler_rate(sp, a.doppler_rate_kappa)
    Tp = a.Tp
    ck = load_ckpts(a.ckpt, Tp, tr.dt_ms, a.dropout, dev)
    ks = sorted({c[2] for c in ck})
    Tf = max(max(ks), tr.Tf_file)
    Wtr, Wva = Windows(tr, Tp, Tf), Windows(va, Tp, Tf)
    Wev = Windows(ev, Tp, Tf, a.win_stride)
    bl = Baselines(Tp, ks, tr.dt_ms, dev, poly_tau=a.poly_tau).fit(Wtr, Wva)
    print(f"split={a.split} windows={len(Wev)} (stride {a.win_stride}) ks={ks}  load+fit {time.time()-t0:.1f}s", flush=True)

    t0 = time.time()
    true, pred, beta, last, eid = collect(Wev, bl, ck, ks, a.baselines)
    methods = list(pred)
    props = [m for m in methods if m not in a.baselines and m != "Perfect CSI"]
    print(f"collected {len(eid)} windows, methods={methods}  {time.time()-t0:.1f}s", flush=True)

    snr_lin = 10 ** (np.asarray(a.snr_db) / 10)
    mar = np.asarray(a.la_margins)
    if not a.no_la:                                                          # 링크 적응 백오프는 val에서 선택
        t1 = time.time()
        gv = collect_gains(Windows(va, Tp, Tf, a.win_stride), bl, ck, ks, a.baselines, dev)
        mar_sel = {m: {k: mar[np.argmax(la_throughput(*gv[m][k], a.snr_db, mar)[0].mean(0), axis=1)] for k in byk}
                   for m, byk in gv.items()}
        print(f"  링크 적응 백오프 선택 (val) {time.time()-t1:.1f}s", flush=True)
    groups = {K: make_groups(last, eid, K, a.n_groups, a.corr_thr, rng) for K in a.users}
    groups = {K: g for K, g in groups.items() if len(g)}                     # 그룹을 못 찾은 K는 제외
    for K, g in groups.items():
        print(f"  ZF K={K}: {len(g)} groups (corr<{a.corr_thr})", flush=True)

    R = {"config": {**vars(a), "Tp": Tp, "ks": ks, "n_windows": int(len(eid)),
                    "n_groups_found": {str(K): int(len(g)) for K, g in groups.items()}},
         "snr_db": list(a.snr_db), "results": {}, "paired": {}}
    t0 = time.time()
    for k in ks:
        Rk = R["results"][str(k)] = {}
        su_w, mu_g, la_w = {}, {}, {}
        for m in methods:
            if k not in pred[m]:
                continue
            bfg, eta, nmse, su = bf_metrics(true[k], pred[m][k], beta, snr_lin, dev)
            su_w[m] = su
            Rk[m] = {"nmse_db": nmse, "bf_gain_db": bfg, "bf_eta_mean": eta, "su_mrt_rate": su.mean(0).tolist(), "zf_sum_rate": {}}
            for K, g in groups.items():
                if len(g):
                    mu = zf_sum_rate(true[k], pred[m][k], beta, g, snr_lin, dev)
                    mu_g[(m, K)] = mu
                    Rk[m]["zf_sum_rate"][str(K)] = mu.mean(0).tolist()
            if not a.no_la:
                tp, bler, txr = la_throughput(*la_gains(true[k], pred[m][k], beta, dev), a.snr_db, mar)
                msel = mar_sel[m][k]                                                  # (n_snr,) val에서 고른 δ
                jm = np.searchsorted(mar, msel)
                ar = np.arange(len(a.snr_db))
                la_w[m] = tp[:, ar, jm]                                               # (Nw, n_snr)
                Rk[m]["la"] = {"throughput": la_w[m].mean(0).tolist(), "bler": bler[ar, jm].tolist(),
                               "tx_rate": txr[ar, jm].tolist(), "margin_db": msel.tolist(),
                               "throughput_margin0": tp[:, :, 0].mean(0).tolist(), "bler_margin0": bler[:, 0].tolist()}
        for p in props:
            if p not in su_w:
                continue
            for m in [x for x in a.baselines if x in su_w]:
                d_su = boot_ci(ep_mean(su_w[p] - su_w[m], eid), a.n_boot, rng)
                ent = {"su_mrt": {"delta": d_su[0].tolist(), "ci95": [d_su[1].tolist(), d_su[2].tolist()]}, "zf": {}}
                for K in groups:
                    if (p, K) in mu_g:
                        d_mu = boot_ci(mu_g[(p, K)] - mu_g[(m, K)], a.n_boot, rng)
                        ent["zf"][str(K)] = {"delta": d_mu[0].tolist(), "ci95": [d_mu[1].tolist(), d_mu[2].tolist()]}
                if p in la_w and m in la_w:
                    d_la = boot_ci(ep_mean(la_w[p] - la_w[m], eid), a.n_boot, rng)
                    ent["la"] = {"delta": d_la[0].tolist(), "ci95": [d_la[1].tolist(), d_la[2].tolist()]}
                R["paired"].setdefault(p, {}).setdefault(str(k), {})[m] = ent
        line = "  ".join(f"{m}:{Rk[m]['bf_gain_db']:+.2f}" for m in Rk)
        print(f"k={k}: 빔포밍 이득 [dB]  {line}", flush=True)
    print(f"metrics {time.time()-t0:.1f}s")
    json.dump(R, open(a.out, "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    print(f"Saved {a.out}")
    if a.md:
        write_md(R, a, ks, methods, props, groups)
        print(f"Saved {a.md}")


def write_md(R, a, ks, methods, props, groups):
    snr = R["snr_db"]
    cols = [snr.index(s) for s in a.md_snr if s in snr]
    L = []; w = L.append
    def val(k, m, key, j, K=None):
        r = R["results"][str(k)][m]
        return r["la"]["throughput"][j] if key == "la" else (r[key][j] if K is None else r[key][str(K)][j])
    best = lambda k, key, j, K=None: max((m for m in a.baselines if m in R["results"][str(k)]),
                                         key=lambda m: val(k, m, key, j, K))
    w(f"# 시스템 수준 지표 — {a.split}\n")
    w(f"데이터 {a.data_root}, κ = {a.doppler_rate_kappa}, T_p = {a.Tp}, 평가 윈도우 {R['config']['n_windows']}개 (간격 {a.win_stride}). "
      "위성 16×16 UPA, 단말 단일 안테나, 부반송파별 프리코딩. 채널은 윈도우별 대규모 이득 β로 정규화해 완전 CSI MRT의 평균 수신 SNR = ρ. "
      "Perfect CSI = 상한, Persistence = 마지막 관측(오래된 CSI). ZF 그룹은 서로 다른 단말 K명, 마지막 관측 기준 쌍별 채널 상관 "
      f"< {a.corr_thr}, {a.n_groups}개 그룹을 모든 방법·k에 공통 사용. * = 95% bootstrap 신뢰구간이 0을 포함하지 않음 "
      "(SU: 에피소드 단위, ZF: 그룹 단위).\n")
    w("## 표 A. 정규화 빔포밍 이득 [dB] (완전 CSI = 0 dB, 높을수록 좋음)\n")
    w("| 방법 | " + " | ".join(f"k={k}" for k in ks) + " |")
    w("|---|" + "---|" * len(ks))
    for m in methods:
        w(f"| {m} | " + " | ".join(f"{R['results'][str(k)][m]['bf_gain_db']:.2f}" if m in R["results"][str(k)] else "–" for k in ks) + " |")
    w("")

    def rate_table(title, key, K=None):
        w(title + "\n")
        for j in cols:
            w(f"### SNR = {snr[j]:g} dB\n")
            w("| 방법 | " + " | ".join(f"k={k}" for k in ks) + " |")
            w("|---|" + "---|" * len(ks))
            get = lambda k, m: val(k, m, key, j, K)
            for m in methods:
                w(f"| {m} | " + " | ".join(f"{get(k, m):.3f}" if m in R["results"][str(k)] else "–" for k in ks) + " |")
            for p in props:
                cells = []
                for k in ks:
                    if p not in R["results"][str(k)]:
                        cells.append("–"); continue
                    b = best(k, key, j, K)
                    e = R["paired"][p][str(k)][b]
                    e = e["la"] if key == "la" else (e["su_mrt"] if K is None else e["zf"][str(K)])
                    d, lo, hi = e["delta"][j], e["ci95"][0][j], e["ci95"][1][j]
                    s = "*" if lo > 0 or hi < 0 else ""
                    cells.append(f"{d:+.3f}{s} ({b})")
                w(f"| Δ {p} − 최고 baseline | " + " | ".join(cells) + " |")
                w(f"| {p} / Perfect CSI | " + " | ".join(
                    f"{100 * get(k, p) / get(k, 'Perfect CSI'):.1f}%" if p in R["results"][str(k)] else "–" for k in ks) + " |")
            if key == "la":
                for m in methods:
                    w(f"| 실패율(BLER) {m} | " + " | ".join(
                        f"{100 * R['results'][str(k)][m]['la']['bler'][j]:.1f}% (δ={R['results'][str(k)][m]['la']['margin_db'][j]:g})"
                        if m in R["results"][str(k)] else "–" for k in ks) + " |")
            w("")

    rate_table("## 표 B. 단일 사용자 MRT 전송률 [bit/s/Hz]", "su_mrt_rate")
    for K in groups:
        rate_table(f"## 표 C{K}. ZF 다중 사용자 합 전송률, K = {K} [bit/s/Hz]", "zf_sum_rate", K)
    if not a.no_la:
        rate_table("## 표 D. 링크 적응(MCS 선택) 유효 처리율 [bit/s/Hz] (MRT, CQI 표 1, 백오프 δ는 val에서 선택)", "la")
    open(a.md, "w", encoding="utf-8").write("\n".join(L))


if __name__ == "__main__":
    main()
