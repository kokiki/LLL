"""
bench_e2e_update.py -- "1 ms 갱신" 방식을 포함한 예측 주기 P ms당 위성 처리 시간 T_busy(P) 실측

구조 (재학습 없음, csi_models.py 수정 없음)
  주기 P ms마다 한 번, 최신 관측 history로 다음을 순서대로 수행 (같은 GPU, 단일 스트림):
    ① H2D     : 주기 동안 쌓인 새 스냅샷 min(P, T_p)개 (·, U, 12, 256) -> GPU 링 버퍼 (T_p, U, 12, 256), 연속 슬롯 직접 복사
    ② 전처리  : 정규화(÷c_m), Doppler 잔차 ω 추정·회전 제거, 모델 입력 변환
    ③ 추론    : BSC-UNet-P(k) forward (fp16 UNet + CUDA Graph)
    ③' 갱신비 : 모델 내부 빔 추정 결과 a를 재사용(그래프 캡처 때만 cm.manifold_beam을 감싸 저장), s = a^H h,
                2차 외삽 s_p(j), j = k..k+P-1 -> 비율 r_j = s_p(j)/s_p(k) (|s_p(k)| 작으면 위상만, 크기 ≤ 3)
                (eval_latency_update.py와 같은 식, 같은 그래프 안)
    ④ 후처리  : P개 시점 모두 ĥ_j = ĥ_k·r_j, Doppler 복원 e^{jωj}, ×c_m, 예측 이득 ||ĥ_j||² (MCS용),
                프리코딩 (U=1 MRT, U≥2 부반송파·시점별 ZF)  -> (12·P)개 프리코더
    ⑤ D2H     : 프리코더 (12, P, 256, U) + 예측 이득 (U, 12, P) -> 고정 CPU 메모리
  송신부는 매 ms 해당 시점 j의 프리코더/MCS만 골라 쓰므로 ms마다 추가 GPU 연산은 없다.
  조건: T_busy(P) ≤ P (ms) 이면 누적(backlog) 없음.

측정: 각 U, P마다 예열 30회 후 --periods 회, 주기 끝 동기화 벽시계 지연 중앙값·p99·최대 + 단계별 CUDA event.
     P_min(U) = p99 ≤ P 를 만족하는 가장 작은 P.  비교용 P=1(기존 bench_e2e_latency와 같은 구성 + ③').
출력: runs/bench_e2e_update[_<tag>].json
"""
import argparse
import contextlib
import json
import time

import numpy as np
import torch

import bench_inference_p as b
import csi_models as cm
from data import from_model_out

S, N = 12, 256
AMP_CLIP = 3.0


def make_model(k, n_win, P):
    """BSC-UNet-P(k) + 갱신비 계산을 하나의 CUDA Graph로. 반환 run(x) -> (y, ratio (n_win, P))."""
    G = b.load(f"runs/v9b_Tp20_bscP_kappa1_k{k}ms/best_G.pt", True)
    store = {}
    orig = cm.manifold_beam

    def mb(Hc):
        a = orig(Hc); store["a"] = a; return a

    def f(x):
        y = G(x)
        Hc = cm._to_complex(x)
        s = torch.einsum("ntij,nij->nt", Hc, store["a"].conj())
        sp = torch.stack([cm.poly2_extrapolate(s, j) for j in range(k, k + P)], -1)    # (n, P)
        rms = (s.abs() ** 2).mean(-1).sqrt()
        den = sp[:, :1]
        small = den.abs() <= 1e-3 * rms[:, None]
        ratio = sp / torch.where(small, torch.ones_like(den), den)
        ratio = torch.where(small, torch.polar(torch.ones_like(ratio.real), torch.angle(sp) - torch.angle(den)), ratio)
        ratio = torch.polar(ratio.abs().clamp(max=AMP_CLIP), torch.angle(ratio))
        return y, ratio

    x_static = torch.randn(n_win, 2 * b.TP, 16, 16, device="cuda")
    cm.manifold_beam = mb
    try:
        st = torch.cuda.Stream(); st.wait_stream(torch.cuda.current_stream())
        with torch.no_grad(), torch.cuda.stream(st):
            for _ in range(3):
                f(x_static)
        torch.cuda.current_stream().wait_stream(st)
        g = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(g):
            y_static, r_static = f(x_static)
    finally:
        cm.manifold_beam = orig                      # 원래 함수 복원 (그래프에는 이미 캡처됨)

    def run(x):
        x_static.copy_(x); g.replay(); return y_static, r_static
    return run


@torch.no_grad()
def run_period(st, U, Tp, k, P, model):
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(6)]
    ev[0].record()
    # ① H2D: 한 주기 동안 1 ms마다 쌓인 새 스냅샷 P개(링 크기 Tp를 넘으면 최근 Tp개)를 한 번에 전송.
    #   링 버퍼 배치 (Tp, U, S, N): 슬롯이 연속 메모리라 고정 메모리 -> GPU 직접 복사(끝에서 되돌아가면 2회).
    n_new = min(P, Tp)
    pos = st["pos"]; m = min(n_new, Tp - pos)
    st["ring"][pos:pos + m].copy_(st["snap_cpu"][:m], non_blocking=True)
    if m < n_new:
        st["ring"][:n_new - m].copy_(st["snap_cpu"][m:], non_blocking=True)
    st["pos"] = (pos + n_new) % Tp
    ev[1].record()
    order = (torch.arange(Tp, device="cuda") + st["pos"]) % Tp                # ② 전처리
    h = st["ring"][order].permute(1, 2, 0, 3) / st["cm"][:, None, None, None]   # (U,S,Tp,N)
    r = (h[:, :, :-1].conj() * h[:, :, 1:]).sum(dim=(1, 2, 3))
    omega = torch.angle(r)
    o_h = torch.arange(Tp, device="cuda", dtype=torch.float32) - (Tp - 1)
    h = h * torch.polar(torch.ones(U, Tp, device="cuda"), -omega[:, None] * o_h)[:, None, :, None]
    x = torch.stack([h.real, h.imag], 3).reshape(U * S, 2 * Tp, 16, 16)
    ev[2].record()
    y, ratio = model(x)                                                       # ③ + ③'
    ev[3].record()
    hk = from_model_out(y, U, S)                                              # ④ 후처리 (U,S,N)
    js = torch.arange(k, k + P, device="cuda", dtype=torch.float32)
    rot = torch.polar(torch.ones(U, P, device="cuda"), omega[:, None] * js) * st["cm"][:, None]   # (U,P)
    Hj = hk[:, :, None, :] * (ratio.reshape(U, S, P) * rot[:, None, :])[..., None]              # (U,S,P,N)
    gain = Hj.abs().pow(2).sum(-1)                                            # (U,S,P) 예측 이득 (MCS)
    Hs = Hj.permute(1, 2, 0, 3)                                               # (S,P,U,N)
    if U == 1:
        W = (Hs.conj() / gain.permute(1, 2, 0)[..., None].sqrt()).transpose(-1, -2)   # (S,P,N,1)
    else:
        M = Hs @ Hs.conj().transpose(-1, -2)
        eps = 1e-6 * M.diagonal(dim1=-2, dim2=-1).real.mean(-1, keepdim=True) + 1e-12      # 수치 안정용 아주 작은 대각 정규화
        M = M + torch.diag_embed(eps.expand(-1, -1, U)).to(M.dtype)
        W = torch.linalg.solve(M, Hs).conj().transpose(-1, -2)
        W = W / W.abs().pow(2).sum(-2, keepdim=True).sqrt()                   # (S,P,N,U)
    ev[4].record()
    st["W_cpu"].copy_(W, non_blocking=True)                                   # ⑤ D2H
    st["g_cpu"].copy_(gain, non_blocking=True)
    ev[5].record()
    return ev


def bench(U, Tp, k, P, periods, warm=30):
    model = make_model(k, U * S, P)
    st = {"ring": torch.randn(Tp, U, S, N, dtype=torch.complex64, device="cuda"), "pos": 0,
          "snap_cpu": torch.randn(min(P, Tp), U, S, N, dtype=torch.complex64).pin_memory(),
          "cm": torch.rand(U, device="cuda") + 0.5,
          "W_cpu": torch.empty(S, P, N, U, dtype=torch.complex64).pin_memory(),
          "g_cpu": torch.empty(U, S, P).pin_memory()}
    for _ in range(warm):
        run_period(st, U, Tp, k, P, model)
    torch.cuda.synchronize()
    tot, stages = [], []
    for _ in range(periods):
        t0 = time.perf_counter()
        ev = run_period(st, U, Tp, k, P, model)
        ev[-1].synchronize()
        tot.append((time.perf_counter() - t0) * 1e3)
        stages.append([ev[i].elapsed_time(ev[i + 1]) for i in range(5)])
    tot, stages = np.array(tot), np.array(stages)
    names = ["H2D", "전처리", "빔추정·추론+갱신비", "후처리(P시점 복원+프리코딩)", "D2H"]
    return {"U": U, "P": P, "total_ms": {"median": float(np.median(tot)), "p99": float(np.percentile(tot, 99)),
                                        "max": float(tot.max())},
            "stage_ms_median": dict(zip(names, np.median(stages, 0).tolist())), "fits_p99": bool(np.percentile(tot, 99) <= P)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", type=int, nargs="*", default=[1, 2, 4, 8, 16, 25])
    ap.add_argument("--k", type=int, default=8, help="모델 horizon (= ⌈D⌉, 담당 시점 j = k..k+P-1)")
    ap.add_argument("--P_max", type=int, default=30)
    ap.add_argument("--periods", type=int, default=1000)
    ap.add_argument("--fast_beam", default=None)
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    torch.backends.cudnn.benchmark = True
    cfg = None
    if a.fast_beam:
        from bench_fast_beam import VARIANTS
        cfg = VARIANTS[a.fast_beam]
    from fast_beam import use_fast_beam
    ctx = contextlib.nullcontext() if cfg is None else use_fast_beam(**cfg)
    res = {"gpu": torch.cuda.get_device_name(0), "k": a.k, "Tp": b.TP, "fast_beam": a.fast_beam, "rows": [], "P_min": {}}
    with ctx:
        for U in a.users:
            r1 = bench(U, b.TP, a.k, 1, a.periods)                            # 비교: P = 1
            res["rows"].append(r1)
            P = max(2, int(np.ceil(r1["total_ms"]["median"])))                # 중앙값 기준 첫 후보 (p99 잡음으로 작은 P를 건너뛰지 않게)
            while True:
                r = bench(U, b.TP, a.k, P, a.periods)
                res["rows"].append(r)
                if r["fits_p99"] or P >= a.P_max:
                    break
                P += 1
            res["P_min"][U] = P if r["fits_p99"] else None
            for rr in (r1, r):
                t = rr["total_ms"]; sm = rr["stage_ms_median"]
                print(f"U={U:3d} P={rr['P']:2d} | T_busy 중앙 {t['median']:.3f} ms, p99 {t['p99']:.3f}, 최대 {t['max']:.3f} | "
                      f"{'OK' if rr['fits_p99'] else '초과'} | " + "  ".join(f"{n} {v:.3f}" for n, v in sm.items()), flush=True)
    out = f"runs/bench_e2e_update{'_' + a.tag if a.tag else ''}.json"
    json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"Saved {out}  P_min = {res['P_min']}")


if __name__ == "__main__":
    main()
