"""
bench_e2e_latency.py -- CSI 예측 주기(Δt = 1 ms) 한 번에 위성 처리기가 순서대로 수행하는 전체 작업 시간 T_busy 측정
  T_busy = T_전송(H2D) + T_전처리 + T_빔추정·추론 + T_후처리 + T_전송(D2H)  ≤  T_주기 = 1 ms 인지 확인 (단말 수 U별)

주기마다 수행하는 작업 (U명 단말, 부반송파 12개, 위성 256 소자; 모두 같은 GPU, 단일 스트림, 순서 실행)
  ① H2D     : 새 관측 스냅샷 1개 (U, 12, 256) complex64를 고정(pinned) CPU 메모리 -> GPU 링 버퍼(최근 T_p개)에 기록
  ② 전처리  : 링 버퍼 -> 시간순 history (U, 12, T_p, 256), 대규모 이득 정규화(÷c_m, 단말별 스칼라),
              Doppler 잔차 추정(lag-1 상관의 위상 ω)과 회전 제거, 모델 입력 형태(실수 2T_p 채널 16×16)로 변환
  ③ 추론    : BSC-UNet-P forward 전체 (빔 추정 + 빔 계수 + 2차 외삽 + 지름길 + UNet), fp16 UNet + CUDA Graph
  ④ 후처리  : 출력 -> 복소 채널, Doppler 회전 복원(e^{jω(k)}), 정규화 복원(×c_m),
              프리코딩: U = 1이면 MRT (w = ĥ*/||ĥ||), U ≥ 2이면 부반송파별 ZF (W = Ĥᴴ(ĤĤᴴ)⁻¹, 열 정규화)
  ⑤ D2H     : 프리코더 (12, 256, U) complex64 -> 고정 CPU 메모리

측정
  - 총 시간: 주기마다 ①–⑤를 실행하고 끝에서 동기화 (단계 사이 동기화 없음) -> CPU 벽시계 지연의 중앙값·99% 분위·최대
  - 단계별: CUDA event로 같은 실행에서 단계 경계 시각을 기록 (동기화 없이 GPU 시간)
  - 예열 50주기 후 --periods 주기. 값은 무작위 (연산 시간은 데이터 값과 무관).
  - --fast_beam: fast_beam.py의 빠른 빔 추정 설정 이름 (bench_fast_beam.VARIANTS 키). 기본 = 원래 방식.
  출력: runs/bench_e2e_latency[_<tag>].json
"""
import argparse
import contextlib
import json
import time

import numpy as np
import torch

import bench_inference_p as b
from data import from_model_out

S, N = 12, 256


def make_model(k, n_win):
    G = b.load(f"runs/v9b_Tp20_bscP_kappa1_k{k}ms/best_G.pt", True)
    return b.graphed(G, n_win)


@torch.no_grad()
def run_period(st, U, Tp, k, model):
    """주기 1회 (①–⑤). st: 상태 dict (GPU 링 버퍼, 고정 메모리 등). 반환: 단계 경계 CUDA event 목록."""
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(6)]
    ev[0].record()
    # ① H2D: 새 스냅샷을 링 버퍼 위치에 기록
    pos = st["pos"]
    st["ring"][:, :, pos].copy_(st["snap_cpu"], non_blocking=True)
    st["pos"] = (pos + 1) % Tp
    ev[1].record()
    # ② 전처리
    order = (torch.arange(Tp, device="cuda") + st["pos"]) % Tp                # 가장 오래된 것부터
    h = st["ring"][:, :, order]                                               # (U,S,Tp,N)
    h = h / st["cm"][:, None, None, None]                                     # 대규모 이득 정규화
    r = (h[:, :, :-1].conj() * h[:, :, 1:]).sum(dim=(1, 2, 3))                # lag-1 상관 (U,)
    omega = torch.angle(r)
    o_h = torch.arange(Tp, device="cuda", dtype=torch.float32) - (Tp - 1)
    h = h * torch.polar(torch.ones(U, Tp, device="cuda"), -omega[:, None] * o_h)[:, None, :, None]
    x = torch.stack([h.real, h.imag], 3).reshape(U * S, 2 * Tp, 16, 16)
    ev[2].record()
    # ③ 추론 (빔 추정 포함)
    y = model(x)
    ev[3].record()
    # ④ 후처리
    hh = from_model_out(y, U, S)                                              # (U,S,N)
    hh = hh * torch.polar(torch.ones_like(omega), omega * k)[:, None, None] * st["cm"][:, None, None]
    Hs = hh.transpose(0, 1)                                                   # (S,U,N) 부반송파별 단말 행렬
    if U == 1:
        W = (Hs.conj() / Hs.abs().pow(2).sum(-1, keepdim=True).sqrt()).transpose(-1, -2)   # (S,N,1) MRT
    else:
        M = Hs @ Hs.conj().transpose(-1, -2)                                  # (S,U,U)
        W = torch.linalg.solve(M, Hs).conj().transpose(-1, -2)                # (S,N,U) ZF
        W = W / W.abs().pow(2).sum(-2, keepdim=True).sqrt()
    ev[4].record()
    # ⑤ D2H
    st["W_cpu"].copy_(W, non_blocking=True)
    ev[5].record()
    return ev


def bench(U, Tp, k, periods, warm=50):
    model = make_model(k, U * S)
    st = {"ring": torch.randn(U, S, Tp, N, dtype=torch.complex64, device="cuda"), "pos": 0,
          "snap_cpu": torch.randn(U, S, N, dtype=torch.complex64).pin_memory(),
          "cm": torch.rand(U, device="cuda") + 0.5,
          "W_cpu": torch.empty(S, N, U, dtype=torch.complex64).pin_memory()}
    for _ in range(warm):
        run_period(st, U, Tp, k, model)
    torch.cuda.synchronize()
    tot, stages = [], []
    for _ in range(periods):
        t0 = time.perf_counter()
        ev = run_period(st, U, Tp, k, model)
        ev[-1].synchronize()                                                  # 프리코더가 CPU에 도착할 때까지
        tot.append((time.perf_counter() - t0) * 1e3)
        stages.append([ev[i].elapsed_time(ev[i + 1]) for i in range(5)])
    tot, stages = np.array(tot), np.array(stages)
    names = ["H2D", "전처리", "빔추정·추론", "후처리(복원+프리코딩)", "D2H"]
    return {"U": U, "total_ms": {"median": float(np.median(tot)), "p99": float(np.percentile(tot, 99)), "max": float(tot.max())},
            "stage_ms_median": dict(zip(names, np.median(stages, 0).tolist())),
            "gpu_sum_ms_median": float(np.median(stages.sum(1)))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", type=int, nargs="*", default=[1, 2, 4, 8, 16, 25])
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--periods", type=int, default=1000)
    ap.add_argument("--fast_beam", default=None, help="bench_fast_beam.VARIANTS 키 (기본: 원래 빔 추정)")
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    torch.backends.cudnn.benchmark = True
    cfg = None
    if a.fast_beam:
        from bench_fast_beam import VARIANTS
        cfg = VARIANTS[a.fast_beam]
    from fast_beam import use_fast_beam
    ctx = contextlib.nullcontext() if cfg is None else use_fast_beam(**cfg)
    res = {"gpu": torch.cuda.get_device_name(0), "k": a.k, "Tp": b.TP, "fast_beam": a.fast_beam, "rows": []}
    with ctx:
        for U in a.users:
            r = bench(U, b.TP, a.k, a.periods)
            res["rows"].append(r)
            t = r["total_ms"]; sm = r["stage_ms_median"]
            print(f"U={U:3d} | T_busy 중앙 {t['median']:.3f} ms, p99 {t['p99']:.3f}, 최대 {t['max']:.3f} | 단말당 {t['median']/U:.3f} ms | "
                  + "  ".join(f"{n} {v:.3f}" for n, v in sm.items()), flush=True)
    out = f"runs/bench_e2e_latency{'_' + a.tag if a.tag else ''}.json"
    json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
