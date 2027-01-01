"""
count_flops.py -- BSC-UNet-P 연산량(FLOPs)·파라미터·메모리 (하드웨어 환산용)
  - 윈도우 1개 = 단말 1명 × 부반송파 1개 (T_p = 20 프레임, 16×16 UPA). 예측 주기 1회 = 12 윈도우/단말.
  - torch.utils.flop_counter.FlopCounterMode: conv / matmul / einsum (실수 곱셈-덧셈 1쌍 = 2 FLOPs) 모듈별 집계.
    복소 텐서 연산은 FlopCounterMode가 실수 기준으로 세므로 빔 추정(복소)은 아래 해석식으로 따로 센다:
      FFT 거친 탐색: 64×64 2D FFT (zero-pad) × T_p 프레임, 복소 FFT 1회 ≈ 5·N·log2 N 실수 FLOPs (N = 4096)
      정밀 탐색: (65×16)·(16×16) + (65×16)·(16×65) 복소 행렬곱 × T_p, 복소 MAC 1회 = 8 실수 FLOPs
      전력 합 |G|²: 65·65·T_p·3, 빔 계수 s = a^H h: 256·T_p·8, 2차 외삽·지름길: 무시할 수준 (< 0.01 MFLOPs)
  - 측정된 시간(bench_fast_beam / bench_e2e_update, RTX 2080 Ti)과 함께 실효 처리율(GFLOP/s)을 적어
    다른 하드웨어의 시간 ≈ FLOPs / 그 하드웨어 실효 처리율 로 환산할 수 있게 한다.
출력: runs/flops_bsc_unet_p.json (+ 표준 출력 표)
"""
import json
import math

import torch
from torch.utils.flop_counter import FlopCounterMode

import csi_models as cm

TP, S, NF, NFINE, M = 20, 12, 64, 65, 16


def beam_flops(T=TP):
    fft = 5 * NF * NF * math.log2(NF * NF) * T
    fine = 8 * (NFINE * M * M + NFINE * M * NFINE) * T + 3 * NFINE * NFINE * T
    coef = 8 * M * M * T
    return {"FFT 거친 탐색": fft, "정밀 탐색 (65×65)": fine, "빔 계수 s": coef}


def main():
    sd = torch.load("runs/v9b_Tp20_bscP_kappa1_k8ms/best_G.pt", map_location="cuda", weights_only=True)
    G = cm.build_model_from_state_dict(sd, TP); G.load_state_dict(sd); G = G.cuda().eval()
    n_par = sum(p.numel() for p in G.parameters())
    n_unet = sum(p.numel() for p in G.unet.parameters())
    x = torch.randn(1, 2 * TP, 16, 16, device="cuda")
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        G(x)
    tot_real = fc.get_total_flops()
    with torch.no_grad(), FlopCounterMode(display=False) as fu:
        # UNet 입력 = [x (2Tp), proj (2Tp), proj_poly (2)] 채널
        G.unet(torch.randn(1, 4 * TP + 2, 16, 16, device="cuda"))
    unet_fl = fu.get_total_flops()
    bf = beam_flops()
    beam_tot = sum(bf.values())
    per_win = unet_fl + beam_tot
    # 활성값 메모리 (fp16, 윈도우 1개): 중간 출력 크기 합 (hook)
    acts = []
    hs = [m.register_forward_hook(lambda m_, i, o: acts.append(o.numel()) if torch.is_tensor(o) else None)
          for m in G.unet.modules() if len(list(m.children())) == 0]
    with torch.no_grad():
        G.unet(torch.randn(1, 4 * TP + 2, 16, 16, device="cuda"))
    for h in hs:
        h.remove()
    # 측정 시간 (RTX 2080 Ti, 배치 12 = 단말 1명): bench 결과에서
    meas = {"UNet fp16 (12 윈도우)": 0.64, "빔 추정 (12 윈도우, 원래 방식)": 0.44}
    res = {"params_total": n_par, "params_unet": n_unet, "weights_MB_fp16": n_par * 2 / 2**20, "weights_MB_fp32": n_par * 4 / 2**20,
           "flops_per_window": {"UNet (conv 등)": unet_fl, **bf, "합계": per_win},
           "flops_counter_total_real_view": tot_real,
           "activations_MB_fp16_per_window (leaf 출력 합, 상한 추정)": sum(acts) * 2 / 2**20,
           "per_period_U1_GFLOPs (12 윈도우)": per_win * S / 1e9,
           "measured_ms_rtx2080ti": meas,
           "effective_GFLOPs_per_s": {"UNet fp16": unet_fl * S / (meas["UNet fp16 (12 윈도우)"] * 1e-3) / 1e9,
                                      "빔 추정": beam_tot * S / (meas["빔 추정 (12 윈도우, 원래 방식)"] * 1e-3) / 1e9}}
    json.dump(res, open("runs/flops_bsc_unet_p.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
