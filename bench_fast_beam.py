"""
bench_fast_beam.py -- 빠른 빔 추정(fast_beam.py) 변형별 BSC-UNet-P 추론 시간과 test NMSE (원래 방식과 같은 조건에서 비교)
  시간: 윈도우 1개 (배치 12 = 부반송파 12개), fp16 UNet + CUDA Graph, 예열 후 반복 평균 (bench_inference_p.py와 같은 방식)
  NMSE: v9b κ = 1 test 전체, evaluate.py와 같은 고정 시드 배치, pooled, k = 1, 2, 4, 8, 12, 16
  모델 가중치는 그대로 (재학습 없음). 원래 방식 결과와의 차이 ΔNMSE도 출력.
  출력: runs/bench_fast_beam.json
"""
import json

import numpy as np
import torch

import bench_inference_p as b
from data import Split, Windows, rescale_doppler_rate, to_model_io
from fast_beam import use_fast_beam

KS = [1, 2, 4, 8, 12, 16]
CKPT = "runs/v9b_Tp20_bscP_kappa1_k{k}ms/best_G.pt"
VARIANTS = {                                                         # None = 원래 방식 (csi_models.manifold_beam)
    "원래 (부반송파별, FFT 전 프레임, 정밀 65)": None,
    "공동 + 정밀 65": dict(joint=True, coarse_frames=None, n_fine=65),
    "공동 + FFT 최근 1프레임 + 정밀 65": dict(joint=True, coarse_frames=1, n_fine=65),
    "공동 + FFT 최근 1프레임 + 2단계 정밀 17": dict(joint=True, coarse_frames=1, n_fine=17, refine_stages=2),
    "공동 + FFT 최근 4프레임 + 2단계 정밀 17": dict(joint=True, coarse_frames=4, n_fine=17, refine_stages=2),
    "공동 + FFT 최근 1프레임 + 2단계 정밀 9": dict(joint=True, coarse_frames=1, n_fine=9, refine_stages=2),
    "공동 + FFT 최근 1프레임 + 3단계 정밀 5": dict(joint=True, coarse_frames=1, n_fine=5, refine_stages=3),
    "공동 + 정밀 17": dict(joint=True, coarse_frames=None, n_fine=17),
    "공동 + FFT 최근 1프레임 + 정밀 17": dict(joint=True, coarse_frames=1, n_fine=17),
}


def ctx(cfg):
    import contextlib
    return contextlib.nullcontext() if cfg is None else use_fast_beam(**cfg)


def nmse(te, k, cfg):
    G = b.load(CKPT.format(k=k), True)
    num = den = 0.0; cache = {}
    with ctx(cfg):
        for d in Windows(te, b.TP, 16).eval_batches(16):
            x, y = to_model_io(d, k)
            if x.shape[0] not in cache:
                cache[x.shape[0]] = b.graphed(G, x.shape[0])
            with torch.no_grad():
                p = cache[x.shape[0]](x)
            num += float(((p - y) ** 2).sum()); den += float((y ** 2).sum())
    return 10 * np.log10(num / den)


def main():
    torch.backends.cudnn.benchmark = True
    te = Split(b.D, "test"); rescale_doppler_rate(te, 1.0)
    res = {"gpu": torch.cuda.get_device_name(0)}
    ref = None
    for name, cfg in VARIANTS.items():
        with ctx(cfg):
            G = b.load(CKPT.format(k=16), True)
            x = torch.randn(12, 2 * b.TP, 16, 16, device="cuda")
            ms = [b.timeit(b.graphed(G, 12), x, 500) for _ in range(3)]     # 3회 측정 중앙값
        r = {"ms_window": float(np.median(ms)), "ms_runs": ms, "nmse_db": {str(k): nmse(te, k, cfg) for k in KS}}
        if ref is None:
            ref = r["nmse_db"]
        r["delta_nmse_db"] = {k: r["nmse_db"][k] - ref[k] for k in ref}
        res[name] = {"cfg": cfg, **r}
        print(f"{name:34s} {r['ms_window']:.3f} ms | NMSE " + " ".join(f"k{k}:{r['nmse_db'][str(k)]:.2f}" for k in KS)
              + " | Δ " + " ".join(f"{r['delta_nmse_db'][str(k)]:+.2f}" for k in KS), flush=True)
    json.dump(res, open("runs/bench_fast_beam.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
