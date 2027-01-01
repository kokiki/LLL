"""
fast_beam.py -- 추론 시간 단축용 빔 추정 (시험용, opt-in). csi_models.manifold_beam은 수정하지 않는다.
  원래 방식 (csi_models.manifold_beam): 부반송파마다 따로, 모든 관측 프레임의 64x64 FFT 전력 합으로 거친 탐색 -> ±1 bin 65x65 정밀 탐색
  빠른 방식 (manifold_beam_fast):
    joint        : 한 윈도우의 부반송파 n_sc개는 빔 방향이 같으므로 n_sc x T 관측 전체로 한 번만 추정해 공유
                   (data.to_model_io 순서: 윈도우 우선, 부반송파 다음 -> 연속 n_sc개 행이 한 윈도우)
    coarse_frames: 거친 탐색 FFT에 쓰는 최근 프레임 수 (None = 전부). 정밀 탐색은 모든 프레임 사용
    n_fine       : 정밀 탐색 격자 (홀수, ±1 bin). 원래 65
    refine_stages: 정밀 탐색 단계 수. 2단계면 최종 간격 = (2/(n_fine-1))² bin (n_fine = 17: 1/64 bin, 원래 65점의 1/32 bin보다 촘촘)
  사용: with use_fast_beam(**cfg): ... (블록 안에서만 csi_models.manifold_beam을 바꾸고, 나가면 원래 함수로 복원)
"""
import contextlib
import math

import torch

import csi_models as cm

NF = cm.NF


@torch.no_grad()
def manifold_beam_fast(Hc, n_sc=12, joint=True, coarse_frames=None, n_fine=17, refine_stages=1):
    N, T, M, L = Hc.shape
    dev = Hc.device
    H = Hc.to(torch.complex64)
    if joint:
        assert N % n_sc == 0, f"배치 {N}이 부반송파 수 {n_sc}의 배수가 아님"
        H = H.reshape(N // n_sc, n_sc, T, M, L)
        Hco = H if coarse_frames is None else H[:, :, -coarse_frames:]
        H, Hco = H.reshape(N // n_sc, n_sc * T, M, L), Hco.reshape(N // n_sc, -1, M, L)
    else:
        Hco = H if coarse_frames is None else H[:, -coarse_frames:]
    Nb = H.shape[0]
    P = (torch.fft.fft2(Hco, s=(NF, NF)).abs() ** 2).sum(1)
    idx = P.reshape(Nb, -1).argmax(-1)
    a0 = 2 * math.pi * (idx // NF).double() / NF
    b0 = 2 * math.pi * (idx % NF).double() / NF
    m = torch.arange(M, device=dev, dtype=torch.float64)
    n = torch.arange(L, device=dev, dtype=torch.float64)
    a, b = a0, b0
    half = 2 * math.pi / NF                                          # 1단계 탐색 반폭 = ±1 bin
    for _ in range(refine_stages):                                   # 단계마다 직전 최적점 주변 ±(직전 간격)을 n_fine점으로 재탐색
        off = torch.linspace(-1, 1, n_fine, device=dev, dtype=torch.float64) * half
        ua = torch.exp(1j * ((a[:, None] + off)[..., None] * m)).to(torch.complex64)
        ub = torch.exp(1j * ((b[:, None] + off)[..., None] * n)).to(torch.complex64)
        G = torch.einsum("nim,ntml->ntil", ua.conj(), H) @ ub.conj().transpose(-1, -2)[:, None]
        j = (G.abs() ** 2).sum(1).reshape(Nb, -1).argmax(-1)
        a = a + off[j // n_fine]; b = b + off[j % n_fine]
        half = half * 2 / (n_fine - 1)
    st = torch.exp(1j * (a[:, None, None] * m[:, None] + b[:, None, None] * n[None, :])) / math.sqrt(M * L)
    if joint:
        st = st.repeat_interleave(n_sc, 0)
    return st.to(Hc.dtype)


@contextlib.contextmanager
def use_fast_beam(**cfg):
    """블록 안에서만 csi_models.manifold_beam을 빠른 방식으로 교체 (나갈 때 항상 원래 함수로 복원)."""
    orig = cm.manifold_beam
    cm.manifold_beam = lambda Hc: manifold_beam_fast(Hc, **cfg)
    try:
        yield
    finally:
        cm.manifold_beam = orig
