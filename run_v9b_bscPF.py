"""
run_v9b_bscPF.py -- BSC-UNet-PF(BSC-UNet-P, 빔 정렬 없음 + 부반송파 공동 빔계수 보정망) 시험: v9b(방위각 고정) κ = 1, 균등 외삽 T_p = 20, k = 1, 16
  학습 2개 동시 -> v9b test·guard 평가 (baseline 10종 + BSC-UNet-P·APF 비교, 누수 점검)
  진행 기록: runs/queue_v9b_bscPF.log
"""
import os
import subprocess
import sys
import time

PY = sys.executable
D = "./csi_dataset_FDD_DL_Kaband_Urban_SCS60kHz_dt1ms_v9b"
IMP = ["--lr_sched", "cosine", "--cosine_epochs", "80", "--ema", "0.999", "--beta1", "0.9", "--grad_clip", "1.0",
       "--patience", "20", "--epochs", "100", "--doppler_rate_kappa", "1"]
ENV = dict(os.environ, PYTHONIOENCODING="utf-8", OMP_NUM_THREADS="2")
LOG = open("runs/queue_v9b_bscPF.log", "a", encoding="utf-8")


def note(m):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {m}"; print(line, flush=True); LOG.write(line + "\n"); LOG.flush()


def run(jobs):
    procs = []
    for args, logf in jobs:
        fh = open(logf, "w", encoding="utf-8")
        procs.append((subprocess.Popen([PY, "-u"] + args, stdout=fh, stderr=subprocess.STDOUT, env=ENV), logf, fh)); note(f"start {logf}")
    for p, logf, fh in procs:
        p.wait(); fh.close(); note(f"{'done' if p.returncode == 0 else f'FAILED({p.returncode})'} {logf}")


def main():
    note("start BSC-UNet-PF test")
    run([(["train_beam.py", "--data_root", D, "--horizon_ms", str(k), "--Tp", "20"] + IMP +
          ["--poly_shortcut", "--freq_joint", "--out_dir", f"./runs/v9b_Tp20_bscPF_kappa1_k{k}ms"],
          f"runs/train_v9b_Tp20_bscPF_kappa1_k{k}ms.log") for k in (1, 16)])
    ck = []
    for k in (1, 16):
        ck += ["--ckpt", f"bscPF_k{k}=./runs/v9b_Tp20_bscPF_kappa1_k{k}ms/best_G.pt:{k}",
               "--ckpt", f"bscAPF_k{k}=./runs/v9b_Tp20_bscAPF_kappa1_k{k}ms/best_G.pt:{k}",
               "--ckpt", f"bscP_k{k}=./runs/v9b_Tp20_bscP_kappa1_k{k}ms/best_G.pt:{k}"]
    for s in ("test", "guard"):
        run([(["evaluate.py", "--data_root", D, "--split", s, "--Tp", "20", "--doppler_rate_kappa", "1", "--leak_check",
               "--out", f"runs/eval_v9b_kappa1_bscPF_{s}.json"] + ck, f"runs/eval_v9b_kappa1_bscPF_{s}.log")])
    note("BSC-UNet-PF eval done")


if __name__ == "__main__":
    main()
