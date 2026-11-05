"""
run_v10_tp40_tau10.py -- history T_p = 40 + 최근 강조 가중 2차 외삽(τ = 10) 시험: v10 κ = 1, k = 1, 16
  run_v10_bscAPF.py(T_p = 20 APF 학습·평가)가 끝날 때까지 대기 ->
  BSC-UNet-AP / APF (T_p = 40, τ = 10) 학습 (k = 1, 16; 2개씩 동시) ->
  v10 test·guard 평가 (baseline도 같은 T_p = 40, τ = 10 가중 외삽 사용, 누수 점검)
  진행 기록: runs/queue_v10_tp40_tau10.log
"""
import os
import subprocess
import sys
import time

PY = sys.executable
D = "./csi_dataset_FDD_DL_Kaband_Urban_SCS60kHz_dt1ms_v10"
TP, TAU, KS = "40", "10", (1, 16)
IMP = ["--lr_sched", "cosine", "--cosine_epochs", "80", "--ema", "0.999", "--beta1", "0.9", "--grad_clip", "1.0",
       "--patience", "20", "--epochs", "100", "--doppler_rate_kappa", "1"]
ENV = dict(os.environ, PYTHONIOENCODING="utf-8", OMP_NUM_THREADS="2")
LOG = open("runs/queue_v10_tp40_tau10.log", "a", encoding="utf-8")
VARIANTS = {"bscAP": ["--aligned", "--poly_shortcut"], "bscAPF": ["--aligned", "--poly_shortcut", "--freq_joint"]}


def note(m):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {m}"; print(line, flush=True); LOG.write(line + "\n"); LOG.flush()


def run(jobs):
    procs = []
    for args, logf in jobs:
        fh = open(logf, "w", encoding="utf-8")
        procs.append((subprocess.Popen([PY, "-u"] + args, stdout=fh, stderr=subprocess.STDOUT, env=ENV), logf, fh)); note(f"start {logf}")
    for p, logf, fh in procs:
        p.wait(); fh.close(); note(f"{'done' if p.returncode == 0 else f'FAILED({p.returncode})'} {logf}")


def wait_prev():
    """T_p = 20 APF 대기열 완료 표시('BSC-UNet-APF eval done')가 기록될 때까지 대기."""
    note("wait for run_v10_bscAPF.py")
    while True:
        try:
            if "BSC-UNet-APF eval done" in open("runs/queue_v10_bscAPF.log", encoding="utf-8").read():
                return
        except FileNotFoundError:
            pass
        time.sleep(60)


def tag(m, k):
    return f"v10_Tp{TP}_{m}_tau{TAU}_kappa1_k{k}ms"


def main():
    wait_prev()
    note(f"start T_p = {TP}, τ = {TAU} test")
    for m, flags in VARIANTS.items():
        run([(["train_beam.py", "--data_root", D, "--horizon_ms", str(k), "--Tp", TP, "--poly_tau", TAU] + IMP + flags +
              ["--out_dir", f"./runs/{tag(m, k)}"], f"runs/train_{tag(m, k)}.log") for k in KS])
    ck = []
    for k in KS:
        for m in VARIANTS:
            ck += ["--ckpt", f"{m}_Tp{TP}_k{k}=./runs/{tag(m, k)}/best_G.pt:{k}"]
    for s in ("test", "guard"):
        run([(["evaluate.py", "--data_root", D, "--split", s, "--Tp", TP, "--poly_tau", TAU, "--doppler_rate_kappa", "1",
               "--leak_check", "--out", f"runs/eval_v10_kappa1_Tp{TP}_tau{TAU}_{s}.json"] + ck,
             f"runs/eval_v10_kappa1_Tp{TP}_tau{TAU}_{s}.log")])
    note(f"T_p = {TP}, τ = {TAU} eval done")


if __name__ == "__main__":
    main()
