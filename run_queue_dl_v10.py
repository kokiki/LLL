"""
run_queue_dl_v10.py -- 남은 실험을 순서대로 실행하는 Python 실행기 (Git Bash fork 오류를 피하려고 bash 대기열 대신 사용)
  1) 딥러닝 baseline LSTM+CNN k = 12, 16 재학습 (중단됨) -> LSTM+CNN 6개 평가 (v9b κ = 1, test·guard)
  2) LSTM, GRU, Transformer k = 1–16 학습 (4개씩) -> 평가
  3) v10 κ = 1 BSC-UNet-AP (빔 정렬 + 2차 외삽 지름길) k = 1–16 학습 (4개씩) -> v10 test·guard 평가
  진행 기록: runs/queue_dl_v10.log
"""
import os
import subprocess
import sys
import time

PY = sys.executable
D9 = "./csi_dataset_FDD_DL_Kaband_Urban_SCS60kHz_dt1ms_v9b"
D10 = "./csi_dataset_FDD_DL_Kaband_Urban_SCS60kHz_dt1ms_v10"
KS = [1, 2, 4, 8, 12, 16]
IMP = ["--lr_sched", "cosine", "--cosine_epochs", "80", "--ema", "0.999", "--beta1", "0.9", "--grad_clip", "1.0",
       "--patience", "20", "--epochs", "100"]
ENV = dict(os.environ, PYTHONIOENCODING="utf-8", OMP_NUM_THREADS="2")
LOG = open("runs/queue_dl_v10.log", "a", encoding="utf-8")


def note(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True); LOG.write(line + "\n"); LOG.flush()


def run_parallel(jobs, n=4):
    """jobs: [(args, logfile)] -> 최대 n개 동시 실행, 전부 끝날 때까지 대기. 실패(종료 코드 != 0)는 기록만."""
    pending, running = list(jobs), []
    while pending or running:
        while pending and len(running) < n:
            args, logf = pending.pop(0)
            fh = open(logf, "w", encoding="utf-8")
            running.append((subprocess.Popen([PY, "-u"] + args, stdout=fh, stderr=subprocess.STDOUT, env=ENV), logf, fh))
            note(f"start {logf}")
        time.sleep(30)
        for p, logf, fh in list(running):
            if p.poll() is not None:
                fh.close(); running.remove((p, logf, fh))
                note(f"{'done' if p.returncode == 0 else f'FAILED({p.returncode})'} {logf}")


def dl_train(model, k):
    return (["train_baseline_dl.py", "--models", model, "--horizons", str(k), "--doppler_rate_kappa", "1"],
            f"runs/train_v9b_Tp20_{model}_kappa1_k{k}ms.log")


def evaluate(data, tag, ckpts):
    for s in ("test", "guard"):
        run_parallel([(["evaluate.py", "--data_root", data, "--split", s, "--Tp", "20", "--doppler_rate_kappa", "1",
                        "--leak_check", "--out", f"runs/eval_{tag}_{s}.json"] + ckpts, f"runs/eval_{tag}_{s}.log")], n=1)


def dl_ckpts(models):
    out = []
    for m in models:
        for k in KS:
            out += ["--ckpt", f"{m}_k{k}=dl:{m}:./runs/v9b_Tp20_{m}_kappa1_k{k}ms/best_G.pt:{k}"]
    return out


def main():
    note("queue start")
    run_parallel([dl_train("lstmcnn", k) for k in (12, 16)], n=2)
    evaluate(D9, "v9b_kappa1_lstmcnn", dl_ckpts(["lstmcnn"]))
    note("LSTM+CNN eval done")
    run_parallel([dl_train(m, k) for m in ("lstm", "gru", "transformer") for k in KS], n=4)
    evaluate(D9, "v9b_kappa1_dlrest", dl_ckpts(["lstm", "gru", "transformer"]))
    note("LSTM/GRU/Transformer eval done")
    run_parallel([(["train_beam.py", "--data_root", D10, "--horizon_ms", str(k), "--Tp", "20"] + IMP +
                   ["--doppler_rate_kappa", "1", "--aligned", "--poly_shortcut", "--out_dir", f"./runs/v10_Tp20_bscAP_kappa1_k{k}ms"],
                   f"runs/train_v10_Tp20_bscAP_kappa1_k{k}ms.log") for k in KS], n=4)
    ck = []
    for k in KS:
        ck += ["--ckpt", f"bscAP_k{k}=./runs/v10_Tp20_bscAP_kappa1_k{k}ms/best_G.pt:{k}",
               "--ckpt", f"bscPv9b_k{k}=./runs/v9b_Tp20_bscP_kappa1_k{k}ms/best_G.pt:{k}"]
    evaluate(D10, "v10_bscAP_kappa1", ck)
    note("v10 BSC-UNet-AP eval done")
    note("queue end")


if __name__ == "__main__":
    main()
