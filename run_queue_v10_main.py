"""
run_queue_v10_main.py -- 주 결과를 v10(구면 궤도 기하, 방위각·off-nadir 다양, Doppler 변화율 κ = 1)으로 전환한 전체 실험 실행기
  (Git Bash fork 오류를 피하려고 bash 대기열 대신 Python subprocess 사용, 학습은 4개씩 동시)
  1) 제안 모델 BSC-UNet-AP (빔 정렬 + 2차 외삽 지름길 + UNet) k = 1–16 -> v10 평가 (v9b 학습 BSC-UNet-P 참고 포함)
  2) 딥러닝 baseline LSTM+CNN -> 평가
  3) ablation: BSC-UNet-AI (빔 정렬 + 선형 지름길), BSC-UNet-P (정렬 없음 + 2차 외삽), 딥러닝만 (지름길 없는 UNet) -> 평가
  4) 딥러닝 baseline LSTM, GRU, Transformer -> 평가
  평가: v10 test·guard, baseline 9종은 v10 κ = 1 train/val로 적합, 에피소드 bootstrap, 누수 점검
  진행 기록: runs/queue_v10_main.log
"""
import os
import subprocess
import sys
import time

PY = sys.executable
D = "./csi_dataset_FDD_DL_Kaband_Urban_SCS60kHz_dt1ms_v10"
KS = [1, 2, 4, 8, 12, 16]
IMP = ["--lr_sched", "cosine", "--cosine_epochs", "80", "--ema", "0.999", "--beta1", "0.9", "--grad_clip", "1.0",
       "--patience", "20", "--epochs", "100", "--doppler_rate_kappa", "1"]
ENV = dict(os.environ, PYTHONIOENCODING="utf-8", OMP_NUM_THREADS="2")
LOG = open("runs/queue_v10_main.log", "a", encoding="utf-8")
BEAM = {"bscAP": ["--aligned", "--poly_shortcut"], "bscAI": ["--aligned"], "bscP": ["--poly_shortcut"], "unet": ["--no_shortcut"]}


def note(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True); LOG.write(line + "\n"); LOG.flush()


def run_parallel(jobs, n=4):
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


def beam_jobs(name):
    return [(["train_beam.py", "--data_root", D, "--horizon_ms", str(k), "--Tp", "20"] + IMP + BEAM[name] +
             ["--out_dir", f"./runs/v10_Tp20_{name}_kappa1_k{k}ms"], f"runs/train_v10_Tp20_{name}_kappa1_k{k}ms.log") for k in KS]


def dl_jobs(model):
    return [(["train_baseline_dl.py", "--data_root", D, "--models", model, "--horizons", str(k), "--doppler_rate_kappa", "1"],
             f"runs/train_v10_Tp20_{model}_kappa1_k{k}ms.log") for k in KS]


def ck_beam(name, alias=None):
    return sum([["--ckpt", f"{alias or name}_k{k}=./runs/v10_Tp20_{name}_kappa1_k{k}ms/best_G.pt:{k}"] for k in KS], [])


def ck_dl(model):
    return sum([["--ckpt", f"{model}_k{k}=dl:{model}:./runs/v10_Tp20_{model}_kappa1_k{k}ms/best_G.pt:{k}"] for k in KS], [])


def evaluate(tag, ckpts):
    for s in ("test", "guard"):
        run_parallel([(["evaluate.py", "--data_root", D, "--split", s, "--Tp", "20", "--doppler_rate_kappa", "1", "--leak_check",
                        "--out", f"runs/eval_v10_kappa1_{tag}_{s}.json"] + ckpts, f"runs/eval_v10_kappa1_{tag}_{s}.log")], n=1)
    note(f"eval {tag} done")


def main():
    note("queue start (v10 main)")
    run_parallel(beam_jobs("bscAP"))
    ref = sum([["--ckpt", f"bscPv9b_k{k}=./runs/v9b_Tp20_bscP_kappa1_k{k}ms/best_G.pt:{k}"] for k in KS], [])
    evaluate("proposed", ck_beam("bscAP") + ref)
    run_parallel(dl_jobs("lstmcnn"))
    evaluate("lstmcnn", ck_dl("lstmcnn"))
    run_parallel(beam_jobs("bscAI") + beam_jobs("bscP") + beam_jobs("unet"))
    evaluate("ablation", ck_beam("bscAP") + ck_beam("bscAI") + ck_beam("bscP") + ck_beam("unet"))
    run_parallel(dl_jobs("lstm") + dl_jobs("gru") + dl_jobs("transformer"))
    evaluate("dlrest", ck_dl("lstm") + ck_dl("gru") + ck_dl("transformer"))
    note("queue end")


if __name__ == "__main__":
    main()
