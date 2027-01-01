"""F5 stage 1 training (arc_chain/prereg/F5P2_PREREG_FAMILIES_256.md): 6 families x 3 instances x 12 nets at 256 x 32.
One unit per instance under OUT/units/<run_id>/, DONE written last; units already in --resume are copied, not retrained.
usage: python train/f5_stage1.py --out DIR [--resume DIR] [--only RUN_ID ...] [--steps N]     *Written: 2027-01-01 UTC*"""
import argparse, os, shutil, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FAMILIES = ["gmm", "hier", "teacher", "mnist", "fashion", "cifar"]


def units():
    for f, fam in enumerate(FAMILIES, 1):
        for i in range(3):
            yield f"f5s1_{fam}_i{i}", fam, 101 + i, [10000 * f + 100 * i + s for s in range(12)]


def main(a):
    out = Path(a.out) / "units"
    out.mkdir(parents=True, exist_ok=True)
    failed = []
    for run_id, fam, task_seed, seeds in units():
        if a.only and run_id not in a.only:
            continue
        dest = out / run_id
        prev = Path(a.resume) / "units" / run_id if a.resume else None
        if (dest / "DONE").exists():
            continue
        if prev and (prev / "DONE").exists():
            shutil.copytree(prev, dest, dirs_exist_ok=True)
            print(f"{run_id}: taken from previous attempt", flush=True)
            continue
        print(f"== {run_id} (task {fam}, seed {task_seed})", flush=True)
        src = HERE.parent / "corpus" / run_id
        r = subprocess.run([sys.executable, "-u", str(HERE / "train_mlp_batched.py"), "--run-id", run_id, "--task", fam,
                            "--task-seed", str(task_seed), "--steps", str(a.steps), "--seeds", *map(str, seeds), "--overwrite"])
        if r.returncode:
            failed.append(run_id)
            print(f"{run_id}: FAILED rc={r.returncode}", flush=True)
            continue
        shutil.copytree(src, dest, dirs_exist_ok=True)
        (dest / "DONE").write_text("ok\n")
        shutil.rmtree(src)
    if failed:
        sys.exit(f"failed units: {failed}")


if __name__ == "__main__":
    os.environ.setdefault("MZC_DATA_FROM_HF", "1")
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--resume")
    p.add_argument("--only", nargs="*")
    p.add_argument("--steps", type=int, default=20_000)
    main(p.parse_args())
