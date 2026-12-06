"""One-command quick demo for the Slay the Spire 2 Hybrid RL Agent."""
import importlib.util
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def run(cmd):
    print(f"\n>>> {' '.join(cmd)}")
    return subprocess.run(cmd, cwd=ROOT)


def main():
    py = sys.executable

    if importlib.util.find_spec("torch") is None:
        print("[Info] PyTorch is not installed in this Python environment.")
        print("[Info] Running offline package verification and statistical reproduction (stdlib only)...")
        run([py, "-I", "-B", "tools/verify_package.py"])
        run([py, "-I", "-B", "tools/reproduce_statistics.py"])
        print("\n[Tip] Install dependencies from requirements-frozen.txt to run live neural-policy inference.")
        return

    # 1. Download pretrained checkpoints from GitHub Release if missing
    ckpt_dir = ROOT / "checkpoints"
    if not ckpt_dir.exists() or not any(ckpt_dir.glob("*.pt")):
        print("[1/3] Downloading pretrained checkpoints from GitHub Release...")
        res = run([py, "-I", "-B", "tools/checkpoints.py", "download"])
        if res.returncode != 0:
            print("Warning: Checkpoint download failed. Falling back to offline reproduction...")
            run([py, "-I", "-B", "tools/reproduce_statistics.py"])
            return
    else:
        print("[1/3] Checkpoints already present.")

    # 2. Verify all four checkpoints on CPU
    print("[2/3] Verifying hybrid agent checkpoints on CPU...")
    run([py, "-I", "-B", "run_agent.py", "--verify-models"])

    # 3. Run seed-42 hybrid rollout (reference-free mode)
    print("[3/3] Running seed-42 hybrid agent demo...")
    demo_res = run([py, "-I", "-B", "run_agent.py", "--without-card-reference"])
    if demo_res.returncode != 0:
        print("\n[Info] Running offline statistical reproduction:")
        run([py, "-I", "-B", "tools/reproduce_statistics.py"])


if __name__ == "__main__":
    main()
