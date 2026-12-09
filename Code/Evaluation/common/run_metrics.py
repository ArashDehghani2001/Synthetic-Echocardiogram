"""Compute FID and FVD between the real reference set and the generated set.

Uses StyleGAN-V's implementation -- specifically HReynaud's fork, which is what
EchoNet-Synthetic used. The fork's only substantive change is registering 112 in three
NUM_FRAMES_IN_BATCH dicts; upstream raises KeyError: 112 without it.

    python run_metrics.py --setup-only          # clone + patch + check deps
    python run_metrics.py                       # then compute
    python run_metrics.py --floor               # score the roundtrip reference instead

Both --real and --fake must be directories of <study>/0000.jpg produced by
prep_reference_dataset.py and the export cell in makeVIdeos.ipynb.
"""
# --- paths rewritten for the exported copy ------------------------------------
# This file is a copy of C:\Users\Arash\HumanEvaluation\run_metrics.py.
# Roots are absolute so it runs from any directory; override with the
# WORKDIR and PROJECT_ROOT environment variables if the data moves.
import argparse
import os
import shutil
import subprocess
import sys

REPO_URL = "https://github.com/HReynaud/stylegan-v.git"
REPO_DIR = os.path.join(os.environ.get("WORKDIR", r"C:\Users\Arash\HumanEvaluation"), "external", "stylegan-v")
ENTRY = os.path.join("src", "scripts", "calc_metrics_for_dataset.py")

# The fork's 112 support, so we can verify it or apply it to upstream ourselves.
PATCHES = {
    os.path.join("src", "metrics", "frechet_video_distance.py"):
        ("NUM_FRAMES_IN_BATCH = {128: 128,", "NUM_FRAMES_IN_BATCH = {112: 128, 128: 128,"),
    os.path.join("src", "metrics", "frechet_inception_distance.py"):
        ("NUM_FRAMES_IN_BATCH = {128: 32,", "NUM_FRAMES_IN_BATCH = {112: 32, 128: 32,"),
    os.path.join("src", "metrics", "video_inception_score.py"):
        ("NUM_FRAMES_IN_BATCH = {128: 128,", "NUM_FRAMES_IN_BATCH = {112: 32, 128: 128,"),
}
REQUIRED = ["click", "omegaconf", "scipy", "requests", "psutil", "tqdm"]


def check_deps():
    import importlib
    missing = []
    for m in REQUIRED:
        try:
            importlib.import_module(m)
        except ImportError:
            missing.append(m)
    if missing:
        print(f"  missing packages: {', '.join(missing)}")
        print(f"    pip install {' '.join(missing)}")
    else:
        print("  all required packages present")
    return not missing


def ensure_repo(repo_dir):
    if not os.path.isdir(repo_dir):
        if shutil.which("git") is None:
            raise SystemExit("git not found on PATH; clone manually:\n"
                             f"  git clone {REPO_URL} {repo_dir}")
        os.makedirs(os.path.dirname(repo_dir) or ".", exist_ok=True)
        print(f"  cloning {REPO_URL} -> {repo_dir}")
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, repo_dir], check=True)
    else:
        print(f"  found {repo_dir}")
    if not os.path.isfile(os.path.join(repo_dir, ENTRY)):
        raise SystemExit(f"{repo_dir} does not look like stylegan-v ({ENTRY} missing).")


def ensure_112(repo_dir):
    """Verify the 112 entry is registered; apply it if we ended up on upstream."""
    for rel, (old, new) in PATCHES.items():
        path = os.path.join(repo_dir, rel)
        if not os.path.isfile(path):
            print(f"  {rel}: MISSING, skipped")
            continue
        src = open(path, encoding="utf-8").read()
        if "112" in src.split("NUM_FRAMES_IN_BATCH")[1].split("}")[0]:
            print(f"  {rel}: 112 already registered")
        elif old in src:
            open(path, "w", encoding="utf-8").write(src.replace(old, new, 1))
            print(f"  {rel}: patched to add 112")
        else:
            print(f"  {rel}: WARNING could not find the dict to patch")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--real", default="./data/reference/dynamic_16")
    p.add_argument("--fake", default="./data/generated/echo_16")
    p.add_argument("--floor", action="store_true",
                   help="score ./data/reference/dynamic_16_roundtrip as the fake set, giving "
                        "the preprocessing floor a perfect generator would reach")
    p.add_argument("--metrics", default="fvd2048_16f,fid50k_full")
    p.add_argument("--resolution", type=int, default=112)
    p.add_argument("--gpus", type=int, default=1)
    p.add_argument("--mirror", type=int, default=0,
                   help="0: no horizontal flip. Echo anatomy is chiral, so keep this 0.")
    p.add_argument("--repo", default=REPO_DIR)
    p.add_argument("--repeat", type=int, default=1,
                   help="run N times; identical numbers confirm the OpenMP workaround is safe")
    p.add_argument("--setup-only", action="store_true")
    args = p.parse_args(argv)

    print("dependencies:")
    deps_ok = check_deps()
    print("repository:")
    ensure_repo(args.repo)
    print("112x112 support:")
    ensure_112(args.repo)

    if args.floor:
        args.fake = "./data/reference/dynamic_16_roundtrip"
        print("\nFLOOR MODE: scoring the roundtripped real set. A perfect generator "
              "cannot beat this number.")

    real = os.path.abspath(args.real)
    fake = os.path.abspath(args.fake)
    print(f"\nreal : {real}")
    print(f"fake : {fake}")
    for tag, d in (("real", real), ("fake", fake)):
        if not os.path.isdir(d):
            print(f"  WARNING: {tag} path does not exist yet")
        else:
            n = len([x for x in os.listdir(d)
                     if os.path.isdir(os.path.join(d, x)) and not x.startswith("_")])
            print(f"  {tag}: {n} studies")

    cmd = [sys.executable, ENTRY,
           "--real_data_path", real,
           "--fake_data_path", fake,
           "--mirror", str(args.mirror),
           "--gpus", str(args.gpus),
           "--resolution", str(args.resolution),
           "--metrics", args.metrics,
           "--verbose", "0",
           "--use_cache", "0"]
    print("\ncommand (run from " + args.repo + "):")
    print("  " + " ".join(f'"{c}"' if " " in c else c for c in cmd))

    if args.setup_only:
        return 0
    if not deps_ok:
        raise SystemExit("\nInstall the missing packages first, then re-run.")

    # Windows conda ships two Intel OpenMP runtimes (torch/lib/libiomp5md.dll and
    # Library/bin/libiomp5md.dll), which makes the loader abort with "OMP: Error #15".
    # This is Intel's documented workaround. Verify with --repeat that the numbers are
    # reproducible before trusting them.
    env = dict(os.environ)
    env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

    # The entry point does sys.path.extend(['.', 'src']), so it must run from the repo root.
    print("\n" + "=" * 70)
    for run in range(args.repeat):
        if args.repeat > 1:
            print(f"\n--- run {run + 1} of {args.repeat} "
                  f"(numbers must match to trust the OpenMP workaround) ---")
        rc = subprocess.run(cmd, cwd=args.repo, env=env).returncode
        if rc != 0:
            return rc
    return 0


if __name__ == "__main__":
    sys.exit(main())
