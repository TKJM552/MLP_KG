"""Upload checkpoints to a private Hugging Face model repo while training runs, and verify them afterwards.

The token comes from `huggingface-cli login` (stored in the user's home folder by that tool). It is never read
from or written to this repo.

    export HF_REPO=<user>/<repo>      (project_a/env.sh sets this on the GPU box; the repo must already exist)
    python project_a/hf_upload.py --selftest                 upload a small dummy file, verify it, delete it
    python project_a/hf_upload.py --watch  --dir <run dir>   upload each checkpoint once it is complete; runs until the last one
    python project_a/hf_upload.py --verify --dir <run dir>   compare every expected checkpoint, local vs Hugging Face

A checkpoint is complete once it has all_items.json (training writes that file last).
Files land at <prefix><run name>/checkpoint-<step>/ in the Hugging Face repo. Logs and curves land at <prefix><run name>/.
M2: --prefix m2/ --need rows.pt and M2's schedule (--save_step 2000 --dense_until 20000 --dense_every 500 --max_steps N).
"""
import argparse
import hashlib
import os
import subprocess
import sys
import time

from huggingface_hub import HfApi

MARK = ".uploaded"


def expected_steps(a):
    dense = list(range(a.dense_every, a.dense_until + 1, a.dense_every))
    regular = list(range(a.save_step, a.max_steps + 1, a.save_step))
    return sorted(set(dense + regular))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def local_files(folder):
    return {f: os.path.getsize(os.path.join(folder, f)) for f in os.listdir(folder)
            if f != MARK and os.path.isfile(os.path.join(folder, f))}


def remote_files(api, repo, path):
    """{file name: (size, sha256 or None)}. Hugging Face reports sha256 for large (LFS) files only."""
    out = {}
    try:
        for f in api.list_repo_tree(repo, path_in_repo=path, repo_type="model", expand=True):
            if hasattr(f, "size"):
                lfs = getattr(f, "lfs", None)
                digest = (lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)) if lfs else None
                out[os.path.basename(f.path)] = (f.size, digest)
    except Exception as e:  # folder missing on the remote
        if "404" not in str(e) and "not found" not in str(e).lower():
            raise
    return out


def compare(api, repo, folder, path, hashes=True):
    """Return a list of problems. Empty list = remote matches local."""
    loc, rem = local_files(folder), remote_files(api, repo, path)
    problems = []
    for f, size in loc.items():
        if f not in rem:
            problems.append("{}: missing on Hugging Face".format(f))
        elif rem[f][0] != size:
            problems.append("{}: size {} local vs {} remote".format(f, size, rem[f][0]))
        elif hashes and rem[f][1] and sha256(os.path.join(folder, f)) != rem[f][1]:
            problems.append("{}: sha256 differs".format(f))
    return problems


def upload_extras(api, repo, run_dir, run):   # run = remote folder, e.g. "m2/m2-r1"
    """Small files: training log, launch command, eval curves, token ids."""
    try:
        subprocess.run([sys.executable, "project_a/curve.py", "--dir", run_dir], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        pass
    parent = os.path.dirname(run_dir.rstrip("/"))
    local = os.path.basename(run_dir.rstrip("/"))
    extras = [
        (os.path.join(parent, local + ".log"), "train.log"),
        (os.path.join(parent, local + ".run_info.txt"), "run_info.txt"),
        (os.path.join(run_dir, "m2_info.json"), "m2_info.json"),
        (os.path.join(run_dir, "training_progress_scores.csv"), "training_progress_scores.csv"),
        (os.path.join(run_dir, "curve.csv"), "curve.csv"),
        ("project_a/token_ids.json", "token_ids.json"),
    ]
    for src, dst in extras:
        if os.path.isfile(src):
            api.upload_file(path_or_fileobj=src, path_in_repo="{}/{}".format(run, dst), repo_id=repo, repo_type="model",
                            commit_message="{}: {}".format(run, dst))


def upload_checkpoint(api, repo, run_dir, run, name):
    folder = os.path.join(run_dir, name)
    path = "{}/{}".format(run, name)
    api.upload_folder(folder_path=folder, path_in_repo=path, repo_id=repo, repo_type="model",
                      ignore_patterns=[MARK], commit_message="{} {}".format(run, name))
    problems = compare(api, repo, folder, path)
    if problems:
        raise RuntimeError("{} uploaded but does not match: {}".format(name, problems))
    open(os.path.join(folder, MARK), "w").write(time.strftime("%Y-%m-%dT%H:%M:%SZ\n", time.gmtime()))
    print(time.strftime("%H:%M:%S"), "uploaded and verified", path, flush=True)


def pending(run_dir):
    out = []
    for name in os.listdir(run_dir) if os.path.isdir(run_dir) else []:
        parts = name.split("-")
        folder = os.path.join(run_dir, name)
        if (parts[0] == "checkpoint" and len(parts) == 2 and parts[1].isdigit()
                and os.path.isfile(os.path.join(folder, "all_items.json"))
                and not os.path.isfile(os.path.join(folder, MARK))):
            out.append((int(parts[1]), name))
    return [n for _, n in sorted(out)]


def watch(api, repo, a):
    """Never raises and never touches training. A failed upload is retried on the next pass, for as long as it takes.
    Local checkpoints are never deleted."""
    run = a.prefix + os.path.basename(a.dir.rstrip("/"))
    last = max(expected_steps(a))
    print("watching {} -> {}/{} (last expected step {})".format(a.dir, repo, run, last), flush=True)
    while True:
        try:
            for name in pending(a.dir):
                upload_checkpoint(api, repo, a.dir, run, name)
                upload_extras(api, repo, a.dir, run)
            if os.path.isfile(os.path.join(a.dir, "checkpoint-{}".format(last), MARK)):
                upload_extras(api, repo, a.dir, run)
                print("last checkpoint uploaded. Watcher done.", flush=True)
                return
        except Exception as e:
            print(time.strftime("%H:%M:%S"), "upload failed, will retry in {} s: {}".format(a.interval, e), flush=True)
        if a.once:
            return
        time.sleep(a.interval)


def verify(api, repo, a):
    run = a.prefix + os.path.basename(a.dir.rstrip("/"))
    bad = 0
    steps = expected_steps(a)
    for step in steps:
        name = "checkpoint-{}".format(step)
        folder = os.path.join(a.dir, name)
        if not os.path.isdir(folder):
            print("[FAIL] {}: not on local disk".format(name)); bad += 1
            continue
        problems = compare(api, repo, folder, "{}/{}".format(run, name))
        if a.need not in local_files(folder):
            problems.append("{} missing locally".format(a.need))
        if problems:
            print("[FAIL] {}: {}".format(name, "; ".join(problems))); bad += 1
        else:
            n = local_files(folder)
            print("[ok] {}: {} files, {:.2f} GB, sizes and sha256 match".format(name, len(n), sum(n.values()) / 1e9))
    extras = remote_files(api, repo, run)
    need_extras = ["train.log", "run_info.txt", "training_progress_scores.csv", "curve.csv", "token_ids.json"]
    if os.path.isfile(os.path.join(a.dir, "m2_info.json")):
        need_extras.append("m2_info.json")
    for f in need_extras:
        print("[{}] {}".format("ok" if f in extras else "FAIL", f))
        bad += f not in extras
    print("\n{} of {} checkpoints verified on https://huggingface.co/{}".format(len(steps) - bad if bad <= len(steps) else 0, len(steps), repo))
    print("SAFE TO DESTROY THE BOX" if bad == 0 else "NOT SAFE: {} problem(s) above".format(bad))
    return bad == 0


def selftest(api, repo):
    path = "_selftest/dummy.bin"
    data = os.urandom(1 << 20)
    api.upload_file(path_or_fileobj=data, path_in_repo=path, repo_id=repo, repo_type="model", commit_message="selftest")
    rem = remote_files(api, repo, "_selftest").get("dummy.bin")
    ok = bool(rem) and rem[0] == len(data) and rem[1] == hashlib.sha256(data).hexdigest()
    api.delete_file(path, repo_id=repo, repo_type="model", commit_message="selftest cleanup")
    info = api.repo_info(repo, repo_type="model")
    print("[{}] 1 MB dummy file uploaded, size and sha256 verified, then deleted".format("ok" if ok else "FAIL"))
    print("[{}] repo is private".format("ok" if info.private else "FAIL"))
    return ok and info.private


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=os.environ.get("HF_REPO"))
    ap.add_argument("--dir")
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--once", action="store_true", help="with --watch: one pass, then exit")
    ap.add_argument("--interval", type=int, default=60)
    ap.add_argument("--save_step", type=int, default=10000)
    ap.add_argument("--dense_until", type=int, default=40000)
    ap.add_argument("--dense_every", type=int, default=2000)
    ap.add_argument("--max_steps", type=int, default=300000)
    ap.add_argument("--prefix", default="", help="folder in the repo, e.g. m2/")
    ap.add_argument("--need", default="optimizer.pt", help="file every checkpoint must have (M2: rows.pt)")
    a = ap.parse_args()
    if not a.repo:
        sys.exit("set HF_REPO=<user>/<repo> or pass --repo")

    api = HfApi()   # the repo must already exist (private). This script never creates it.
    try:
        print("Hugging Face user:", api.whoami()["name"], "| repo:", a.repo, flush=True)
    except Exception as e:
        if not a.watch:   # the watcher keeps going through an outage; other modes need the login now
            sys.exit("Hugging Face login check failed: {}".format(e))
        print("Hugging Face not reachable right now ({}). Will keep retrying.".format(e), flush=True)

    if a.selftest:
        sys.exit(0 if selftest(api, a.repo) else 1)
    if not a.dir:
        sys.exit("--dir is required")
    if a.watch:
        watch(api, a.repo, a)
    if a.verify:
        sys.exit(0 if verify(api, a.repo, a) else 1)


if __name__ == "__main__":
    main()
