#!/usr/bin/env python3
"""Private Hugging Face Hub checkpoint uploader, verifier, pruner, and resume helper.

Designed for Google Colab sessions:
  - Uploads each checkpoint asynchronously in a background thread right after
    checkpoint weights + `all_items.json` are written.
  - Verifies remote byte sizes AND cryptographic hashes (LFS SHA-256 for large files,
    git blob SHA-1 for small files) before marking a checkpoint verified.
  - Optional `--prune-local` removes heavy weight/optimizer binaries from older
    verified checkpoints while ALWAYS keeping:
      (1) the newest checkpoint intact for immediate resume,
      (2) the final (`max_steps`) checkpoint intact, and
      (3) lightweight `all_items.json` eval predictions locally.
  - `download_latest_checkpoint()` recovers the newest complete verified checkpoint
    from HF after a Colab runtime reset.
"""

import argparse
import hashlib
import json
import logging
import os
import queue
import re
import shutil
import threading
import time
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

PRUNABLE_WEIGHT_FILES = {
    "model.safetensors",
    "pytorch_model.bin",
    "optimizer.pt",
    "scheduler.pt",
    "scaler.pt",
    "training_args.bin",
    "rows.pt",
    "m3_trainable.pt",
    "m3_inv_trainable.pt",
}


def get_hf_token(token: Optional[str] = None) -> Optional[str]:
    return token or os.environ.get("HF_TOKEN") or None


def get_hf_repo(repo_id: Optional[str] = None) -> Optional[str]:
    return repo_id or os.environ.get("HF_REPO") or None


def _get_api(token: Optional[str] = None):
    from huggingface_hub import HfApi

    return HfApi(token=get_hf_token(token))


def ensure_private_repo(repo_id: str, token: Optional[str] = None) -> str:
    api = _get_api(token)
    api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
    return repo_id


def _file_hashes(path: str) -> Dict[str, object]:
    size = os.path.getsize(path)
    sha256 = hashlib.sha256()
    git_sha1 = hashlib.sha1()
    git_sha1.update(f"blob {size}\0".encode("utf-8"))
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            sha256.update(chunk)
            git_sha1.update(chunk)
    return {
        "size": size,
        "sha256": sha256.hexdigest(),
        "git_blob_sha1": git_sha1.hexdigest(),
    }


def compute_dir_manifest(local_dir: str) -> Dict[str, Dict[str, object]]:
    manifest: Dict[str, Dict[str, object]] = {}
    for root, _, files in os.walk(local_dir):
        for fname in sorted(files):
            if fname.endswith(".tmp") or fname == ".hf_verified.json":
                continue
            full = os.path.join(root, fname)
            rel = os.path.relpath(full, local_dir).replace(os.sep, "/")
            manifest[rel] = _file_hashes(full)
    return manifest


def _extract_lfs_sha256(lfs_obj) -> Optional[str]:
    if lfs_obj is None:
        return None
    if isinstance(lfs_obj, dict):
        return lfs_obj.get("sha256")
    return getattr(lfs_obj, "sha256", None)


def verify_remote_folder(
    api,
    repo_id: str,
    remote_prefix: str,
    local_manifest: Dict[str, Dict[str, object]],
) -> Tuple[bool, List[str]]:
    """Verify every file in `local_manifest` exists on HF with matching size and hash."""
    prefix = remote_prefix.strip("/")
    rel_to_remote = {
        rel: f"{prefix}/{rel}" if prefix else rel for rel in sorted(local_manifest.keys())
    }
    remote_paths = list(rel_to_remote.values())
    if not remote_paths:
        return False, ["Local directory has no files to verify."]

    remote_info_map = {}
    chunk_size = 100
    for i in range(0, len(remote_paths), chunk_size):
        chunk = remote_paths[i : i + chunk_size]
        infos = api.get_paths_info(
            repo_id=repo_id, paths=chunk, expand=True, repo_type="model"
        )
        for info in infos:
            path_attr = getattr(info, "path", None)
            if path_attr:
                remote_info_map[path_attr] = info

    errors: List[str] = []
    for rel, meta in local_manifest.items():
        rpath = rel_to_remote[rel]
        info = remote_info_map.get(rpath)
        if info is None:
            errors.append(f"Missing remote file: {rpath}")
            continue
        rsize = getattr(info, "size", None)
        if rsize is not None and int(rsize) != int(meta["size"]):
            errors.append(f"Size mismatch for {rpath}: local={meta['size']}, remote={rsize}")
            continue
        lfs_sha = _extract_lfs_sha256(getattr(info, "lfs", None))
        if lfs_sha is not None:
            if lfs_sha != meta["sha256"]:
                errors.append(
                    f"LFS SHA-256 mismatch for {rpath}: local={meta['sha256']}, remote={lfs_sha}"
                )
        else:
            blob_id = getattr(info, "blob_id", None)
            if blob_id is not None and blob_id != meta["git_blob_sha1"]:
                errors.append(
                    f"Git blob SHA-1 mismatch for {rpath}: local={meta['git_blob_sha1']}, remote={blob_id}"
                )

    return len(errors) == 0, errors


def upload_checkpoint(
    local_dir: str,
    repo_id: str,
    remote_prefix: str,
    token: Optional[str] = None,
    verify: bool = True,
    max_retries: int = 3,
) -> Dict[str, object]:
    """Upload a local checkpoint directory to HF and verify remote integrity."""
    api = _get_api(token)
    ensure_private_repo(repo_id, token=token)
    local_manifest = compute_dir_manifest(local_dir)
    prefix = remote_prefix.strip("/")

    last_err: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        try:
            api.upload_folder(
                repo_id=repo_id,
                repo_type="model",
                folder_path=local_dir,
                path_in_repo=prefix,
                ignore_patterns=["*.tmp", ".hf_verified.json"],
                commit_message=f"Sync {prefix}",
            )
            if verify:
                ok, errors = verify_remote_folder(api, repo_id, prefix, local_manifest)
                if not ok:
                    raise RuntimeError(
                        f"Remote verification failed for {prefix}: {'; '.join(errors)}"
                    )
            receipt = {
                "repo_id": repo_id,
                "remote_prefix": prefix,
                "verified": verify,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "files": local_manifest,
            }
            receipt_path = os.path.join(local_dir, ".hf_verified.json")
            with open(receipt_path, "w", encoding="utf-8") as f:
                json.dump(receipt, f, indent=2, sort_keys=True)
                f.write("\n")
            return receipt
        except Exception as e:
            last_err = e
            wait_s = 5 * (2 ** (attempt - 1))
            logger.warning(
                "HF upload attempt %d/%d failed for %s: %s. Retrying in %ds...",
                attempt,
                max_retries,
                prefix,
                e,
                wait_s,
            )
            if attempt < max_retries:
                time.sleep(wait_s)

    raise RuntimeError(f"HF upload failed after {max_retries} attempts for {prefix}: {last_err}")


def upload_single_file(
    local_path: str,
    repo_id: str,
    remote_path: str,
    token: Optional[str] = None,
) -> None:
    if not os.path.isfile(local_path):
        return
    api = _get_api(token)
    api.upload_file(
        path_or_fileobj=local_path,
        path_in_repo=remote_path.strip("/"),
        repo_id=repo_id,
        repo_type="model",
        commit_message=f"Sync {remote_path.strip('/')}",
    )


def _prune_checkpoint_weights(ckpt_dir: str) -> List[str]:
    removed: List[str] = []
    for fname in os.listdir(ckpt_dir):
        if fname in PRUNABLE_WEIGHT_FILES:
            fpath = os.path.join(ckpt_dir, fname)
            if os.path.isfile(fpath):
                os.remove(fpath)
                removed.append(fname)
    return removed


class AsyncHFSyncer:
    """Background worker that uploads & verifies checkpoints as training progresses."""

    def __init__(
        self,
        repo_id: str,
        remote_run_prefix: str,
        output_dir: str,
        token: Optional[str] = None,
        prune_local: bool = False,
        max_steps: int = 0,
    ):
        self.repo_id = repo_id
        self.remote_run_prefix = remote_run_prefix.strip("/")
        self.output_dir = output_dir
        self.token = get_hf_token(token)
        self.prune_local = prune_local
        self.max_steps = max_steps

        ensure_private_repo(self.repo_id, token=self.token)

        self._queue: "queue.Queue[Optional[Tuple[str, int]]]" = queue.Queue()
        self._verified_history: List[Tuple[str, int]] = []
        self._errors: List[str] = []
        self._thread = threading.Thread(target=self._worker, daemon=False, name="hf-sync-worker")
        self._thread.start()

    def enqueue_checkpoint(self, ckpt_dir: str, global_step: int) -> None:
        self._queue.put((ckpt_dir, int(global_step)))

    def _worker(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                break
            ckpt_dir, step = item
            ckpt_name = os.path.basename(os.path.normpath(ckpt_dir))
            remote_prefix = f"{self.remote_run_prefix}/{ckpt_name}"
            try:
                print(f"[hf_sync] Uploading & verifying {ckpt_dir} -> {self.repo_id}/{remote_prefix}")
                upload_checkpoint(
                    local_dir=ckpt_dir,
                    repo_id=self.repo_id,
                    remote_prefix=remote_prefix,
                    token=self.token,
                    verify=True,
                )
                self.sync_run_metadata()
                self._verified_history.append((ckpt_dir, step))
                print(f"[hf_sync] Verified {remote_prefix}")

                if self.prune_local and len(self._verified_history) >= 2:
                    # Keep the newest verified checkpoint AND final checkpoint intact;
                    # prune heavy weights from all older verified checkpoints.
                    for old_dir, old_step in self._verified_history[:-1]:
                        if self.max_steps > 0 and old_step >= self.max_steps:
                            continue
                        if os.path.isdir(old_dir):
                            removed = _prune_checkpoint_weights(old_dir)
                            if removed:
                                print(
                                    f"[hf_sync] Pruned {len(removed)} weight files from {old_dir} "
                                    f"(kept all_items.json & receipt)"
                                )
            except Exception as e:
                msg = f"Failed syncing {ckpt_dir} (step {step}): {e}"
                self._errors.append(msg)
                print(f"[hf_sync][ERROR] {msg}")
            finally:
                self._queue.task_done()

    def sync_run_metadata(self) -> None:
        for fname in ("training_progress_scores.csv", "m2_info.json", "m3_info.json", "m3_inv_info.json", "curves.csv", "curves.json"):
            fpath = os.path.join(self.output_dir, fname)
            if os.path.isfile(fpath):
                try:
                    upload_single_file(
                        local_path=fpath,
                        repo_id=self.repo_id,
                        remote_path=f"{self.remote_run_prefix}/{fname}",
                        token=self.token,
                    )
                except Exception as e:
                    print(f"[hf_sync][WARN] Could not upload metadata {fname}: {e}")

    def close(self) -> None:
        self._queue.put(None)
        self._thread.join()
        if self._errors:
            raise RuntimeError(
                f"HF sync encountered {len(self._errors)} error(s): " + " | ".join(self._errors)
            )


def _parse_ckpt_step(name: str) -> Optional[int]:
    m = re.match(r"^checkpoint-(\d+)$", name)
    return int(m.group(1)) if m else None


def _is_complete_local_ckpt(ckpt_dir: str, mode: str) -> bool:
    if not os.path.isdir(ckpt_dir):
        return False
    files = set(os.listdir(ckpt_dir))
    if mode == "m2":
        return "rows.pt" in files
    if mode == "m3":
        return "m3_trainable.pt" in files
    if mode == "m3_inv":
        return "m3_inv_trainable.pt" in files
    has_weights = ("model.safetensors" in files) or ("pytorch_model.bin" in files)
    return has_weights and ("optimizer.pt" in files) and ("scheduler.pt" in files)


def find_latest_local_checkpoint(output_dir: str, mode: str = "m4") -> Optional[Tuple[str, int]]:
    if not os.path.isdir(output_dir):
        return None
    candidates: List[Tuple[int, str]] = []
    for name in os.listdir(output_dir):
        step = _parse_ckpt_step(name)
        if step is None:
            continue
        full = os.path.join(output_dir, name)
        if _is_complete_local_ckpt(full, mode):
            candidates.append((step, full))
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1], candidates[0][0]


def list_remote_checkpoints(
    repo_id: str,
    remote_run_prefix: str,
    mode: str = "m4",
    token: Optional[str] = None,
) -> List[Tuple[int, str]]:
    api = _get_api(token)
    prefix = remote_run_prefix.strip("/")
    try:
        entries = list(
            api.list_repo_tree(
                repo_id=repo_id,
                path_in_repo=prefix,
                recursive=False,
                repo_type="model",
            )
        )
    except Exception:
        return []

    ckpts: List[Tuple[int, str]] = []
    for entry in entries:
        rpath = getattr(entry, "path", "")
        name = os.path.basename(rpath.rstrip("/"))
        step = _parse_ckpt_step(name)
        if step is None:
            continue
        # Verify required files exist inside remote checkpoint dir
        sub_entries = list(
            api.list_repo_tree(
                repo_id=repo_id, path_in_repo=rpath, recursive=False, repo_type="model"
            )
        )
        fnames = {os.path.basename(getattr(e, "path", "")) for e in sub_entries}
        if mode == "m2":
            ok = "rows.pt" in fnames
        elif mode == "m3":
            ok = "m3_trainable.pt" in fnames
        elif mode == "m3_inv":
            ok = "m3_inv_trainable.pt" in fnames
        else:
            ok = (("model.safetensors" in fnames) or ("pytorch_model.bin" in fnames)) and (
                "optimizer.pt" in fnames
            ) and ("scheduler.pt" in fnames)
        if ok:
            ckpts.append((step, rpath))

    ckpts.sort(key=lambda x: x[0], reverse=True)
    return ckpts


def download_latest_checkpoint(
    repo_id: str,
    remote_run_prefix: str,
    local_output_dir: str,
    mode: str = "m4",
    token: Optional[str] = None,
) -> Optional[Tuple[str, int]]:
    """Fetch the newest complete verified checkpoint from HF into `local_output_dir`."""
    from huggingface_hub import snapshot_download

    ckpts = list_remote_checkpoints(repo_id, remote_run_prefix, mode=mode, token=token)
    if not ckpts:
        return None
    step, remote_ckpt_path = ckpts[0]
    prefix = remote_run_prefix.strip("/")
    os.makedirs(local_output_dir, exist_ok=True)

    staging_root = os.path.join(local_output_dir, ".hf_download_staging")
    if os.path.exists(staging_root):
        shutil.rmtree(staging_root)

    allow = [
        f"{remote_ckpt_path}/*",
        f"{prefix}/m2_info.json",
        f"{prefix}/m3_info.json",
        f"{prefix}/m3_inv_info.json",
        f"{prefix}/training_progress_scores.csv",
    ]
    snapshot_download(
        repo_id=repo_id,
        repo_type="model",
        token=get_hf_token(token),
        local_dir=staging_root,
        allow_patterns=allow,
    )

    staged_run_dir = os.path.join(staging_root, *prefix.split("/"))
    ckpt_name = f"checkpoint-{step}"
    staged_ckpt = os.path.join(staged_run_dir, ckpt_name)
    dst_ckpt = os.path.join(local_output_dir, ckpt_name)

    if os.path.exists(dst_ckpt):
        shutil.rmtree(dst_ckpt)
    shutil.move(staged_ckpt, dst_ckpt)

    for meta_file in ("m2_info.json", "m3_info.json", "m3_inv_info.json", "training_progress_scores.csv"):
        src_meta = os.path.join(staged_run_dir, meta_file)
        if os.path.isfile(src_meta):
            shutil.copy2(src_meta, os.path.join(local_output_dir, meta_file))

    shutil.rmtree(staging_root, ignore_errors=True)

    # Verify downloaded files match remote hashes
    api = _get_api(token)
    local_manifest = compute_dir_manifest(dst_ckpt)
    ok, errors = verify_remote_folder(api, repo_id, remote_ckpt_path, local_manifest)
    if not ok:
        raise RuntimeError(
            f"Downloaded checkpoint {dst_ckpt} failed verification against HF: {'; '.join(errors)}"
        )

    return dst_ckpt, step


def main() -> None:
    parser = argparse.ArgumentParser(description="HF Hub private checkpoint sync & resume utility.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_up = sub.add_parser("upload", help="Upload and verify a local checkpoint folder.")
    p_up.add_argument("--local_dir", required=True)
    p_up.add_argument("--remote_prefix", required=True)
    p_up.add_argument("--repo", default=None)

    p_ver = sub.add_parser("verify", help="Verify a local folder against remote HF folder.")
    p_ver.add_argument("--local_dir", required=True)
    p_ver.add_argument("--remote_prefix", required=True)
    p_ver.add_argument("--repo", default=None)

    p_res = sub.add_parser("resume", help="Download newest verified checkpoint from HF.")
    p_res.add_argument("--remote_run_prefix", required=True)
    p_res.add_argument("--output_dir", required=True)
    p_res.add_argument("--mode", choices=["m4", "m2", "m3", "m3_inv"], default="m4")
    p_res.add_argument("--repo", default=None)

    p_ls = sub.add_parser("list", help="List complete remote checkpoints.")
    p_ls.add_argument("--remote_run_prefix", required=True)
    p_ls.add_argument("--mode", choices=["m4", "m2", "m3", "m3_inv"], default="m4")
    p_ls.add_argument("--repo", default=None)

    args = parser.parse_args()
    repo_id = get_hf_repo(args.repo)
    if not repo_id:
        raise SystemExit("ERROR: Specify --repo or set HF_REPO environment variable.")

    if args.cmd == "upload":
        receipt = upload_checkpoint(args.local_dir, repo_id, args.remote_prefix, verify=True)
        print(json.dumps(receipt, indent=2))
    elif args.cmd == "verify":
        api = _get_api()
        manifest = compute_dir_manifest(args.local_dir)
        ok, errors = verify_remote_folder(api, repo_id, args.remote_prefix, manifest)
        print(json.dumps({"verified": ok, "errors": errors, "file_count": len(manifest)}, indent=2))
        if not ok:
            raise SystemExit(1)
    elif args.cmd == "resume":
        res = download_latest_checkpoint(
            repo_id, args.remote_run_prefix, args.output_dir, mode=args.mode
        )
        if res is None:
            print("No complete remote checkpoint found.")
            raise SystemExit(1)
        print(f"Downloaded verified checkpoint: {res[0]} (step {res[1]})")
    elif args.cmd == "list":
        ckpts = list_remote_checkpoints(repo_id, args.remote_run_prefix, mode=args.mode)
        for step, rpath in ckpts:
            print(f"step={step}\t{rpath}")


if __name__ == "__main__":
    main()
