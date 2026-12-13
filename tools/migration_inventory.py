#!/usr/bin/env python3
"""Inventory only. No uploads, deletions, process signals, GPU use or frame traversal.
Writes receipts to a NEW outputs/analysis directory. Output is not an upload
allowlist or authorization to delete. Full payload hashes remain pending.
"""
import argparse
import collections
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import struct

CORE = {
    "outputs/sft/ec0_s6", "outputs/sft/ec1_s6", "outputs/sft/e4bF",
    "outputs/rl_runs/e4/hf/step_150", "outputs/rl_runs/e4b/hf/step_150",
    "outputs/rl_runs/e4L/hf/step_172", "outputs/rl_runs/e4L/hf/step_250",
}
HISTORY = {
    "outputs/rl_runs/c0g/hf/step_150", "outputs/sft/memprobe_a",
    "outputs/rl_runs/c2g/hf/step_150", "outputs/rl_runs/c2gb/hf/step_150",
    "outputs/sft/v1c", "outputs/sft/rftc", "outputs/sft/memprobe_b",
}
INSURANCE = {
    "outputs/rl_runs/e4/ckpt/global_step_150",
    "outputs/rl_runs/e4L/ckpt/global_step_250",
}

def protected(path):
    return any(re.fullmatch(r"ecLs\d+|ecLv\d+|ecL_s\d+|ecL_frames|eor", p)
               for p in path.parts)

def info(path, root):
    s = path.lstat()
    row = dict(path=str(path.relative_to(root)), bytes=s.st_size,
               mtime_ns=s.st_mtime_ns, mode=oct(s.st_mode & 0o777))
    if path.is_symlink():
        row.update(symlink=os.readlink(path), resolved=str(path.resolve()),
                   target_exists=path.exists())
    return row

def tree_files(base):
    for here, dirs, files in os.walk(base, followlinks=False):
        dirs[:] = sorted(d for d in dirs if not (Path(here)/d).is_symlink())
        for name in sorted(files):
            yield Path(here)/name

def models_and_states(root):
    runs = root/"outputs/rl_runs"
    indices = sorted((root/"outputs/sft").glob("*/model.safetensors.index.json"))
    indices += sorted(runs.glob("*/hf/step_*/model.safetensors.index.json"))
    models = []
    for index in indices:
        base = index.parent
        rel = str(base.relative_to(root))
        disposition = ("defer_active_queue" if protected(base.relative_to(root))
                       else "upload_core" if rel in CORE
                       else "upload_history_recommended" if rel in HISTORY
                       else "optional_irreplaceable_model")
        obj = json.loads(index.read_text())
        shards = sorted(set(obj["weight_map"].values()))
        files = [info(p, root) for p in tree_files(base)]
        errors = []
        for name in [*shards, "config.json", "preprocessor_config.json", "tokenizer.json"]:
            if not (base/name).is_file():
                errors.append("missing:"+name)
        # Read just the safetensors header, never tensor payloads.
        for name in shards:
            p = base/name
            if not p.is_file():
                continue
            with p.open("rb") as f:
                raw = f.read(8)
                if len(raw) != 8:
                    errors.append("short_header:"+name)
                    continue
                length = struct.unpack("<Q", raw)[0]
                if not 0 < length < 32*1024*1024:
                    errors.append("invalid_header_size:"+name)
                    continue
                header = json.loads(f.read(length))
            tensors = {k:v for k,v in header.items() if k != "__metadata__"}
            end = max((v["data_offsets"][1] for v in tensors.values()), default=0)
            if 8+length+end != p.stat().st_size:
                errors.append("file_length_mismatch:"+name)
            if {k for k,v in obj["weight_map"].items() if v == name} != set(tensors):
                errors.append("index_tensor_mismatch:"+name)
        models.append(dict(path=rel, disposition=disposition, files=files,
            bytes=sum(f["bytes"] for f in files if "symlink" not in f),
            shard_count=len(shards), header_errors=errors,
            validation="headers/index/size only; payload SHA256 and load test pending"))
    states = []
    roots = sorted(runs.glob("*/ckpt")) + sorted((runs/"_attempts").glob("**/ckpt"))
    for base in roots:
        for p in sorted(base.glob("global_step_*")):
            row = info(p, root)
            if p.is_symlink():
                row.update(kind="checkpoint_symlink", bytes=0,
                    disposition="preserve_dependency_mapping_not_duplicate_bytes")
            else:
                files = [info(q,root) for q in tree_files(p)]
                row.update(kind="training_state", files=files,
                    bytes=sum(f["bytes"] for f in files if "symlink" not in f),
                    disposition=("protect_active_queue" if protected(p.relative_to(root))
                        else "retain_local_resume_insurance" if row["path"] in INSURANCE
                        else "candidate_only_after_backup_and_no_resume_needed"))
            states.append(row)
    return models, states

def workspace(root, out):
    records, excluded, links = [], [], []
    skip = {".git","API",".codex",".agents",".aws",".claude",".venv-rl","assets",
            "runtime","third_party","chat_backups","__pycache__","node_modules",".backup_staging",
            ".cache",".pytest_cache","ckpt","hf"}
    for here, dirs, files in os.walk(root, followlinks=False):
        base = Path(here)
        keep = []
        for name in sorted(dirs):
            p = base/name
            if p == out:
                continue
            if p.is_symlink():
                links.append(info(p,root))
                continue
            reason = ("separate_asset_or_excluded" if name in skip else
                      "raw_frames_or_probe_separate_review" if name.endswith("_frames")
                      or name.startswith("probe_v") or name.startswith("_probe") else
                      "model_directory_separate_inventory" if base == root/"outputs/sft"
                      else None)
            if reason:
                excluded.append(dict(path=str(p.relative_to(root)),reason=reason))
            else:
                keep.append(name)
        dirs[:] = keep
        for name in sorted(files):
            p = base/name
            if p.is_symlink():
                links.append(info(p,root))
                continue
            row = info(p,root)
            if p.suffix.lower() in {".pt",".pth",".bin",".ckpt",".safetensors",".tgz",
                                   ".tar",".gz",".zip",".sqlite"} or name in {
                                   "token","stored_tokens",".env","xvfb_server.log"}:
                row["reason"]="separate_archive_weight_credential_or_large_log_review"
                excluded.append(row)
                continue
            row["state"]="snapshot_candidate_requires_secret_scan"
            if protected(p.relative_to(root)) or "ec_remaining_20261210" in p.parts or name=="codex_log.md":
                row["state"]="changing_or_active_queue_copy_with_cutoff_then_incremental"
            if row["bytes"]<=2*1024*1024 and p.parts[len(root.parts)] in {"src","scripts","configs","docs","tools"}:
                row["sha256"]=hashlib.sha256(p.read_bytes()).hexdigest()
            records.append(row)
    return records,excluded,links

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    root=Path(__file__).resolve().parents[1]
    out=args.out.resolve()
    if not out.is_relative_to(root/"outputs/analysis"):
        ap.error("--out must be a new directory inside outputs/analysis")
    out.mkdir(parents=True,exist_ok=False)
    try: os.nice(15)
    except OSError: pass
    models,states=models_and_states(root)
    records,excluded,links=workspace(root,out)
    links.extend(info(p,root) for p in sorted((root/"assets/models").iterdir()))
    data_refs=[]
    for p in sorted((root/"outputs/sft").glob("*.jsonl")):
        refs=set()
        with p.open() as f:
            for i,line in enumerate(f):
                if i>=50: break
                refs.update(re.findall(r'/[^" ]+?_frames',line))
        data_refs.append(dict(path=str(p.relative_to(root)),sample_first_rows=50,
            frame_roots=sorted(refs),complete_dependency_scan=False))
    p=root/"outputs/rl_runs/_launch/ec_remaining_20261210/status.json"
    phase=json.loads(p.read_text()) if p.exists() else {}
    totals=collections.Counter()
    for row in states: totals[row["disposition"]]+=row["bytes"]
    summary=dict(observed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        root=str(root),logical_root="/mnt/liyang/xingqinghua/MCVLA",
        git_head=(root/".git/refs/heads/main").read_text().strip(),
        queue_phase=phase.get("phase"),
        core_bytes=sum(r["bytes"] for r in models if r["disposition"]=="upload_core"),
        history_bytes=sum(r["bytes"] for r in models if r["disposition"]=="upload_history_recommended"),
        model_count=len(models),model_bytes=sum(r["bytes"] for r in models),
        training_state_count=sum(r["kind"]=="training_state" for r in states),
        training_state_bytes=sum(r["bytes"] for r in states),
        state_bytes_by_disposition=dict(totals),
        workspace_candidate_files=len(records),
        workspace_candidate_bytes=sum(r["bytes"] for r in records),
        limits=["No upload or deletion authorization","No full weight hashing or GPU load",
                "No frame-tree traversal","No upload bandwidth or account quota measured",
                "Workspace listing is not a secret-cleared upload allowlist"])
    for name,value in [("summary",summary),("models",models),("training_states",states),
        ("workspace_candidates",records),("excluded_paths",excluded),("symlinks",links),
        ("sft_frame_references_sample",data_refs)]:
        (out/(name+".json")).write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n")
    with (out/"checkpoint_decisions.tsv").open("w") as f:
        f.write("path\tbytes\tGB_decimal\tGiB\tdisposition\n")
        for row in models+states:
            f.write(f'{row["path"]}\t{row["bytes"]}\t{row["bytes"]/1e9:.3f}\t{row["bytes"]/2**30:.3f}\t{row["disposition"]}\n')
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=="__main__":
    main()

