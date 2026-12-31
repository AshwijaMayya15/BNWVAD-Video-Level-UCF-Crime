"""
export_best_seed_npz.py

Copies one seed's .npz from an eval_results dir into a shared
"roc_export" collection, renamed to <model_name>.npz -- run this once
per model, in that model's own repo/machine. The small exported files
can then be gathered together (scp/copy/zip) even across different
machines (server + Windows), since they're tiny -- just
video_labels/video_scores/names, not features.

Which seed gets exported:
  --seed <N>   explicit -- use exactly this seed (e.g. the best seed
               within a worst-5/best-5 selection you already ran, or
               any seed you want to point at directly)
  (omitted)    auto -- picks the highest video-level ROC-AUC seed among
               ALL seed_*.json found directly in --eval_dir

Usage:
    # auto-pick the best of all seeds in this dir
    python export_best_seed_npz.py --eval_dir runs/ucf_headline/eval_results --model_name UR-DMU --out_dir roc_export

    # explicit seed -- e.g. the best one within a worst-5 selection
    python export_best_seed_npz.py --eval_dir runs/ucf_headline/eval_results --model_name UR-DMU --seed 8 --out_dir roc_export

    # pointing straight at a worst_5_seeds/best_5_seeds/all_seeds subfolder also works,
    # since those just contain symlinked seed_N.json/.npz -- --eval_dir can be that subfolder directly
    python export_best_seed_npz.py --eval_dir runs/bnwvad_headline/eval_results/worst_5_seeds --model_name BN-WVAD --seed 8 --out_dir roc_export
"""
import argparse
import glob
import json
import os
import shutil


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--eval_dir", required=True,
                    help="dir containing seed_N.json/.npz -- can be a full eval_results dir, "
                         "or a worst_N_seeds/best_N_seeds/all_seeds subfolder")
    p.add_argument("--model_name", required=True, help="label used in the combined ROC plot's legend")
    p.add_argument("--seed", type=int, default=None,
                    help="explicit seed to export. If omitted, auto-picks the best (highest video ROC-AUC) "
                         "among all seed_*.json found in --eval_dir")
    p.add_argument("--out_dir", default="roc_export")
    return p.parse_args()


def main():
    args = parse_args()

    if args.seed is not None:
        chosen_seed = args.seed
        json_path = os.path.join(args.eval_dir, f"seed_{chosen_seed}.json")
        assert os.path.exists(json_path), f"seed_{chosen_seed}.json not found in {args.eval_dir}"
        with open(json_path) as fh:
            r = json.load(fh)
        chosen_auc = r["video_level"]["roc_auc"]
        print(f"Using explicit seed: {chosen_seed}  (video ROC-AUC {chosen_auc*100:.2f})")
    else:
        files = sorted(glob.glob(os.path.join(args.eval_dir, "seed_*.json")))
        assert files, f"no seed_*.json found in {args.eval_dir}"
        rows = []
        for f in files:
            with open(f) as fh:
                r = json.load(fh)
            rows.append((r["seed"], r["video_level"]["roc_auc"]))
        rows.sort(key=lambda x: -x[1])  # descending -- best first
        chosen_seed, chosen_auc = rows[0]
        print(f"Auto-picked best seed: {chosen_seed}  (video ROC-AUC {chosen_auc*100:.2f})")

    src_npz = os.path.join(args.eval_dir, f"seed_{chosen_seed}.npz")
    assert os.path.exists(src_npz), f"seed_{chosen_seed}.npz not found in {args.eval_dir}"

    os.makedirs(args.out_dir, exist_ok=True)
    dst_npz = os.path.join(args.out_dir, f"{args.model_name}.npz")
    shutil.copy(src_npz, dst_npz)

    print(f"Exported: {src_npz} -> {dst_npz}")


if __name__ == "__main__":
    main()



if __name__ == "__main__":
    main()