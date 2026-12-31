"""
ucf_video_eval_bnwvad.py

BN-WVAD equivalent of ucf_video_eval.py. Same JSON output schema (so
aggregate_results.py / fn_reduction_report.py / full_report.py all work
with zero changes) -- only the inference mechanics differ:

  - net(x) returns a raw tensor (distance_sum * normal_scores), not a dict
    with res["frame"] like UR-DMU. Handled directly, no ["frame"] indexing.
  - Crop grouping is dynamic (by video-name change), NOT BN-WVAD's original
    fixed batch_size=5. Confirmed safe: BatchNorm1d uses fixed running
    buffers in eval mode, not batch statistics, so feeding crops one at a
    time and averaging afterward is mathematically identical to feeding
    all of a video's crops in one batch and averaging -- but unlike fixed
    batch_size=5, it doesn't silently misalign on your non-uniform crop
    counts (1,2,5,7,8,10).
  - --ratios / --kernel_sizes MUST match what the checkpoint was actually
    trained with (they set layer channel dimensions) -- ratio_sample /
    ratio_batch don't matter at test time (training-only selection logic).

CAVEAT printed at the end of every run: BN-WVAD's score is
mahalanobis_distance x sigmoid(...), UNBOUNDED, not a [0,1] probability
like UR-DMU's. ROC-AUC/PR-AUC are rank-based and unaffected, but the
threshold_0.5 operating point may not be a meaningful decision boundary
for this model -- Youden's J (derived from this model's own ROC curve) is
the trustworthy operating point here. threshold_0.5 is kept in the output
purely for structural comparability with the UR-DMU report format.

Usage:
    python ucf_video_eval_bnwvad.py \
        --model_path runs/bnwvad_headline/models/ --model_file xd_best_2022.pkl \
        --seed 2022 --out_dir runs/bnwvad_headline/eval_results/
"""
import argparse
import json
import os

import numpy as np
import torch

from models import WSAD
from dataset_loader_ucf import UCF_crime
import torch.utils.data as data
import utils
from video_metrics import (
    frame_level_auc, youden_threshold, classification_metrics,
    per_category_fn, video_category,
)


def parse_args():
    p = argparse.ArgumentParser(description="BN-WVAD UCF-Crime video-level evaluation")
    p.add_argument("--model_path", type=str, default="models/")
    p.add_argument("--model_file", type=str, required=True)
    p.add_argument("--len_feature", type=int, default=1024)
    p.add_argument("--num_segments", type=int, default=200,
                    help="unused for Test mode (full-length features are "
                         "used) but kept for CLI symmetry with training")
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=2022)
    p.add_argument("--frame_gt", type=str, default="frame_label/gt-ucf.npy")
    p.add_argument("--out_dir", type=str, default="eval_results/")
    p.add_argument("--default_threshold", type=float, default=0.5)
    # Must match training config exactly -- these set layer dimensions.
    p.add_argument("--ratios", type=int, nargs="+", default=[16, 32])
    p.add_argument("--kernel_sizes", type=int, nargs="+", default=[1, 1, 1])
    # Test-time no-ops (kept only so WSAD's constructor doesn't KeyError).
    p.add_argument("--ratio_sample", type=float, default=0.2)
    p.add_argument("--ratio_batch", type=float, default=0.4)
    return p.parse_args()


def run_inference(net, test_loader, frame_gt_path):
    """Dynamic grouping by video-name change -- see module docstring."""
    frame_gt = np.load(frame_gt_path)
    frame_predict = None

    video_names, video_labels, video_scores = [], [], []

    load_iter = iter(test_loader)
    n = len(test_loader.dataset)

    current_name, current_label = None, None
    temp_predict = torch.zeros((0)).cuda()

    def flush():
        nonlocal frame_predict
        a_predict_np = temp_predict.mean(0).cpu().numpy()  # (T,)
        video_names.append(current_name)
        video_labels.append(current_label)
        video_scores.append(float(a_predict_np.max()))
        fpre_ = np.repeat(a_predict_np, 16)
        frame_predict = fpre_ if frame_predict is None else np.concatenate([frame_predict, fpre_])

    with torch.no_grad():
        net.eval()
        net.flag = "Test"
        for i in range(n):
            _data, _label, _name = next(load_iter)
            _name = _name[0]
            _data = _data.cuda()

            res = net(_data)  # raw tensor, shape (1, T) -- NOT a dict
            a_predict = res  # (1, T)

            if current_name is not None and _name != current_name:
                flush()
                temp_predict = torch.zeros((0)).cuda()

            current_name = _name
            current_label = int(_label.item())
            temp_predict = torch.cat([temp_predict, a_predict], dim=0)

        if current_name is not None:
            flush()

    # in run_inference(), REPLACE the trim block with:
    assert len(frame_gt) == len(frame_predict), (
        f"frame_gt len={len(frame_gt)} vs frame_predict len={len(frame_predict)} "
        f"-- mismatch means gt/feature pipeline disagree, investigate before trusting results"
    )

    return frame_gt, frame_predict, video_names, np.array(video_labels), np.array(video_scores)


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    if args.seed >= 0:
        utils.set_seed(args.seed)

    # WSAD needs an args-like object with these 4 fields (see model.py's
    # __init__). ratio_sample/ratio_batch are train-only, harmless here.
    net = WSAD(args.len_feature, flag="Test", args=args).cuda()
    ckpt_path = os.path.join(args.model_path, args.model_file)
    net.load_state_dict(torch.load(ckpt_path, map_location="cuda:0"))

    test_loader = data.DataLoader(
        UCF_crime(root_dir=None, mode="Test", num_segments=args.num_segments,
                  len_feature=args.len_feature),
        batch_size=1, shuffle=False, num_workers=args.num_workers,
    )

    frame_gt, frame_predict, names, video_labels, video_scores = run_inference(
        net, test_loader, args.frame_gt)

    fl = frame_level_auc(frame_gt, frame_predict)
    vl = frame_level_auc(video_labels, video_scores)
    thr_youden, j_stat = youden_threshold(fl["fpr"], fl["tpr"], fl["roc_thresholds"])

    categories = np.array([video_category(n) for n in names])
    pred_default = (video_scores > args.default_threshold).astype(int)
    pred_youden = (video_scores > thr_youden).astype(int)

    metrics_default = classification_metrics(video_labels, pred_default)
    metrics_youden = classification_metrics(video_labels, pred_youden)

    fn_default = per_category_fn(names, categories, video_labels, pred_default)
    fn_youden = per_category_fn(names, categories, video_labels, pred_youden)

    result = {
        "seed": args.seed,
        "model_file": args.model_file,
        "score_type": "unbounded (mahalanobis_distance x sigmoid) -- "
                       "threshold_0.5 may not be a meaningful cutoff for "
                       "this model, prefer threshold_youden",
        "frame_level": {"roc_auc": fl["roc_auc"], "pr_auc": fl["pr_auc"]},
        "youden": {"threshold": thr_youden, "J": j_stat},
        "video_level": {
            "roc_auc": vl["roc_auc"],
            "pr_auc": vl["pr_auc"],
            "threshold_0.5": metrics_default,
            "threshold_youden": metrics_youden,
        },
        "per_category_fn": {
            "threshold_0.5": fn_default,
            "threshold_youden": fn_youden,
        },
        "n_videos": int(len(names)),
    }

    out_json = os.path.join(args.out_dir, f"seed_{args.seed}.json")
    with open(out_json, "w") as f:
        json.dump(result, f, indent=2)

    out_npz = os.path.join(args.out_dir, f"seed_{args.seed}.npz")
    np.savez(out_npz, frame_gt=frame_gt, frame_predict=frame_predict,
             names=np.array(names), categories=categories,
             video_labels=video_labels, video_scores=video_scores)

    print(json.dumps(result, indent=2))
    print(f"\nSaved: {out_json}\nSaved: {out_npz}")
    print("\n[NOTE] threshold_0.5 metrics above use an UNBOUNDED raw score "
          "(mahalanobis_distance x sigmoid) thresholded at a value "
          "calibrated for UR-DMU's [0,1] sigmoid output. Treat "
          "threshold_youden as the trustworthy operating point for this "
          "model; threshold_0.5 is included only for structural "
          "comparability with the UR-DMU report format.")


if __name__ == "__main__":
    main()