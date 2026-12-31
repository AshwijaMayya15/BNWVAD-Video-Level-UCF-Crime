"""
ucf_test_bnwvad.py

Drop-in test() function for BN-WVAD's training loop (ucf_main_bnwvad.py),
mirroring ucf_test_patched.py's role for UR-DMU. Same dynamic video-name
grouping as ucf_video_eval_bnwvad.py -- NOT BN-WVAD's original fixed
batch_size=5, which assumes every video has exactly 5 crops. Your UCF test
set doesn't (1,2,5,7,8,10 crops seen), and fixed-batch grouping would
silently misalign every video after the first non-5-crop one.

Uses batch_size=1 test_loader (set that when constructing the DataLoader
in ucf_main_bnwvad.py -- NOT 5, unlike BN-WVAD's original main.py).
"""
import numpy as np
import torch
from sklearn.metrics import roc_curve, auc, precision_recall_curve


def get_predicts_dynamic(test_loader, net):
    """Returns frame_predict (flat array) built by grouping consecutive
    same-name test items, not a fixed count."""
    load_iter = iter(test_loader)
    n = len(test_loader.dataset)

    frame_predict = None
    current_name = None
    temp_predict = torch.zeros((0)).cuda()

    def flush():
        nonlocal frame_predict
        a_predict_np = temp_predict.mean(0).cpu().numpy()
        fpre_ = np.repeat(a_predict_np, 16)
        frame_predict = fpre_ if frame_predict is None else np.concatenate([frame_predict, fpre_])

    for i in range(n):
        _data, _label, _name = next(load_iter)
        _name = _name[0]
        _data = _data.cuda()

        res = net(_data)  # raw tensor (1, T), not a dict

        if current_name is not None and _name != current_name:
            flush()
            temp_predict = torch.zeros((0)).cuda()

        current_name = _name
        temp_predict = torch.cat([temp_predict, res], dim=0)

    if current_name is not None:
        flush()

    return frame_predict


def get_metrics(frame_predict, frame_gt):
    n = min(len(frame_gt), len(frame_predict))
    if len(frame_gt) != len(frame_predict):
        print(f"[warn] frame_gt len={len(frame_gt)} vs frame_predict len="
              f"{len(frame_predict)} -- trimming both to {n}")
    frame_gt, frame_predict = frame_gt[:n], frame_predict[:n]

    metrics = {}
    fpr, tpr, _ = roc_curve(frame_gt, frame_predict)
    metrics['AUC'] = auc(fpr, tpr)
    precision, recall, th = precision_recall_curve(frame_gt, frame_predict)
    metrics['AP'] = auc(recall, precision)
    return metrics


def test(net, test_loader, test_info, step, model_file=None):
    with torch.no_grad():
        net.eval()
        net.flag = "Test"
        if model_file is not None:
            net.load_state_dict(torch.load(model_file))

        frame_gt = np.load("frame_label/gt-ucf.npy")
        frame_predict = get_predicts_dynamic(test_loader, net)
        metrics = get_metrics(frame_predict, frame_gt)

        test_info['step'].append(step)
        for score_name, score in metrics.items():
            metrics[score_name] = score * 100
            test_info[score_name].append(metrics[score_name])

        return metrics