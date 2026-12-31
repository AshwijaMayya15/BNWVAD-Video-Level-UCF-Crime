"""
ucf_main_bnwvad.py

BN-WVAD training on UCF-Crime, adapted from the original main.py:
  - XDVideo -> UCF_crime (dataset_loader_ucf.py)
  - test.test -> ucf_test_bnwvad.test (dynamic crop grouping, not fixed
    batch_size=5 -- see that file's docstring)
  - test_loader batch_size=1 (was 5) -- required for dynamic grouping to work
  - wandb made optional (--use_wandb; off by default -- most HPC compute
    nodes are offline and the original unconditional wandb.init() would
    hang/crash there)
  - checkpoint saved as ucf_trans_<seed>.pkl (matching the UR-DMU pipeline's
    naming convention, not BN-WVAD's original xd_best_<seed>.pkl) so
    eval_bnwvad.sh / run_bnwvad.sh can mirror run.sh / eval.sh exactly
  - --model_path / --log_path used directly, no auto time_ymd/xd/version
    subdirectory nesting (the calling SLURM script already scopes paths
    via $RUNDIR)

Usage (mirrors ucf_main.py from the UR-DMU side):
    python ucf_main_bnwvad.py \
        --model_path runs/bnwvad_headline/models/ \
        --log_path runs/bnwvad_headline/outputs/ \
        --seed 2022 --lr "[0.0001]*1000" --batch_size 64 --num_workers 4
"""
import os
import pdb
import numpy as np
import torch
import torch.utils.data as data
from tqdm import tqdm

import utils
from options_bnwvad import parse_args  # patched: adds --use_wandb flag
from train import train
from losses import LossComputer
from models import WSAD
from dataset_loader_ucf import UCF_crime
from ucf_test_bnwvad import test


if __name__ == "__main__":
    args = parse_args()
    if args.debug:
        pdb.set_trace()

    if not os.path.exists(args.log_path):
        os.makedirs(args.log_path)
    if not os.path.exists(args.model_path):
        os.makedirs(args.model_path)

    use_wandb = getattr(args, "use_wandb", False)
    if use_wandb:
        import wandb
        wandb.init(
            project="BN-WVAD-UCF",
            name=args.version,
            config={
                'optimization:lr': args.lr[0],
                'optimization:iters': args.num_iters,
                'dataset:dataset': 'ucf-crime',
                'model:kernel_sizes': args.kernel_sizes,
                'model:channel_ratios': args.ratios,
                'triplet_loss:abn_ratio_sample': args.ratio_sample,
                'triplet_loss:abn_ratio_batch': args.ratio_batch,
            },
        )

    def log(d, step):
        if use_wandb:
            wandb.log(d, step=step)

    worker_init_fn = None
    if args.seed >= 0:
        utils.set_seed(args.seed)
        worker_init_fn = np.random.seed(args.seed)

    net = WSAD(args.len_feature, flag="Train", args=args)
    net = net.cuda()

    normal_train_loader = data.DataLoader(
        UCF_crime(root_dir=None, mode='Train', num_segments=args.num_segments,
                  len_feature=args.len_feature, seed=args.seed, is_normal=True),
        batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
        worker_init_fn=worker_init_fn, drop_last=True)
    abnormal_train_loader = data.DataLoader(
        UCF_crime(root_dir=None, mode='Train', num_segments=args.num_segments,
                  len_feature=args.len_feature, seed=args.seed, is_normal=False),
        batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
        worker_init_fn=worker_init_fn, drop_last=True)
    # batch_size=1 (not BN-WVAD's original 5) -- required for the dynamic
    # crop-grouping fix in ucf_test_bnwvad.py to work correctly.
    test_loader = data.DataLoader(
        UCF_crime(root_dir=None, mode='Test', num_segments=args.num_segments,
                  len_feature=args.len_feature),
        batch_size=1, shuffle=False, num_workers=args.num_workers,
        worker_init_fn=worker_init_fn)

    test_info = {'step': [], 'AUC': [], 'AP': []}
    best_ap = -1

    criterion = LossComputer()
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr[0],
                                  betas=(0.9, 0.999), weight_decay=args.weight_decay)

    metric = test(net, test_loader, test_info, 0)
    log(metric, 0)

    for step in tqdm(range(1, args.num_iters + 1), total=args.num_iters, dynamic_ncols=True):
        if step > 1 and args.lr[step - 1] != args.lr[step - 2]:
            for param_group in optimizer.param_groups:
                param_group["lr"] = args.lr[step - 1]

        if (step - 1) % len(normal_train_loader) == 0:
            normal_loader_iter = iter(normal_train_loader)
        if (step - 1) % len(abnormal_train_loader) == 0:
            abnormal_loader_iter = iter(abnormal_train_loader)

        losses = train(net, normal_loader_iter, abnormal_loader_iter, optimizer, criterion)
        log(losses, step)

        if step % args.plot_freq == 0 and step > 0:
            metric = test(net, test_loader, test_info, step)
            log(metric, step)

            if test_info["AP"][-1] > best_ap:
                best_ap = test_info["AP"][-1]
                utils.save_best_record(
                    test_info, os.path.join(args.log_path, "ucf_best_record_{}.txt".format(args.seed)))
                torch.save(net.state_dict(),
                           os.path.join(args.model_path, "ucf_trans_{}.pkl".format(args.seed)))

    torch.save(net.state_dict(),
               os.path.join(args.model_path, "ucf_trans_final_{}.pkl".format(args.seed)))
    print(f"Training finished. Best AP: {best_ap:.4f}")