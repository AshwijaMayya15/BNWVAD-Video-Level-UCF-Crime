"""
dataset_loader_ucf.py

UCF_crime loader for the BN-WVAD repo. Logic is identical to
dataset_loader_patched.py (built for UR-DMU) -- same list/UCF_Train.list,
list/UCF_Test.list, list/UCF_Train_split_index.txt, same np.int fix.
Kept as a separate file (not touching BN-WVAD's own dataset_loader.py /
XDVideo) so both datasets stay available side by side.

Drop this in the BN-WVAD repo root and:
    from dataset_loader_ucf import UCF_crime
"""
import os
import numpy as np
import torch.utils.data as data
import utils


def _read_train_split_index(default=8100,
                             path=os.path.join('list', 'UCF_Train_split_index.txt')):
    if os.path.isfile(path):
        with open(path) as f:
            return int(f.read().strip())
    print(f"[warn] {path} not found -- falling back to hardcoded default "
          f"split index {default}. Run build_ucf_lists.py to generate it.")
    return default


class UCF_crime(data.DataLoader):
    def __init__(self, root_dir, mode, num_segments, len_feature, seed=-1, is_normal=None):
        if seed >= 0:
            utils.set_seed(seed)
        self.mode = mode
        self.num_segments = num_segments
        self.len_feature = len_feature
        split_path = os.path.join('list', 'UCF_{}.list'.format(self.mode))
        split_file = open(split_path, 'r')
        self.vid_list = []
        for line in split_file:
            self.vid_list.append(line.split())
        split_file.close()
        if self.mode == "Train":
            split_index = _read_train_split_index()
            if is_normal is True:
                self.vid_list = self.vid_list[split_index:]
            elif is_normal is False:
                self.vid_list = self.vid_list[:split_index]
            else:
                assert (is_normal == None)
                print("Please sure is_normal=[True/False]")
                self.vid_list = []

    def __len__(self):
        return len(self.vid_list)

    def __getitem__(self, index):
        if self.mode == "Test":
            data, label, name = self.get_data(index)
            return data, label, name
        else:
            data, label = self.get_data(index)
            return data, label

    def get_data(self, index):
        vid_info = self.vid_list[index][0]
        name = vid_info.split("/")[-1].split("_x264")[0]
        video_feature = np.load(vid_info).astype(np.float32)

        if "Normal" in vid_info.split("/")[-1]:
            label = 0
        else:
            label = 1
        if self.mode == "Train":
            new_feat = np.zeros((self.num_segments, video_feature.shape[1])).astype(np.float32)
            r = np.linspace(0, len(video_feature), self.num_segments + 1, dtype=int)
            for i in range(self.num_segments):
                if r[i] != r[i + 1]:
                    new_feat[i, :] = np.mean(video_feature[r[i]:r[i + 1], :], 0)
                else:
                    new_feat[i:i + 1, :] = video_feature[r[i]:r[i] + 1, :]
            video_feature = new_feat
        if self.mode == "Test":
            return video_feature, label, name
        else:
            return video_feature, label