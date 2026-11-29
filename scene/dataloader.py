#! /usr/bin/env python
# -*- coding: utf-8 -*-


import os
from pathlib import Path

import imageio
import numpy as np
import pandas as pd
import torch
import yaml
from scipy.spatial.transform import Rotation
from torch.utils.data import Dataset
from tqdm import tqdm
from einops import rearrange



def rssi2amplitude(rssi):
    """convert rssi to amplitude
    """
    return 1 - (rssi / -100)



def amplitude2rssi(amplitude):
    """convert amplitude to rssi
    """
    return -100 * (1 - amplitude)

def read_split_indices(datadir, dataset_type, eval_split):
    """Validate the supplied sample IDs. Reserve a fixed 10% of train for validation."""
    if dataset_type not in ('ble', 'rfid') or eval_split not in ('validation', 'test'):
        raise ValueError(f"Unsupported dataset or split: {dataset_type}, {eval_split}")
    splits, keys = [], []
    for filename in ('train_index.txt', 'test_index.txt'):
        path = Path(datadir) / filename
        # Preserve zero-padding in RFID image names, but compare their numeric IDs.
        rows = np.loadtxt(path, dtype=str, ndmin=2, comments=None)
        width = 2 if dataset_type == 'ble' else 1
        if not len(rows) or rows.shape[1] != width:
            raise ValueError(f"{path} must have {width} columns and at least one row")
        if not np.all(np.char.isdecimal(rows)):
            raise ValueError(f"{path} contains an invalid sample ID")
        numeric = rows.astype(np.int64)
        if dataset_type == 'rfid' and np.any(numeric < 1):
            raise ValueError(f"RFID IDs in {path} must start at one")
        row_keys = set(map(tuple, numeric))
        if len(row_keys) != len(rows):
            raise ValueError(f"Duplicate sample IDs in {path}")
        keys.append(row_keys)
        splits.append(numeric if dataset_type == 'ble' else rows[:, 0])
    if keys[0] & keys[1]:
        raise ValueError(f"Train/test sample IDs overlap in {datadir}")
    train, test = splits
    if eval_split == 'test':
        return train, test
    if len(train) < 2:
        raise ValueError("Validation requires at least two official training samples")
    order = np.random.default_rng(0).permutation(len(train))
    n_val = max(1, round(len(train) * 0.1))
    return train[np.sort(order[n_val:])], train[np.sort(order[:n_val])]


class Spectrum_dataset(Dataset):
    """Spectrum dataset class."""
    
    def __init__(self, datadir, indices) -> None:
        super().__init__()
        self.datadir = datadir  
        self.tx_pos_dir = os.path.join(datadir, 'tx_pos.csv')  
        self.spectrum_dir = os.path.join(datadir, 'spectrum')  
        self.dataset_index = indices
        positions = pd.read_csv(self.tx_pos_dir).values
        self.tx_pos = positions[self.dataset_index.astype(np.int64) - 1]
        self.n_samples = len(self.dataset_index)  

    def __len__(self):
        return self.n_samples 

    def __getitem__(self, index):
        
        img_name = os.path.join(self.spectrum_dir, self.dataset_index[index] + '.png')
        spectrum = imageio.imread(img_name) / 255.0  
        spectrum = torch.tensor(spectrum, dtype=torch.float32)  

        tx_pos_i = torch.tensor(self.tx_pos[index], dtype=torch.float32)

        return spectrum, tx_pos_i  

class BLE_dataset(Dataset):
    """BLE RSSI dataset.

    Each sample = one (TX position, gateway) pair with a valid RSSI measurement
    (RSSI != -100). Inputs concatenate [tx_xyz, gw_xyz] for direct camera placement
    in train.py without needing scene.r_o indexing.

    Returns (input, label), matching the reference WRF-GSplus convention.

    Inputs:  [tx_x, tx_y, tx_z, gw_x, gw_y, gw_z]  shape [6]
    Labels:  rssi amplitude in [0, 1]               shape [1]

    Expected data layout under datadir/:
        tx_pos.csv            -- TX positions, shape [num_tx, 3]
        gateway_rssi.csv      -- RSSI table,   shape [num_tx, num_gw]
        gateway_position.yml  -- gateway positions as a YAML dict of lists
        train_index.txt / test_index.txt  -- (tx_idx, gw_idx) pairs
    """

    def __init__(self, datadir, indices):
        super().__init__()
        self.scale_worldsize = 1
        tx_pos = torch.tensor(
            pd.read_csv(os.path.join(datadir, 'tx_pos.csv')).values,
            dtype=torch.float32)                                       # [num_tx, 3]
        rssis = torch.tensor(
            pd.read_csv(os.path.join(datadir, 'gateway_rssi.csv')).values,
            dtype=torch.float32)                                       # [num_tx, num_gw]
        with open(os.path.join(datadir, 'gateway_position.yml'), 'r') as f:
            gw_data = yaml.safe_load(f)
            gw_pos = torch.tensor([pos for pos in gw_data.values()], dtype=torch.float32)

        pairs = indices
        self.num_samples_kept = len(pairs)
        tx_idx = pairs[:, 0]
        gw_idx = pairs[:, 1]

        tx_norm = tx_pos / self.scale_worldsize
        gw_norm = gw_pos / self.scale_worldsize

        self.inputs = torch.cat([tx_norm[tx_idx], gw_norm[gw_idx]], dim=1)   # [N, 6]
        self.labels = rssi2amplitude(rssis[tx_idx, gw_idx]).unsqueeze(1)     # [N, 1]

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, index):
        return self.inputs[index], self.labels[index]



dataset_dict = {"rfid": Spectrum_dataset, "ble": BLE_dataset}
