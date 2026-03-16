import os
import re
import numpy as np
import pandas as pd
import h5py
import torch
from torch.utils.data import Dataset
from math import floor

class CoreSequenceDataset(Dataset):
    def __init__(self, data_path):
        self.path = data_path
        with h5py.File(data_path, 'r') as f:
            self.store = f['data'][:]
    
    def __len__(self):
        return len(self.store)
    
    def __getitem__(self, idx):
        item = self.store[idx]
        v_in = torch.tensor(item[:3], dtype=torch.float32)
        v_out = torch.tensor(item[3], dtype=torch.float32)
        return v_in, v_out

def fetch_sequence_files(folder):
    items = []
    for f in os.listdir(folder):
        ptr = re.match(r'^DATA(\d+)\.csv$', f)
        if ptr:
            items.append((int(ptr.group(1)), os.path.join(folder, f)))
    items.sort(key=lambda x: x[0])
    return items

def serialize_to_binary(file_list, output_h5):
    buffer = []
    keys = ['x-coordinate', 'y-coordinate', 'z-coordinate', 'target-value']
    for idx, p in file_list:
        df = pd.read_csv(p, skipinitialspace=True)
        df.columns = df.columns.str.strip()
        if all(k in df.columns for k in keys):
            buffer.append(df[keys].values.astype(np.float32))
    
    if buffer:
        final_mat = np.concatenate(buffer, axis=0)
        with h5py.File(output_h5, 'w') as f:
            f.create_dataset('data', data=final_mat, dtype='f4')

def run_dataset_pipeline(src_dir, train_path, val_path):
    files = fetch_sequence_files(src_dir)
    n = len(files)
    idx_t = floor(n * 0.8)
    idx_v = floor(n * 0.9)
    serialize_to_binary(files[:idx_t], train_path)
    serialize_to_binary(files[idx_t:idx_v], val_path)

if __name__ == "__main__":
    run_dataset_pipeline("root/demo/csv", "root/demo/train.h5", "root/demo/val.h5")