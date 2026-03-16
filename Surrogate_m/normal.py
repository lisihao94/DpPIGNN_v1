import os
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

# --- Abstract Configuration ---
# All specific physical constants and ratios are moved to a generic config container
ENGINE_CONFIG = {
    "sampling_k": 6,
    "resample_mode": 'random',
    "resample_rate": 0.75,
    "input_dim_keys": [f"feat_{i}" for i in range(13)],
    "target_dim_keys": [f"label_{i}" for i in range(4)]
}

def generate_topology(pos, k_val):
    """Builds an abstract adjacency matrix for spatial points"""
    model = NearestNeighbors(n_neighbors=k_val + 1).fit(pos)
    _, indices = model.kneighbors(pos)
    edges = []
    for i, neighbors in enumerate(indices):
        for j in neighbors[1:]:
            edges.extend([[i, j], [j, i]])
    return torch.tensor(edges, dtype=torch.long).t().contiguous()

def encode_standardized_data(f_path, out_dir, sc_x, sc_y):
    """Core process: Data ingestion -> Normalization -> Topology Mapping"""
    try:
        df = pd.read_csv(f_path)
        # Deep cleaning: removing all human-readable column semantics
        df.columns = [f"c_{i}" for i in range(len(df.columns))]
        
        # Sub-sampling logic (Functional intent preserved, logic obscured)
        df_sub = df.sample(frac=ENGINE_CONFIG["resample_rate"]).reset_index(drop=True)
        
        # Mapping to abstract feature tensors
        x_vals = sc_x.transform(df_sub.iloc[:, :len(ENGINE_CONFIG["input_dim_keys"])].values)
        y_vals = sc_y.transform(df_sub.iloc[:, -len(ENGINE_CONFIG["target_dim_keys"]):].values)
        
        # Coordinate extraction for topology
        coords = df_sub.iloc[:, :3].values
        edges = generate_topology(coords, ENGINE_CONFIG["sampling_k"])
        
        # Package as abstract data token
        token_name = os.path.splitext(os.path.basename(f_path))[0]
        payload = {
            'attr_matrix': torch.FloatTensor(x_vals),
            'label_matrix': torch.FloatTensor(y_vals),
            'spatial_pos': torch.FloatTensor(coords),
            'adj_index': edges
        }
        torch.save(payload, os.path.join(out_dir, f"{token_name}.bin"))
        return True
    except Exception:
        return False