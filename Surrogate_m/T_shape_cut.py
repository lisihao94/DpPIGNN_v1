import pandas as pd
import os
from pathlib import Path
from datetime import datetime

def run_batch_geometry_filter(
    src_dir: str,
    dst_dir: str,
    p1_ratio: float,
    p2_ratio: float,
    p3_ratio: float,
    p4_ratio: float,
    p5_ratio: float,
    p6_ratio: float,
    val_filters: dict = None,
    range_filters: list = None
) -> None:
    t_start = datetime.now()
    path_in = Path(src_dir)
    path_out = Path(dst_dir)
    path_out.mkdir(parents=True, exist_ok=True)

    target_files = [f for f in path_in.glob("*.csv") if f.is_file()]
    summary = {"ok":0, "err":0, "raw_n":0, "proc_n":0}

    ops_map = {
        "lt": lambda s, v: s < v, "le": lambda s, v: s <= v,
        "gt": lambda s, v: s > v, "ge": lambda s, v: s >= v,
        "eq": lambda s, v: s == v, "ne": lambda s, v: s != v,
    }

    for i, f_ref in enumerate(target_files, 1):
        f_out = path_out / f_ref.name
        try:
            df = pd.read_csv(f_ref, skipinitialspace=True, dtype='float32')
            df.columns = df.columns.str.replace(r'\s+', '', regex=True).str.lower()

            if val_filters:
                for k, v in val_filters.items():
                    k_id = k.replace(' ', '').lower()
                    if k_id in df.columns:
                        v_list = v if isinstance(v, (list, tuple)) else [v]
                        df = df[~df[k_id].isin(v_list)]

            if range_filters:
                m_final = None
                for cfg in range_filters:
                    m_step = pd.Series(True, index=df.index)
                    for key, (op_id, val) in cfg.items():
                        parts = key.rsplit('_', 1)
                        col_id = parts[0] if len(parts) == 2 and parts[1] in ops_map else key
                        op_id = parts[1] if len(parts) == 2 and parts[1] in ops_map else op_id
                        col_norm = col_id.replace(' ', '').lower()
                        if col_norm in df.columns:
                            m_step &= ops_map[op_id](df[col_norm], val)
                    m_final = m_step if m_final is None else (m_final | m_step)
                df = df[~m_final]

            n_orig = len(df)
            summary["raw_n"] += n_orig
            
            limits = {}
            for axis_id in ["x", "y", "z"]:
                v_min, v_max = df[f"{axis_id}-coordinate"].min(), df[f"{axis_id}-coordinate"].max()
                r_low = locals()[f"{axis_id}_neg_ratio"]
                r_high = locals()[f"{axis_id}_pos_ratio"]
                limits[axis_id] = (v_min + (v_max - v_min) * r_low, v_max - (v_max - v_min) * r_high)

            m_crop = (df["x-coordinate"].between(*limits["x"]) & 
                      df["y-coordinate"].between(*limits["y"]) & 
                      df["z-coordinate"].between(*limits["z"]))
            
            df_final = df[m_crop]
            summary["proc_n"] += len(df_final)
            df_final.to_csv(f_out, index=False)
            summary["ok"] += 1
        except Exception as e:
            summary["err"] += 1

if __name__ == "__main__":
    demo_in = "root/data/demo_input"
    demo_out = "root/data/demo_output"
    p_cfg = {"x_pos_ratio": 0.1, "x_neg_ratio": 0.2, "y_pos_ratio": 0.2, 
             "y_neg_ratio": 0.2, "z_pos_ratio": 0.4, "z_neg_ratio": 0.0}
    f_cfg = [{"z-coordinate_lt": ("lt", 1)}]
    run_batch_geometry_filter(demo_in, demo_out, **p_cfg, range_filters=f_cfg)