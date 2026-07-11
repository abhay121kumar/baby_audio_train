"""Shared READ-ONLY loader for the functionals track. Reads acoustic_memory (token,role,features)."""
import sqlite3

import numpy as np

DIM = 24  # feature_version 3 = 24-dim (C0/dC0 dropped)


def load_templates(dbpath):
    """Return list of dicts: {token, role, traj (T x 24 float32), feat (bytes for m.distance)}."""
    c = sqlite3.connect(dbpath)
    out = []
    for tok, role, blob in c.execute("SELECT token_id, role, vector_blob FROM acoustic_memory"):
        arr = np.frombuffer(blob, dtype=np.float32)
        if arr.size % DIM != 0:  # fallback if stored float64
            arr = np.frombuffer(blob, dtype=np.float64).astype(np.float32)
        out.append({"token": tok, "role": role, "traj": arr.reshape(-1, DIM), "feat": blob})
    c.close()
    return out
