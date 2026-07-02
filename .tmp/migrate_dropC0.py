"""One-time migration: slice stored 26-dim (v2) features -> 24-dim (v3) by dropping C0 + deltaC0
(cols 0 and 13). Rule 30 safe (features->features). Idempotent: skips templates already at v3.
Migrates BOTH the DB templates and the frozen golden_v1 clips so the eval set matches the new space."""
import pathlib
import sqlite3
import sys

import numpy as np

ROOT = pathlib.Path(r"E:\personal_project_2.o\baby_ai")
DB = str(ROOT / "baby_state.db")
DROP = [0, 13]   # C0 and deltaC0 in the 26-dim [mfcc(0..12), delta(0..12)] layout


def slice24(blob):
    a = np.frombuffer(blob, "float32").reshape(-1, 26)
    return np.delete(a, DROP, axis=1).astype("float32").tobytes()


# ---- DB templates ----
conn = sqlite3.connect(DB)
rows = conn.execute("SELECT template_id, vector_blob, feature_version FROM acoustic_memory").fetchall()
done = skip = 0
for tid, blob, ver in rows:
    if ver == 3:
        skip += 1
        continue
    conn.execute("UPDATE acoustic_memory SET vector_blob=?, feature_version=3 WHERE template_id=?",
                 (slice24(blob), tid))
    done += 1
conn.commit()
conn.close()
print(f"DB templates: sliced {done}, already-v3 skipped {skip}")

# ---- golden_v1 clips (frozen eval set) ----
clips = sorted((ROOT / "eval" / "golden_v1" / "clips").glob("*.npy"))
cdone = cskip = 0
for npy in clips:
    a = np.load(npy).astype("float32")
    if a.shape[1] == 24:
        cskip += 1
        continue
    np.save(npy, np.delete(a, DROP, axis=1).astype("float32"))
    cdone += 1
print(f"golden clips: sliced {cdone}, already-24 skipped {cskip}")
print("done.")
