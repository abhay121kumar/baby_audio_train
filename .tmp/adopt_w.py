"""Adopt W (Phase-1, gate-passed 7/7 + 0 golden steals) from staging into the LIVING memory (Q4).
Snapshot living BEFORE + AFTER (sqlite .backup, WAL-safe) for rollback; provenance log. Frozen baby_state.db
NEVER touched. Reuses the storage layer (schema-correct upsert)."""
import datetime, pathlib, sqlite3, sys
ROOT = pathlib.Path(r"E:\personal_project_2.o\baby_ai"); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT/"scripts"))
from storage.connection import SqliteDatabase
from storage.repositories import AcousticMemoryRepo, TokenMasteryRepo
from core.dto import TokenMasteryDTO
from infrastructure.clock import SystemClock

living = ROOT/"baby_state_learn.db"; stage = ROOT/"baby_state_stage.db"
snaps = ROOT/"snapshots"; snaps.mkdir(exist_ok=True)
ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
clock = SystemClock()


def snapshot(src, name):
    s = sqlite3.connect(str(src)); d = sqlite3.connect(str(snaps/name)); s.backup(d); d.close(); s.close()


snapshot(living, f"phase1-preW-{ts}.db")

# read W templates from staging (schema-correct)
sconn = SqliteDatabase(str(stage)).connection()
w_tpls = AcousticMemoryRepo(sconn).list_for_token("w")

# write into living
ldb = SqliteDatabase(str(living)); lconn = ldb.connection()
lac = AcousticMemoryRepo(lconn); ltok = TokenMasteryRepo(lconn)
if ltok.get("w") is None:
    ltok.upsert(TokenMasteryDTO("w", 0.0, 0, 0, 0.3, clock.now_ms()))
lconn.execute("DELETE FROM acoustic_memory WHERE token_id='w'"); lconn.commit()
for t in w_tpls:
    lac.upsert_bounded(t, 7)
lconn.commit()

snapshot(living, f"phase1-W-{ts}.db")

# provenance
with open(ROOT/"logs"/f"adopt-w-{ts}.log", "w", encoding="utf-8") as f:
    f.write(f"ADOPT W  {ts}\n phase=P1  gate=PASS (benchmark 7/7, golden steals=0, drop-one W=clean)\n"
            f" source=train-20260703-215313 (staging)  templates={len(w_tpls)} roles={[t.role for t in w_tpls]}\n"
            f" snapshots: phase1-preW-{ts}.db (rollback) + phase1-W-{ts}.db\n"
            f" frozen baby_state.db UNTOUCHED (Rule 13); living=baby_state_learn.db\n")

toks = sorted(r[0] for r in lconn.execute("SELECT DISTINCT token_id FROM acoustic_memory").fetchall())
print(f"adopted W ({len(w_tpls)} templates) -> living tokens now: {toks}")
print(f"snapshots: snapshots/phase1-preW-{ts}.db (rollback) + phase1-W-{ts}.db ; provenance: logs/adopt-w-{ts}.log")
ldb.close()
