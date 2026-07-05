#!/usr/bin/env python
r"""Adopt Y (5 gate-clean templates) from staging into LIVING memory, governance-first (2026-07-04).

Rationale (advisor+user): risk is BOUNDED (golden 100/105 PASS + zero false-Y steals in run 113857) and
the learning infrastructure (G1-G5 + golden gate + rollback) is designed to improve Y safely — NOT
because Y reached target accuracy (it is 4/7 live; high->I structural, quiet->O = dropped manifold end).
Adoption unlocks the G2 vocab guard so corrections can teach Y (the catch-22 resolution).

Steps: pre-snapshot -> copy y rows (acoustic_memory + token_mastery) staging->living -> post-snapshot ->
provenance log. Frozen baby_state.db untouched (Rule 13).
"""
import datetime
import pathlib
import sqlite3

ROOT = pathlib.Path(__file__).resolve().parents[1]
TS = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
SNAP = ROOT / "snapshots"
SNAP.mkdir(exist_ok=True)
LIVING = ROOT / "baby_state_learn.db"
STAGING = ROOT / "baby_state_stage.db"


def snapshot(src, dest):
    s = sqlite3.connect(src)
    d = sqlite3.connect(dest)
    s.backup(d)
    d.close()
    s.close()


pre = SNAP / f"y-adopt-pre-{TS}.db"
snapshot(LIVING, pre)

conn = sqlite3.connect(LIVING)
conn.execute(f"ATTACH DATABASE '{STAGING}' AS stage")
before = conn.execute("SELECT COUNT(*) FROM acoustic_memory WHERE token_id='y'").fetchone()[0]
assert before == 0, f"living already has {before} y templates - aborting"
conn.execute("INSERT INTO acoustic_memory SELECT * FROM stage.acoustic_memory WHERE token_id='y'")
have_tm = conn.execute("SELECT COUNT(*) FROM token_mastery WHERE token='y'").fetchone()[0]
if not have_tm:
    conn.execute("INSERT INTO token_mastery SELECT * FROM stage.token_mastery WHERE token='y'")
conn.commit()
rows = conn.execute("SELECT role FROM acoustic_memory WHERE token_id='y' ORDER BY role").fetchall()
pool = conn.execute("SELECT token_id, COUNT(*) FROM acoustic_memory GROUP BY token_id ORDER BY token_id").fetchall()
conn.close()

post = SNAP / f"y-adopt-post-{TS}.db"
snapshot(LIVING, post)

prov = ROOT / "logs" / f"adopt-y-{TS}.log"
with open(prov, "w", encoding="utf-8") as f:
    f.write(f"Y ADOPTION {TS}\n")
    f.write(f"  templates copied: {[r[0] for r in rows]} (Y:quiet + Y:fast EXCLUDED - golden thieves, F016 record)\n")
    f.write(f"  living pool now: {pool}\n")
    f.write("  evidence: train-111918 (LOCKED 6/7) -> gate BLOCK 98/105 -> per-template selection (drop quiet+fast)\n")
    f.write("  -> gate PASS 100/105 weighted 96.5 -> live 113857: Y 4/7, I 6/7, O 7/7, ZERO false-Y steals\n")
    f.write("  rationale: risk bounded + gated learning improves Y safely (NOT accuracy-reached; Y=4/7)\n")
    f.write(f"  rollback: restore {pre.name}\n")
print(f"adopted Y: roles={[r[0] for r in rows]}")
print(f"living pool: {pool}")
print(f"snapshots: {pre.name} / {post.name}   provenance: {prov.name}")
