-- Baby AI SQLite schema (LLD §9, RGS §16/§23, HLD §16)
-- Single-writer architecture (Rule 59). No raw audio stored (Rule 30).

PRAGMA journal_mode = WAL;
PRAGMA busy_timeout = 3000;
PRAGMA synchronous = NORMAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS child_state (        -- singleton derived checkpoint
    id              INTEGER PRIMARY KEY CHECK (id = 1),
    current_stage   TEXT NOT NULL,
    emotional_ctx   TEXT,                        -- JSON
    checkpoint      TEXT,                        -- JSON (reversible snapshot)
    updated_ms      INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS token_mastery (
    token        TEXT PRIMARY KEY,
    mastery      REAL NOT NULL DEFAULT 0.0,
    attempts     INTEGER NOT NULL DEFAULT 0,
    successes    INTEGER NOT NULL DEFAULT 0,
    alpha        REAL NOT NULL DEFAULT 0.3,
    last_seen_ms INTEGER NOT NULL,
    updated_ms   INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS corrections_log (    -- append-only, NEVER coalesced (HLD §17)
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_ms         INTEGER NOT NULL,
    predicted     TEXT,
    correct_token TEXT,
    confidence    REAL,
    severity      TEXT,
    status        TEXT,
    session_id    TEXT
);

CREATE TABLE IF NOT EXISTS session_history (    -- append-only
    session_id       TEXT PRIMARY KEY,
    started_ms       INTEGER NOT NULL,
    ended_ms         INTEGER,
    summary          TEXT,
    tokens_practiced TEXT,                       -- JSON
    stats            TEXT                        -- JSON
);

CREATE TABLE IF NOT EXISTS acoustic_memory (    -- bounded N=5 per token (RGS §17); features only (Rule 30)
    template_id     TEXT PRIMARY KEY,
    token_id        TEXT NOT NULL,
    feature_type    TEXT NOT NULL,              -- Rule L3
    feature_version INTEGER NOT NULL,           -- Rule L3
    vector_blob     BLOB NOT NULL,              -- distilled features, NEVER raw audio (Rule 30)
    quality_score   REAL NOT NULL,
    role            TEXT,
    created_ms      INTEGER NOT NULL,
    FOREIGN KEY (token_id) REFERENCES token_mastery(token)
);
CREATE INDEX IF NOT EXISTS idx_acoustic_token ON acoustic_memory(token_id);

CREATE TABLE IF NOT EXISTS token_confusion (    -- interference map (RGS §9, HLD §15)
    token_a    TEXT NOT NULL,
    token_b    TEXT NOT NULL,
    weight     REAL NOT NULL,
    updated_ms INTEGER NOT NULL,
    PRIMARY KEY (token_a, token_b)
);
