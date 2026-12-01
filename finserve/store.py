import json
import secrets
import sqlite3
from contextlib import contextmanager
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions(
 id TEXT PRIMARY KEY, revision INTEGER NOT NULL DEFAULT 0, selected TEXT, pending TEXT,
 injected_failure INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS trades(
 session TEXT NOT NULL REFERENCES sessions(id), id TEXT NOT NULL, at TEXT NOT NULL,
 label TEXT NOT NULL, cents INTEGER NOT NULL, eligible INTEGER NOT NULL,
 PRIMARY KEY(session,id));
CREATE TABLE IF NOT EXISTS tickets(
 session TEXT NOT NULL, id TEXT NOT NULL, trade TEXT NOT NULL, status TEXT NOT NULL,
 PRIMARY KEY(session,id), UNIQUE(session,trade),
 FOREIGN KEY(session,trade) REFERENCES trades(session,id));
CREATE TABLE IF NOT EXISTS turns(
 session TEXT NOT NULL REFERENCES sessions(id), n INTEGER NOT NULL,
 request_id TEXT NOT NULL, user_text TEXT NOT NULL, result TEXT NOT NULL,
 PRIMARY KEY(session,n), UNIQUE(session,request_id));
CREATE TABLE IF NOT EXISTS handoffs(
 session TEXT NOT NULL REFERENCES sessions(id), n INTEGER NOT NULL, summary TEXT NOT NULL,
 PRIMARY KEY(session,n));
"""


class Conflict(Exception):
    pass


class Store:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.path, timeout=20)
        try:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)
        finally:
            db.close()

    @contextmanager
    def connection(self, write=False):
        db = sqlite3.connect(self.path, timeout=20, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db
            if db.in_transaction:
                db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def new(self, start=1001, existing=False, failure=False):
        if not 1000 <= start <= 999997:
            raise ValueError("交易编号起点超出模拟范围")
        sid = secrets.token_urlsafe(24)
        with self.connection(write=True) as db:
            db.execute(
                "INSERT INTO sessions(id,injected_failure) VALUES(?,?)",
                (sid, int(failure)),
            )
            trades = [
                (sid, f"T{start}", "11-30 09:10", "会员月费", 2990, 1),
                (sid, f"T{start + 1}", "11-30 09:12", "会员月费", 2990, 1),
                (sid, f"T{start + 2}", "11-28 15:40", "已撤销预授权", 990, 0),
            ]
            db.executemany("INSERT INTO trades VALUES(?,?,?,?,?,?)", trades)
            if existing:
                db.execute(
                    "INSERT INTO tickets VALUES(?,?,?,?)",
                    (sid, "K0001", trades[0][1], "核查中"),
                )
        return sid

    def view(self, sid, db=None):
        if db is None:
            with self.connection() as conn:
                return self.view(sid, conn)
        session = db.execute("SELECT * FROM sessions WHERE id=?", (sid,)).fetchone()
        if session is None:
            raise KeyError("会话不存在")
        transactions = [
            dict(r)
            for r in db.execute(
                "SELECT id,at,label,cents,eligible FROM trades WHERE session=? "
                "ORDER BY substr(at,1,5) DESC,substr(at,7),id",
                (sid,),
            )
        ]
        tickets = [
            dict(r)
            for r in db.execute(
                "SELECT id,trade,status FROM tickets WHERE session=? ORDER BY id",
                (sid,),
            )
        ]
        turns = [
            json.loads(r[0])
            for r in db.execute(
                "SELECT result FROM turns WHERE session=? ORDER BY n", (sid,)
            )
        ]
        return {
            "revision": session["revision"],
            "selected": session["selected"],
            "pending": session["pending"],
            "transactions": transactions,
            "tickets": tickets,
            "history": turns,
        }
