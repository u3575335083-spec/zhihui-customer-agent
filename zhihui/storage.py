"""SQLAlchemy transactions with per-session row locks (MySQL) or writer lock (SQLite)."""
from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import (JSON, Boolean, Column, Integer, MetaData, String, Table, create_engine,
                        event, select, update)
from sqlalchemy.dialects.mysql import insert as my_insert
from sqlalchemy.dialects.sqlite import insert as lite_insert


DIALOGUE = MetaData()
STORE = MetaData()
sessions = Table(
    "agent_sessions", DIALOGUE, Column("sid", String(64), primary_key=True),
    Column("updated", Integer, nullable=False), Column("seq", Integer, nullable=False),
    Column("slots", JSON, nullable=False),
)
turns = Table(
    "agent_turns", DIALOGUE, Column("sid", String(64), primary_key=True),
    Column("seq", Integer, primary_key=True), Column("created", Integer),
    Column("intent", String(32)), Column("tool", String(32)), Column("status", String(32)),
)
orders = Table(
    "demo_orders", STORE, Column("oid", String(16), primary_key=True), Column("product", String(128)),
    Column("price", String(24)), Column("state", String(64)), Column("tracking", String(256)),
    Column("eligible", Boolean), Column("reason", String(128)),
)
pending = Table(
    "refund_previews", STORE, Column("sid", String(64), primary_key=True),
    Column("oid", String(16)), Column("amount", String(24)), Column("expires", Integer),
    Column("digest", String(64)),
)
receipts = Table(
    "refund_receipts", STORE, Column("sid", String(64), primary_key=True),
    Column("oid", String(16), primary_key=True), Column("ref", String(32), unique=True),
    Column("amount", String(24)), Column("created", Integer),
)


def database(url, tables):
    if url.startswith("sqlite:"):
        Path("runtime").mkdir(exist_ok=True)
    db = create_engine(url, pool_pre_ping=True)
    if db.dialect.name == "sqlite":
        @event.listens_for(db, "connect")
        def configure(conn, _):
            conn.isolation_level = None
            conn.execute("PRAGMA busy_timeout=15000")

        @event.listens_for(db, "begin")
        def begin(conn):
            conn.exec_driver_sql("BEGIN IMMEDIATE")
    elif db.dialect.name != "mysql":
        raise ValueError("Supported databases: SQLite or MySQL.")
    tables.create_all(db)
    return db


def ensure(conn, table, **row):
    pk = next(iter(table.primary_key))
    if conn.dialect.name == "mysql":
        stmt = my_insert(table).values(**row).on_duplicate_key_update(**{pk.name: pk})
    else:
        stmt = lite_insert(table).values(**row).on_conflict_do_nothing()
    conn.execute(stmt)


@contextmanager
def conversation(db, sid, now, ttl):
    with db.begin() as conn:
        ensure(conn, sessions, sid=sid, updated=now, seq=0, slots={})
        where = sessions.c.sid == sid
        row = conn.execute(select(sessions).where(where).with_for_update()).one()
        slots = row.slots if now - row.updated < ttl else {}
        completed = {}
        yield slots, completed
        seq = row.seq + 1
        conn.execute(update(sessions).where(where).values(updated=now, slots=slots, seq=seq))
        conn.execute(turns.insert().values(
            sid=sid, seq=seq, created=now, **{k: completed[k] for k in ("intent", "tool", "status")}
        ))
