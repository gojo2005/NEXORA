"""Short-lived anonymous ownership and restart-safe cleanup for a single API worker."""

import hashlib
import re
import secrets
import shutil
import sqlite3
from collections import Counter
from contextlib import closing, contextmanager
from dataclasses import dataclass
from threading import Lock
from time import time

from app.config import settings
from app.storage.database import owner
from app.utils.logger import get_logger

logger = get_logger(__name__)
COOKIE = "nexora_session"
_lock = Lock()
_in_use: Counter[str] = Counter()


@dataclass(frozen=True)
class Session:
    principal: str
    visitor: str
    peer: str
    expires: int


def digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


@contextmanager
def registry():
    path = settings.DATABASE_PATH.with_name("anonymous.sqlite3")
    with closing(sqlite3.connect(path, timeout=5)) as db, db:
        yield db


def initialize_registry() -> None:
    with registry() as db:
        db.executescript("""
            PRAGMA journal_mode = WAL;
            CREATE TABLE IF NOT EXISTS sessions (
                principal TEXT PRIMARY KEY, visitor TEXT, peer TEXT, expires INTEGER
            );
            CREATE TABLE IF NOT EXISTS quotas (
                name TEXT PRIMARY KEY, used INTEGER, expires INTEGER
            );
            CREATE TABLE IF NOT EXISTS vector_cleanup (
                namespace TEXT PRIMARY KEY, principal TEXT, index_name TEXT, retry_at INTEGER
            );
        """)


def issue(peer: str, hint: str) -> tuple[str, Session]:
    # A Streamlit visitor hint can only group usage. It never grants access.
    secret = secrets.token_urlsafe(32)
    visitor = digest(hint) if re.fullmatch("[0-9a-f]{64}", hint) else peer
    session = Session("anon-" + digest(secret), visitor, peer,
                      int(time()) + settings.SESSION_TTL_HOURS * 3600)
    with registry() as db:
        db.execute("INSERT INTO sessions VALUES (?,?,?,?)",
                   (session.principal, visitor, peer, session.expires))
    return secret, session


def acquire(secret: str) -> Session | None:
    if not re.fullmatch("[a-zA-Z0-9_-]{43}", secret):
        return None
    principal = "anon-" + digest(secret)
    with _lock, registry() as db:
        row = db.execute("SELECT * FROM sessions WHERE principal=? AND expires>?",
                         (principal, int(time()))).fetchone()
        if row:
            _in_use[principal] += 1
            return Session(*row)
    return None


def release(session: Session) -> None:
    with _lock:
        _in_use[session.principal] -= 1
        if not _in_use[session.principal]:
            del _in_use[session.principal]


def track_namespace(name: str) -> None:
    """Record before the first upsert, including writes that later time out."""
    principal = owner.get()
    if not principal.startswith("anon-"):  # Offline tools manage their own namespaces.
        return
    with registry() as db:
        db.execute("INSERT OR IGNORE INTO vector_cleanup VALUES (?,?,?,0)",
                   (name, principal, settings.PINECONE_INDEX))


def _remove_local(principal: str) -> None:
    if not re.fullmatch("anon-[0-9a-f]{64}", principal):
        raise ValueError("Unexpected session directory")
    roots = {settings.DATABASE_PATH.parent, settings.CHECKPOINT_DB_PATH.parent,
             settings.DOCUMENTS_DIR, settings.TABLES_DIR, settings.IMAGES_DIR}
    for root in roots:
        path = root / principal
        if path.exists():
            if path.resolve().parent != root.resolve() or path.is_symlink():
                raise ValueError("Unexpected session path")
            shutil.rmtree(path)


def sweep() -> None:
    """Revoke expired sessions, remove local data and retry bounded remote cleanup."""
    from app.rag import vector_store

    now = int(time())
    with registry() as db:
        db.execute("DELETE FROM quotas WHERE expires<=?", (now,))
        expired = db.execute("SELECT principal FROM sessions WHERE expires<=? ORDER BY expires LIMIT 50",
                             (now,)).fetchall()
    for (principal,) in expired:
        with _lock:
            if _in_use[principal]:
                continue
        # Expiration is absolute, so no new requests can acquire this session.
        try:
            _remove_local(principal)
        except (OSError, ValueError):
            logger.warning("Expired session cleanup deferred.")
            continue
        with registry() as db:
            db.execute("DELETE FROM sessions WHERE principal=?", (principal,))

    with registry() as db:
        jobs = db.execute("""
            SELECT namespace FROM vector_cleanup AS v
            WHERE index_name=? AND retry_at<=?
              AND NOT EXISTS (SELECT 1 FROM sessions WHERE principal=v.principal)
            ORDER BY retry_at LIMIT 10
        """, (settings.PINECONE_INDEX, now)).fetchall()
    for (name,) in jobs:
        try:
            if not re.fullmatch("[0-9a-f]{64}", name):
                raise ValueError("Invalid cleanup record")
            vector_store.initialize_collection().delete(namespace=name, delete_all=True)
        except Exception as exc:
            logger.warning("Namespace cleanup deferred (%s).", type(exc).__name__)
            with registry() as db:
                db.execute("UPDATE vector_cleanup SET retry_at=? WHERE namespace=?", (now + 3600, name))
            break
        with registry() as db:
            db.execute("DELETE FROM vector_cleanup WHERE namespace=?", (name,))
