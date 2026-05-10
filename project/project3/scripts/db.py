"""
SQLite：users / movies / ratings，与论文第四章 users、movies、ratings 表一致。
数据库文件默认位于仓库根下 data/recommender_app.db。
"""
from __future__ import annotations

import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

PAPER_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DB_PATH = PAPER_ROOT / "data" / "recommender_app.db"
MOVIES_CSV = PAPER_ROOT / "data" / "ml-latest-small" / "movies.csv"
RATINGS_CSV = PAPER_ROOT / "data" / "ml-latest-small" / "ratings.csv"

_USERNAME_RE = re.compile(r"^[a-zA-Z0-9_\u4e00-\u9fff]{3,32}$")


def get_connection(db_path: Path | None = None) -> sqlite3.Connection:
    path = db_path or DEFAULT_DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


@contextmanager
def db_session(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL,
            ml_user_id INTEGER NOT NULL UNIQUE,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS movies (
            movie_id INTEGER PRIMARY KEY,
            title TEXT NOT NULL,
            genres TEXT NOT NULL DEFAULT ''
        );
        CREATE TABLE IF NOT EXISTS ratings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            movie_id INTEGER NOT NULL,
            rating REAL NOT NULL,
            updated_at TEXT NOT NULL,
            UNIQUE (user_id, movie_id),
            FOREIGN KEY (user_id) REFERENCES users(id)
        );
        CREATE INDEX IF NOT EXISTS idx_ratings_user ON ratings(user_id);
        """
    )


def seed_movies_if_empty(conn: sqlite3.Connection) -> int:
    n = conn.execute("SELECT COUNT(*) FROM movies").fetchone()[0]
    if n > 0:
        return 0
    if not MOVIES_CSV.is_file():
        raise FileNotFoundError(f"未找到电影数据: {MOVIES_CSV}")
    df = pd.read_csv(MOVIES_CSV, encoding="utf-8")
    rows = [
        (int(r["movieId"]), str(r["title"]), str(r.get("genres", "") or ""))
        for _, r in df.iterrows()
    ]
    conn.executemany(
        "INSERT INTO movies (movie_id, title, genres) VALUES (?,?,?)", rows
    )
    return len(rows)


def _load_claimable_ml_user_ids() -> list[int]:
    if not RATINGS_CSV.is_file():
        raise FileNotFoundError(f"未找到评分数据: {RATINGS_CSV}")
    df = pd.read_csv(RATINGS_CSV, encoding="utf-8")
    df = df.dropna(subset=["userId", "movieId", "rating"])
    return sorted(df["userId"].astype(int).unique().tolist())


def allocate_ml_user_id(conn: sqlite3.Connection) -> int | None:
    pool = set(_load_claimable_ml_user_ids())
    rows = conn.execute("SELECT ml_user_id FROM users").fetchall()
    claimed = {int(r[0]) for r in rows}
    for uid in sorted(pool):
        if uid not in claimed:
            return uid
    return None


def validate_username(username: str) -> str:
    u = username.strip()
    if not _USERNAME_RE.match(u):
        raise ValueError("用户名需 3～32 位，仅字母数字、下划线或中文")
    return u


def create_user(conn: sqlite3.Connection, username: str, password_hash: str) -> int:
    ml_uid = allocate_ml_user_id(conn)
    if ml_uid is None:
        raise RuntimeError("可绑定的 MovieLens 用户已用尽，无法注册新账号")
    now = datetime.now(timezone.utc).isoformat()
    conn.execute(
        "INSERT INTO users (username, password_hash, ml_user_id, created_at) VALUES (?,?,?,?)",
        (username, password_hash, ml_uid, now),
    )
    return int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])


def get_user_by_username(conn: sqlite3.Connection, username: str) -> dict[str, Any] | None:
    row = conn.execute(
        "SELECT id, username, password_hash, ml_user_id, created_at FROM users WHERE username = ?",
        (username,),
    ).fetchone()
    return dict(row) if row else None


def get_user_by_id(conn: sqlite3.Connection, user_id: int) -> dict[str, Any] | None:
    row = conn.execute(
        "SELECT id, username, ml_user_id, created_at FROM users WHERE id = ?",
        (user_id,),
    ).fetchone()
    return dict(row) if row else None


def list_user_ratings(conn: sqlite3.Connection, user_id: int) -> list[dict[str, Any]]:
    cur = conn.execute(
        """
        SELECT id, movie_id, rating, updated_at FROM ratings
        WHERE user_id = ? ORDER BY updated_at DESC
        """,
        (user_id,),
    )
    return [dict(r) for r in cur.fetchall()]


def movie_exists(conn: sqlite3.Connection, movie_id: int) -> bool:
    row = conn.execute(
        "SELECT 1 FROM movies WHERE movie_id = ?", (movie_id,)
    ).fetchone()
    return row is not None


def upsert_rating(
    conn: sqlite3.Connection, user_id: int, movie_id: int, rating: float
) -> None:
    if not movie_exists(conn, movie_id):
        raise ValueError(f"电影 ID {movie_id} 不存在，请在电影浏览中确认后再评分")
    if rating < 0.5 or rating > 5.0:
        raise ValueError("评分须在 0.5～5.0 之间")
    step = rating * 10
    if abs(step - round(step)) > 1e-6:
        raise ValueError("评分须为 0.1 的倍数")
    now = datetime.now(timezone.utc).isoformat()
    conn.execute(
        """
        INSERT INTO ratings (user_id, movie_id, rating, updated_at)
        VALUES (?,?,?,?)
        ON CONFLICT(user_id, movie_id) DO UPDATE SET
            rating = excluded.rating,
            updated_at = excluded.updated_at
        """,
        (user_id, movie_id, float(rating), now),
    )


def delete_rating(
    conn: sqlite3.Connection, user_id: int, movie_id: int
) -> bool:
    cur = conn.execute(
        "DELETE FROM ratings WHERE user_id = ? AND movie_id = ?",
        (user_id, movie_id),
    )
    return cur.rowcount > 0


def overlay_tuples(conn: sqlite3.Connection, user_id: int) -> list[tuple[int, float]]:
    """与 merged_ratings 拼接用：(movie_id, rating)。"""
    cur = conn.execute(
        "SELECT movie_id, rating FROM ratings WHERE user_id = ?",
        (user_id,),
    )
    return [(int(r[0]), float(r[1])) for r in cur.fetchall()]


def movies_dataframe(conn: sqlite3.Connection) -> pd.DataFrame:
    return pd.read_sql_query(
        "SELECT movie_id, title, genres FROM movies ORDER BY movie_id", conn
    )


def init_db(db_path: Path | None = None) -> Path:
    with db_session(db_path) as conn:
        init_schema(conn)
        seed_movies_if_empty(conn)
    return db_path or DEFAULT_DB_PATH
