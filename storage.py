from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Dict, List, Tuple


class SQLiteStorage:
    def __init__(self, db_path: str = "bot.db") -> None:
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS ratings (
                    user_id INTEGER,
                    movie_title TEXT,
                    rating REAL,
                    is_implicit INTEGER DEFAULT 0,  -- 0 = ручная, 1 = теневая (клик)
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (user_id, movie_title)
                )
            """)

    def upsert_rating(self, user_id: int, movie_title: str, rating: float, is_implicit: bool = False):
        """
        is_implicit=True означает, что это теневая оценка за клик.
        """
        with sqlite3.connect(self.db_path) as conn:
            # Важная логика: теневая оценка НЕ должна затирать реальную!
            if is_implicit:
                # Проверяем, есть ли уже оценка
                existing = conn.execute(
                    "SELECT is_implicit FROM ratings WHERE user_id = ? AND movie_title = ?",
                    (user_id, movie_title)
                ).fetchone()

                # Если оценка уже есть и она РЕАЛЬНАЯ (is_implicit=0), ничего не делаем
                if existing and existing[0] == 0:
                    return

            conn.execute("""
                INSERT INTO ratings (user_id, movie_title, rating, is_implicit)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(user_id, movie_title) DO UPDATE SET
                    rating = excluded.rating,
                    is_implicit = excluded.is_implicit
                WHERE excluded.is_implicit = 0 OR ratings.is_implicit = 1
            """, (user_id, movie_title, rating, 1 if is_implicit else 0))

    def get_user_ratings(self, telegram_user_id: int) -> Dict[str, float]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT movie_title, rating FROM user_ratings WHERE telegram_user_id = ? ORDER BY movie_title",
                (telegram_user_id,),
            ).fetchall()
        return {row["movie_title"]: float(row["rating"]) for row in rows}

    def delete_rating(self, telegram_user_id: int, movie_title: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM user_ratings WHERE telegram_user_id = ? AND movie_title = ?",
                (telegram_user_id, movie_title),
            )
            conn.commit()
            return cur.rowcount > 0

    def top_user_movies(self, user_id: int, limit: int = 20):
        with sqlite3.connect(self.db_path) as conn:
            # Выбираем только те, что пользователь поставил сам
            cur = conn.execute("""
                SELECT movie_title, rating FROM ratings 
                WHERE user_id = ? AND is_implicit = 0
                ORDER BY timestamp DESC LIMIT ?
            """, (user_id, limit))
            return cur.fetchall()

    # А вот этот метод должен возвращать ВСЁ (и явное, и теневое) для движка!
    def get_user_ratings_for_engine(self, user_id: int):
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute(
                "SELECT movie_title, rating FROM ratings WHERE user_id = ?",
                (user_id,)
            )
            return {row[0]: row[1] for row in cur.fetchall()}