"""
Кэш для хранения ответов RAG (SQLite).
Ключ = хэш(вопрос + услуга), чтобы одинаковый вопрос для разных услуг кэшировался отдельно.
"""

import sqlite3
import hashlib
import json
from datetime import datetime
from typing import Optional, Dict, Any
import os


class RAGCache:
    def __init__(self, db_path: str = "rag_cache.db"):
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        conn = sqlite3.connect(self.db_path)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS cache (
                query_hash   TEXT PRIMARY KEY,
                query        TEXT NOT NULL,
                service_key  TEXT NOT NULL,
                answer       TEXT NOT NULL,
                context      TEXT,
                created_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.commit()
        conn.close()

    def _hash(self, query: str, service_key: str) -> str:
        normalized = " ".join(query.lower().strip().split()) + "|" + service_key
        return hashlib.sha256(normalized.encode()).hexdigest()

    def get(self, query: str, service_key: str) -> Optional[Dict[str, Any]]:
        conn = sqlite3.connect(self.db_path)
        row = conn.execute(
            "SELECT query, service_key, answer, context, created_at FROM cache WHERE query_hash = ?",
            (self._hash(query, service_key),),
        ).fetchone()
        conn.close()

        if row:
            return {
                "query": row[0],
                "service_key": row[1],
                "answer": row[2],
                "context": json.loads(row[3]) if row[3] else None,
                "created_at": row[4],
                "from_cache": True,
            }
        return None

    def set(self, query: str, service_key: str, answer: str, context: list = None):
        conn = sqlite3.connect(self.db_path)
        conn.execute(
            """INSERT OR REPLACE INTO cache
               (query_hash, query, service_key, answer, context, created_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (
                self._hash(query, service_key),
                query,
                service_key,
                answer,
                json.dumps(context, ensure_ascii=False) if context else None,
                datetime.now().isoformat(),
            ),
        )
        conn.commit()
        conn.close()

    def clear(self):
        conn = sqlite3.connect(self.db_path)
        conn.execute("DELETE FROM cache")
        conn.commit()
        conn.close()

    def get_stats(self) -> Dict[str, Any]:
        conn = sqlite3.connect(self.db_path)
        count = conn.execute("SELECT COUNT(*) FROM cache").fetchone()[0]
        dates = conn.execute("SELECT MIN(created_at), MAX(created_at) FROM cache").fetchone()
        conn.close()
        return {
            "total_entries": count,
            "oldest_entry": dates[0],
            "newest_entry": dates[1],
            "db_size_mb": os.path.getsize(self.db_path) / (1024 * 1024) if os.path.exists(self.db_path) else 0,
        }
