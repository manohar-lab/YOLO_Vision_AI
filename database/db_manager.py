"""
SQLite Database Manager for YOLO Vision AI
Stores detection sessions, event details, and historical analytics.
"""

import sqlite3
import os
import pandas as pd
from datetime import datetime
from typing import List, Dict, Any, Optional

DB_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(DB_DIR, "history.db")


class DatabaseManager:
    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self):
        """Creates the sessions and detection_records tables if they do not exist."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            # Sessions Table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    start_time TEXT NOT NULL,
                    end_time TEXT,
                    source_type TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    device_used TEXT NOT NULL,
                    total_detections INTEGER DEFAULT 0,
                    unique_objects INTEGER DEFAULT 0,
                    avg_fps REAL DEFAULT 0.0,
                    avg_confidence REAL DEFAULT 0.0
                )
            """)

            # Detection Records Table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS detection_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    class_name TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    track_id INTEGER,
                    bbox_x1 REAL,
                    bbox_y1 REAL,
                    bbox_x2 REAL,
                    bbox_y2 REAL,
                    FOREIGN KEY (session_id) REFERENCES sessions (session_id) ON DELETE CASCADE
                )
            """)
            
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_records_session ON detection_records(session_id)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_records_class ON detection_records(class_name)")
            conn.commit()

    def create_session(self, session_id: str, source_type: str, model_name: str, device_used: str) -> str:
        """Starts a new detection session."""
        start_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO sessions (session_id, start_time, source_type, model_name, device_used)
                VALUES (?, ?, ?, ?, ?)
            """, (session_id, start_time, source_type, model_name, device_used))
            conn.commit()
        return session_id

    def log_detections(self, session_id: str, detections: List[Dict[str, Any]]):
        """Batch inserts detection records for high-speed logging."""
        if not detections:
            return
        
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        records = [
            (
                session_id,
                now,
                d.get("class_name", "unknown"),
                float(d.get("confidence", 0.0)),
                d.get("track_id", None),
                float(d.get("bbox", [0, 0, 0, 0])[0]),
                float(d.get("bbox", [0, 0, 0, 0])[1]),
                float(d.get("bbox", [0, 0, 0, 0])[2]),
                float(d.get("bbox", [0, 0, 0, 0])[3]),
            )
            for d in detections
        ]
        
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.executemany("""
                INSERT INTO detection_records (
                    session_id, timestamp, class_name, confidence, track_id,
                    bbox_x1, bbox_y1, bbox_x2, bbox_y2
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, records)
            conn.commit()

    def finalize_session(self, session_id: str, total_detections: int, unique_objects: int, avg_fps: float, avg_confidence: float):
        """Updates summary statistics when a session ends."""
        end_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                UPDATE sessions
                SET end_time = ?,
                    total_detections = ?,
                    unique_objects = ?,
                    avg_fps = ?,
                    avg_confidence = ?
                WHERE session_id = ?
            """, (end_time, total_detections, unique_objects, avg_fps, avg_confidence, session_id))
            conn.commit()

    def get_recent_sessions(self, limit: int = 25) -> pd.DataFrame:
        """Retrieves recent session summaries as a pandas DataFrame."""
        with self._get_connection() as conn:
            query = """
                SELECT session_id, start_time, end_time, source_type, model_name, 
                       device_used, total_detections, unique_objects, 
                       ROUND(avg_fps, 1) as avg_fps, 
                       ROUND(avg_confidence * 100, 1) as avg_confidence_pct
                FROM sessions
                ORDER BY start_time DESC
                LIMIT ?
            """
            return pd.read_sql_query(query, conn, params=(limit,))

    def get_session_records(self, session_id: str) -> pd.DataFrame:
        """Retrieves all detection instances belonging to a specific session."""
        with self._get_connection() as conn:
            query = """
                SELECT id, timestamp, class_name, ROUND(confidence * 100, 1) as confidence_pct,
                       track_id, ROUND(bbox_x1, 1) as x1, ROUND(bbox_y1, 1) as y1,
                       ROUND(bbox_x2, 1) as x2, ROUND(bbox_y2, 1) as y2
                FROM detection_records
                WHERE session_id = ?
                ORDER BY id ASC
            """
            return pd.read_sql_query(query, conn, params=(session_id,))

    def get_class_distribution(self, session_id: Optional[str] = None) -> pd.DataFrame:
        """Returns detected object class counts across a session or overall."""
        with self._get_connection() as conn:
            if session_id:
                query = """
                    SELECT class_name, COUNT(*) as count, ROUND(AVG(confidence) * 100, 1) as avg_conf_pct
                    FROM detection_records
                    WHERE session_id = ?
                    GROUP BY class_name
                    ORDER BY count DESC
                """
                return pd.read_sql_query(query, conn, params=(session_id,))
            else:
                query = """
                    SELECT class_name, COUNT(*) as count, ROUND(AVG(confidence) * 100, 1) as avg_conf_pct
                    FROM detection_records
                    GROUP BY class_name
                    ORDER BY count DESC
                """
                return pd.read_sql_query(query, conn)

    def export_session_to_csv(self, session_id: str, file_path: str) -> bool:
        """Exports a single session's records to a CSV report."""
        df = self.get_session_records(session_id)
        if not df.empty:
            df.to_csv(file_path, index=False)
            return True
        return False

    def export_all_to_csv(self, file_path: str) -> bool:
        """Exports all detection records to a CSV report."""
        with self._get_connection() as conn:
            query = "SELECT * FROM detection_records ORDER BY id ASC"
            df = pd.read_sql_query(query, conn)
            df.to_csv(file_path, index=False)
            return True

    def clear_all_history(self):
        """Clears all records and sessions."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM detection_records")
            cursor.execute("DELETE FROM sessions")
            conn.commit()
