import sqlite3
from pathlib import Path
from datetime import datetime, timezone


# --------------------------------
# DATABASE CONFIGURATION
# --------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

LOG_DIR = BASE_DIR / "logs"
LOG_DIR.mkdir(exist_ok=True)

DB_PATH = LOG_DIR / "rag_metrics.db"


# --------------------------------
# CREATE DATABASE TABLE
# --------------------------------

def initialize_database():

    with sqlite3.connect(DB_PATH) as connection:

        cursor = connection.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS request_logs (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                question TEXT NOT NULL,

                model TEXT,

                cache_hit INTEGER DEFAULT 0,

                route TEXT,

                retrieval_latency REAL,

                generation_latency REAL,

                total_latency REAL,

                input_tokens INTEGER,

                output_tokens INTEGER,

                estimated_cost REAL,

                status TEXT,

                created_at TEXT

            )
        """)

        connection.commit()


# --------------------------------
# LOG REQUEST
# --------------------------------

def log_request(
    question,
    model=None,
    cache_hit=False,
    route=None,
    retrieval_latency=0,
    generation_latency=0,
    total_latency=0,
    input_tokens=0,
    output_tokens=0,
    estimated_cost=0,
    status="success"
):

    with sqlite3.connect(DB_PATH) as connection:

        cursor = connection.cursor()

        cursor.execute("""
            INSERT INTO request_logs (

                question,
                model,
                cache_hit,
                route,
                retrieval_latency,
                generation_latency,
                total_latency,
                input_tokens,
                output_tokens,
                estimated_cost,
                status,
                created_at

            )

            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (

            question,
            model,
            int(cache_hit),
            route,
            retrieval_latency,
            generation_latency,
            total_latency,
            input_tokens,
            output_tokens,
            estimated_cost,
            status,
            datetime.now(timezone.utc).isoformat()

        ))

        connection.commit()


# --------------------------------
# INITIALIZE DATABASE
# --------------------------------

initialize_database()