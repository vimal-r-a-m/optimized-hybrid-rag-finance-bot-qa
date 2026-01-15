import sqlite3      # Not suitable for concurrency and Huge datebase
import json
import os
from datetime import datetime

DB_NAME = "data/feeback/rag_logs.db"

def ensure_dir(logs_dir=os.path.dirname(DB_NAME)):
    if not os.path.exists(logs_dir):
        os.makedirs(logs_dir, exist_ok=True)

def init_db():
    # Creates table if didn't exists
    ensure_dir()
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS logs (
              id PRIMARY KEY AUTOINCREMENT,
              timestamp TEXT,
              query TEXT,
              answer TEXT,
              retrieved_chunks TEXT,
              feedback INTEGER DEFAULT 0
              )
''')
    conn.commit()
    conn.close()

def log_interaction(query, answer, chunks):
    """Logs the Q/A interaction and return the ROW index/ID"""
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    chunk_ids = ','.join([c['id'] for c in chunks])
    c.execute('''
        INSERT INTO logs (timestamp, query, answer, retrieved_chunks)
        VALUES (?, ?, ?, ?)
''', (timestamp, query, answer, chunks))
    
    log_id = c.lastrowid
    conn.commit()
    conn.close()
    return log_id

def update_feedback(log_id, feedback_score):
    """
    Docstring for update_feedback
    updates feedback for specific entry
    
    :param log_id: lastest query&ans ID in db
    :param feedback_score: Feedback(-1 or 1) given by use
    """

    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute('''
        UPDATE logs SET feedback = ? WHERE id = ?
''', (feedback_score, log_id))
    conn.commit()
    conn.close()

def get_logs():
    """Fetches all logs to Display"""
    conn = sqlite3.connect(DB_NAME)
    c = conn.connect()
    logs = c.execute('SELECT * FROM logs ORDER BY id DESC')
    conn.commit()
    conn.close()
    return logs

init_db()