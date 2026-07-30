import sqlite3
import os
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

DB_PATH = os.getenv("DB_PATH", "data/meetings.db")

os.makedirs("data", exist_ok=True)

# =========================================================
# INIT DATABASE
# =========================================================

def init_db():

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS meetings (
        id TEXT PRIMARY KEY,
        audio_file TEXT,
        transcript TEXT,
        summary TEXT,
        status TEXT,
        approval_status TEXT DEFAULT 'pending',
        approved_by TEXT,
        approved_at TEXT,
        rejection_reason TEXT,
        created_by TEXT,
        created_at TEXT
    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS tasks (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        meeting_id TEXT,
        task TEXT,
        owner TEXT,
        employee_email TEXT,
        deadline TEXT,
        priority TEXT,
        status TEXT DEFAULT 'pending',
        assigned_at TEXT,
        updated_at TEXT,
        completed_at TEXT,
        edited_by TEXT,
        edited_at TEXT,
        completion_notes TEXT,
        is_overdue INTEGER DEFAULT 0
    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS decisions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        meeting_id TEXT,
        decision_text TEXT,
        made_by TEXT,
        created_at TEXT
    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS employees (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT UNIQUE,
        email TEXT,
        department TEXT,
        role TEXT,
        manager_name TEXT,
        is_active INTEGER DEFAULT 1,
        created_at TEXT
    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS activity_logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        meeting_id TEXT,
        action TEXT,
        created_at TEXT
    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS pipeline_steps (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        meeting_id TEXT,
        step_index INTEGER,
        step_name TEXT,
        status TEXT DEFAULT 'pending',
        message TEXT,
        updated_at TEXT
    )
    """)

    conn.commit()
    conn.close()

init_db()

# =========================================================
# MEETINGS
# =========================================================

def create_meeting(meeting_id, audio_file, created_by="system"):

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute(
        """
        INSERT INTO meetings (
            id, audio_file, transcript, summary,
            status, approval_status, created_by, created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            meeting_id, audio_file, "", "",
            "processing", "pending",
            created_by, datetime.now().isoformat(),
        )
    )

    conn.commit()
    conn.close()


def update_meeting(
    meeting_id,
    transcript=None,
    summary=None,
    status=None,
    approval_status=None,
    approved_by=None,
    rejection_reason=None,
):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    if transcript is not None:
        cursor.execute(
            "UPDATE meetings SET transcript=? WHERE id=?",
            (transcript, meeting_id)
        )

    if summary is not None:
        cursor.execute(
            "UPDATE meetings SET summary=? WHERE id=?",
            (summary, meeting_id)
        )

    if status is not None:
        cursor.execute(
            "UPDATE meetings SET status=? WHERE id=?",
            (status, meeting_id)
        )

    if approval_status is not None:
        cursor.execute(
            """
            UPDATE meetings
            SET approval_status=?, approved_at=?
            WHERE id=?
            """,
            (approval_status, datetime.now().isoformat(), meeting_id)
        )

    if approved_by is not None:
        cursor.execute(
            "UPDATE meetings SET approved_by=? WHERE id=?",
            (approved_by, meeting_id)
        )

    if rejection_reason is not None:
        cursor.execute(
            "UPDATE meetings SET rejection_reason=? WHERE id=?",
            (rejection_reason, meeting_id)
        )

    conn.commit()
    conn.close()


def get_meeting(meeting_id):

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    cursor.execute(
        "SELECT * FROM meetings WHERE id=?",
        (meeting_id,)
    )

    meeting = cursor.fetchone()

    if not meeting:
        conn.close()
        return None

    meeting_dict = dict(meeting)

    cursor.execute(
        """
        SELECT * FROM tasks
        WHERE meeting_id=?
        ORDER BY id ASC
        """,
        (meeting_id,)
    )

    meeting_dict["tasks"] = [
        dict(t) for t in cursor.fetchall()
    ]

    cursor.execute(
        """
        SELECT * FROM decisions
        WHERE meeting_id=?
        ORDER BY id ASC
        """,
        (meeting_id,)
    )

    meeting_dict["decisions"] = [
        dict(d) for d in cursor.fetchall()
    ]

    conn.close()
    return meeting_dict


def get_all_meetings():

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    cursor.execute(
        "SELECT * FROM meetings ORDER BY created_at DESC"
    )

    meetings = cursor.fetchall()
    results = []

    for m in meetings:
        d = dict(m)
        cursor.execute(
            """
            SELECT * FROM tasks
            WHERE meeting_id=?
            ORDER BY id ASC
            """,
            (m["id"],)
        )
        d["tasks"] = [dict(t) for t in cursor.fetchall()]

        cursor.execute(
            """
            SELECT * FROM decisions
            WHERE meeting_id=?
            ORDER BY id ASC
            """,
            (m["id"],)
        )
        d["decisions"] = [dict(dec) for dec in cursor.fetchall()]

        results.append(d)

    conn.close()
    return results


def update_summary(meeting_id, summary):

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        "UPDATE meetings SET summary=? WHERE id=?",
        (summary, meeting_id)
    )
    conn.commit()
    conn.close()

# =========================================================
# TASKS
# =========================================================

def save_tasks(meeting_id, tasks):

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    for task in tasks:
        cursor.execute(
            """
            INSERT INTO tasks (
                meeting_id, task, owner, employee_email,
                deadline, priority, status, assigned_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                meeting_id,
                task.get("task"),
                task.get("owner"),
                task.get("employee_email"),
                task.get("deadline"),
                task.get("priority"),
                task.get("status", "pending"),
                datetime.now().isoformat(),
            )
        )

    conn.commit()
    conn.close()


# =========================================================
# DECISIONS
# =========================================================

def save_decisions(meeting_id, decisions):

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    for decision in decisions:
        cursor.execute(
            """
            INSERT INTO decisions (
                meeting_id, decision_text, made_by, created_at
            )
            VALUES (?, ?, ?, ?)
            """,
            (
                meeting_id,
                decision.get("decision_text"),
                decision.get("made_by"),
                datetime.now().isoformat(),
            )
        )

    conn.commit()
    conn.close()


def create_task(
    meeting_id, task, owner,
    priority, deadline, employee_email=None
):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute(
        """
        INSERT INTO tasks (
            meeting_id, task, owner, employee_email,
            deadline, priority, status, assigned_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            meeting_id, task, owner, employee_email,
            deadline, priority, "pending",
            datetime.now().isoformat(),
        )
    )

    conn.commit()
    conn.close()


def update_task(task_id, task, owner, priority, deadline, edited_by="manager"):

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute(
        """
        UPDATE tasks
        SET task=?, owner=?, priority=?, deadline=?,
            edited_by=?, edited_at=?
        WHERE id=?
        """,
        (
            task, owner, priority, deadline,
            edited_by, datetime.now().isoformat(),
            task_id,
        )
    )

    conn.commit()
    conn.close()


def delete_task(task_id):

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM tasks WHERE id=?", (task_id,))
    conn.commit()
    conn.close()


def update_task_status(task_id, status, completion_notes=None):

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    completed_at = (
        datetime.now().isoformat()
        if status == "completed" else None
    )

    cursor.execute(
        """
        UPDATE tasks
        SET status=?, updated_at=?, completed_at=?, completion_notes=?
        WHERE id=?
        """,
        (
            status, datetime.now().isoformat(),
            completed_at, completion_notes,
            task_id,
        )
    )

    conn.commit()
    conn.close()


def check_overdue_tasks():

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("SELECT id, deadline, status FROM tasks")
    tasks = cursor.fetchall()

    for task_id, deadline, status in tasks:

        if not deadline or status == "completed":
            continue

        try:
            if datetime.fromisoformat(deadline) < datetime.now():
                cursor.execute(
                    "UPDATE tasks SET is_overdue=1 WHERE id=?",
                    (task_id,)
                )
        except Exception:
            pass

    conn.commit()
    conn.close()

# =========================================================
# EMPLOYEES
# =========================================================

def get_employee_email(name):

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute(
        "SELECT email FROM employees WHERE name=?",
        (name,)
    )

    row = cursor.fetchone()
    conn.close()

    return row[0] if row else None


def get_employee_email(name):

    if not name:
        return None

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute(
        "SELECT email FROM employees WHERE LOWER(name)=LOWER(?)",
        (name.strip(),)
    )

    row = cursor.fetchone()
    conn.close()

    return row[0] if row else None

# =========================================================
# ACTIVITY LOGS
# =========================================================

def log_activity(meeting_id, action):

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute(
        """
        INSERT INTO activity_logs (meeting_id, action, created_at)
        VALUES (?, ?, ?)
        """,
        (meeting_id, action, datetime.now().isoformat())
    )

    conn.commit()
    conn.close()


def get_activity_logs(meeting_id):

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT * FROM activity_logs
        WHERE meeting_id=?
        ORDER BY id DESC
        """,
        (meeting_id,)
    )

    logs = cursor.fetchall()
    conn.close()

    return [dict(l) for l in logs]

# =========================================================
# PIPELINE STEPS — stored in DB (not in-memory)
# =========================================================

STEP_NAMES = [
    "Upload",
    "Transcription",
    "AI Analysis",
    "Task Assignment",
    "Manager Review",
    "Slack Notification",
]


def init_steps(meeting_id):

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute(
        "DELETE FROM pipeline_steps WHERE meeting_id=?",
        (meeting_id,)
    )

    for i, name in enumerate(STEP_NAMES):
        status = "done" if i == 0 else "pending"
        message = "Audio uploaded" if i == 0 else ""

        cursor.execute(
            """
            INSERT INTO pipeline_steps (
                meeting_id, step_index, step_name,
                status, message, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                meeting_id, i, name,
                status, message,
                datetime.now().isoformat(),
            )
        )

    conn.commit()
    conn.close()


def update_step(meeting_id, index, status, message):

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute(
        """
        UPDATE pipeline_steps
        SET status=?, message=?, updated_at=?
        WHERE meeting_id=? AND step_index=?
        """,
        (
            status, message,
            datetime.now().isoformat(),
            meeting_id, index,
        )
    )

    conn.commit()
    conn.close()


def get_steps(meeting_id):

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT step_name, status, message
        FROM pipeline_steps
        WHERE meeting_id=?
        ORDER BY step_index ASC
        """,
        (meeting_id,)
    )

    steps = cursor.fetchall()
    conn.close()

    return [dict(s) for s in steps]
def get_all_employees():

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    cursor.execute(
        "SELECT * FROM employees WHERE is_active=1 ORDER BY name"
    )

    employees = cursor.fetchall()
    conn.close()

    return [dict(e) for e in employees]


def get_employee_email(name):

    if not name:
        return None

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute(
        "SELECT email FROM employees WHERE LOWER(name)=LOWER(?)",
        (name.strip(),)
    )

    row = cursor.fetchone()
    conn.close()

    return row[0] if row else None