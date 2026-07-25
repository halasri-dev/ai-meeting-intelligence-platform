import os
import uuid
import hmac
import hashlib
import shutil
import sqlite3
import asyncio
from datetime import datetime
from typing import Optional

from fastapi import FastAPI, UploadFile, File, BackgroundTasks, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
from apscheduler.schedulers.background import BackgroundScheduler

load_dotenv()

from modules.transcriber import transcribe_audio, transcribe_with_speakers
from modules.task_assigner import assign_tasks
from modules.email_sender import send_manager_approval_email
from modules.approval_manager import approve_meeting, reject_meeting
from modules.slack_notifier import send_slack_notification
from modules.reminder_engine import run_reminder_engine
from modules.agents.graph import build_meeting_graph
from modules.agents.vector_store import ingest_meeting
from modules.agents.qa_agent import qa_agent
from modules.storage import (
    create_meeting, update_meeting, get_meeting,
    get_all_meetings, save_tasks, save_decisions, init_steps,
    update_step, get_steps, update_task_status,
    log_activity, update_task, delete_task,
    create_task, update_summary, get_activity_logs,
    get_employee_email, check_overdue_tasks,
    get_all_employees, DB_PATH,
)

# Compiled once at module load, not per-request — same reasoning as
# every other lazy-singleton in this project (Whisper model, pyannote
# pipeline, embedder): compiling a graph on every upload is wasted work.
MEETING_GRAPH = build_meeting_graph()

# =========================================================
# APP
# =========================================================

app = FastAPI(title="AI Meeting Intelligence Platform", version="2.0.0")

# Dashboard itself doesn't need this open (same-origin fetches aren't
# subject to CORS) — this only matters for cross-origin callers (a
# separate frontend, API testing tools). Defaults cover local dev;
# ALLOWED_ORIGINS lets a deployed URL be added without a code change.
_default_origins = "http://127.0.0.1:8000,http://localhost:8000"
allowed_origins = os.getenv("ALLOWED_ORIGINS", _default_origins).split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="static"), name="static")

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# =========================================================
# HMAC TOKEN
# =========================================================

APPROVAL_SECRET = os.getenv("APPROVAL_SECRET")

if not APPROVAL_SECRET:
    raise RuntimeError(
        "APPROVAL_SECRET is not set. Refusing to start with an insecure "
        "default — approve/reject links are HMAC-signed with this value, "
        "and a missing secret would mean anyone could forge a valid link. "
        "Set APPROVAL_SECRET in the environment before starting the app."
    )


def make_token(meeting_id: str) -> str:
    return hmac.new(
        APPROVAL_SECRET.encode(),
        meeting_id.encode(),
        hashlib.sha256,
    ).hexdigest()


def check_token(meeting_id: str, token: str) -> bool:
    return hmac.compare_digest(make_token(meeting_id), token)


# =========================================================
# PYDANTIC MODELS
# =========================================================

class TaskUpdate(BaseModel):
    task: str
    owner: str
    priority: str
    deadline: Optional[str] = None


class TaskCreate(BaseModel):
    task: str
    owner: str
    priority: str
    deadline: Optional[str] = None


class SummaryUpdate(BaseModel):
    summary: str


class EmployeeCreate(BaseModel):
    name: str
    email: str
    department: str
    role: str
    manager_name: Optional[str] = None


# =========================================================
# SCHEDULER — with misfire grace time to stop warnings
# =========================================================

scheduler = BackgroundScheduler(
    job_defaults={"misfire_grace_time": 3600}
)
scheduler.add_job(run_reminder_engine, "interval", hours=6, id="reminders")
scheduler.add_job(check_overdue_tasks, "interval", hours=1, id="overdue")


@app.on_event("startup")
def startup():
    scheduler.start()
    print("[scheduler] Started")


@app.on_event("shutdown")
def shutdown():
    scheduler.shutdown()


# =========================================================
# HELPERS
# =========================================================

def new_meeting_id() -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    uid = uuid.uuid4().hex[:6]
    return f"meeting_{ts}_{uid}"


# =========================================================
# ROUTES
# =========================================================

@app.get("/", response_class=HTMLResponse)
def home():
    with open("static/dashboard.html", encoding="utf-8") as f:
        return f.read()


@app.post("/upload")
async def upload_audio(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
):
    try:
        meeting_id = new_meeting_id()
        safe_name = file.filename.replace(" ", "_")

        audio_path = os.path.abspath(os.path.join(
            UPLOAD_DIR,
            f"{meeting_id}_{safe_name}"
        ))

        with open(audio_path, "wb") as buf:
            shutil.copyfileobj(file.file, buf)

        create_meeting(meeting_id, audio_path)
        init_steps(meeting_id)
        log_activity(meeting_id, "Meeting uploaded")

        background_tasks.add_task(process_pipeline, audio_path, meeting_id)

        return {"status": "processing", "meeting_id": meeting_id}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# =========================================================
# SSE — live pipeline progress
# =========================================================

@app.get("/stream/{meeting_id}")
async def stream_status(meeting_id: str):

    async def event_generator():

        last_steps = None

        for _ in range(200):

            await asyncio.sleep(1)

            meeting = get_meeting(meeting_id)

            if not meeting:
                break

            steps = get_steps(meeting_id)
            status = meeting.get("status")

            steps_str = str(steps)

            if steps_str != last_steps:
                last_steps = steps_str

                import json
                data = json.dumps({
                    "steps": steps,
                    "status": status,
                    "approval_status": meeting.get("approval_status"),
                })

                yield f"data: {data}\n\n"

            if status in ("processed", "failed"):
                yield "data: {\"done\": true}\n\n"
                break

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/status/{meeting_id}")
def get_status(meeting_id: str):
    meeting = get_meeting(meeting_id)
    if not meeting:
        raise HTTPException(status_code=404, detail="Not found")
    return {
        "meeting_id": meeting_id,
        "status": meeting.get("status"),
        "approval_status": meeting.get("approval_status"),
        "steps": get_steps(meeting_id),
    }


@app.get("/meetings")
def meetings(page: int = 1, limit: int = 20):
    all_m = get_all_meetings()
    start = (page - 1) * limit
    return {
        "total": len(all_m),
        "page": page,
        "meetings": all_m[start: start + limit],
    }


@app.get("/meetings/{meeting_id}")
def single_meeting(meeting_id: str):
    m = get_meeting(meeting_id)
    if not m:
        raise HTTPException(status_code=404, detail="Not found")
    return m


@app.get("/meetings/{meeting_id}/logs")
def logs(meeting_id: str):
    return get_activity_logs(meeting_id)


@app.get("/approve/{meeting_id}", response_class=HTMLResponse)
def approve(meeting_id: str, token: str = ""):
    if not check_token(meeting_id, token):
        return "<h1 style='color:red'>Invalid approval link</h1>"

    meeting = get_meeting(meeting_id)
    if not meeting:
        return "<h1>Meeting not found</h1>"

    approve_meeting(meeting)
    update_meeting(meeting_id, approval_status="approved", approved_by="Manager")
    log_activity(meeting_id, "Manager approved meeting")

    return f"""
    <html><body style="background:#020617;color:white;font-family:Arial;padding:40px">
        <h1>✅ Approved</h1>
        <p>Meeting: {meeting_id}</p>
        <p>Employee task emails sent.</p>
    </body></html>
    """


@app.get("/reject/{meeting_id}", response_class=HTMLResponse)
def reject(meeting_id: str, token: str = ""):
    if not check_token(meeting_id, token):
        return "<h1 style='color:red'>Invalid rejection link</h1>"

    reject_meeting(meeting_id)
    update_meeting(meeting_id, approval_status="rejected")
    log_activity(meeting_id, "Manager rejected meeting")

    return f"""
    <html><body style="background:#020617;color:white;font-family:Arial;padding:40px">
        <h1>❌ Rejected</h1>
        <p>Meeting: {meeting_id}</p>
        <p>Tasks were not distributed.</p>
    </body></html>
    """


@app.post("/tasks/{task_id}/status/{status}")
def change_status(task_id: int, status: str):
    if status not in ["pending", "in_progress", "completed"]:
        raise HTTPException(status_code=400, detail="Invalid status")
    update_task_status(task_id, status)
    log_activity("GENERAL", f"Task {task_id} → {status}")
    return {"message": "Updated"}


@app.put("/tasks/{task_id}")
async def edit_task(task_id: int, payload: TaskUpdate):
    update_task(
        task_id, payload.task, payload.owner,
        payload.priority, payload.deadline
    )
    log_activity("GENERAL", f"Task {task_id} edited")
    return {"message": "Updated"}


@app.delete("/tasks/{task_id}")
async def del_task(task_id: int):
    delete_task(task_id)
    log_activity("GENERAL", f"Task {task_id} deleted")
    return {"message": "Deleted"}


@app.post("/meetings/{meeting_id}/tasks")
async def add_task(meeting_id: str, payload: TaskCreate):
    email = get_employee_email(payload.owner)
    create_task(
        meeting_id, payload.task, payload.owner,
        payload.priority, payload.deadline, email
    )
    log_activity(meeting_id, "Task added manually")
    return {"message": "Task added"}


@app.put("/meetings/{meeting_id}/summary")
async def edit_summary(meeting_id: str, payload: SummaryUpdate):
    update_summary(meeting_id, payload.summary)
    log_activity(meeting_id, "Summary edited")
    return {"message": "Updated"}


@app.get("/analytics")
def analytics():
    meetings = get_all_meetings()
    total_tasks = completed = high = pending_approvals = overdue = 0

    for m in meetings:
        if m.get("approval_status") == "pending":
            pending_approvals += 1
        for t in m.get("tasks", []):
            total_tasks += 1
            if t.get("status") == "completed":
                completed += 1
            if t.get("priority") == "High":
                high += 1
            if t.get("is_overdue") == 1:
                overdue += 1

    rate = int((completed / total_tasks) * 100) if total_tasks else 0

    return {
        "total_meetings": len(meetings),
        "total_tasks": total_tasks,
        "high_priority": high,
        "completion_rate": rate,
        "pending_approvals": pending_approvals,
        "overdue_tasks": overdue,
    }


@app.post("/employees")
async def add_employee(payload: EmployeeCreate):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    try:
        cursor.execute(
            """
            INSERT INTO employees
                (name, email, department, role, manager_name, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                payload.name, payload.email, payload.department,
                payload.role, payload.manager_name,
                datetime.now().isoformat(),
            ),
        )
        conn.commit()
    except sqlite3.IntegrityError:
        raise HTTPException(status_code=400, detail="Employee already exists")
    finally:
        conn.close()
    return {"message": "Employee added"}


@app.get("/employees")
def employees():
    return get_all_employees()


@app.delete("/employees/{employee_id}")
def del_employee(employee_id: int):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM employees WHERE id=?", (employee_id,))
    conn.commit()
    conn.close()
    return {"message": "Removed"}


@app.get("/employee/task/{task_id}/start", response_class=HTMLResponse)
def task_start(task_id: int):
    update_task_status(task_id, "in_progress")
    return f"""
    <html><body style="background:#020617;color:white;font-family:Arial;padding:40px">
        <h1>🚀 Task Started</h1><p>Task {task_id} is now in progress.</p>
    </body></html>
    """


@app.get("/employee/task/{task_id}/complete", response_class=HTMLResponse)
def task_complete(task_id: int):
    update_task_status(task_id, "completed")
    return f"""
    <html><body style="background:#020617;color:white;font-family:Arial;padding:40px">
        <h1>✅ Task Completed</h1><p>Task {task_id} marked as done.</p>
    </body></html>
    """


# =========================================================
# PIPELINE — now with speaker-aware transcription
# =========================================================
# ADD THIS IMPORT at the top with other imports
from fastapi.responses import HTMLResponse, StreamingResponse, FileResponse
import io
# =========================================================
# SEARCH
# =========================================================

@app.get("/search")
def search_meetings(q: str = ""):

    if not q or len(q.strip()) < 2:
        return {"results": [], "query": q}

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    query = f"%{q.strip()}%"

    cursor.execute(
        """
        SELECT id, summary, transcript, status,
               approval_status, created_at
        FROM meetings
        WHERE
            LOWER(transcript) LIKE LOWER(?)
            OR LOWER(summary) LIKE LOWER(?)
        ORDER BY created_at DESC
        LIMIT 20
        """,
        (query, query)
    )

    meetings = cursor.fetchall()
    results = []

    for m in meetings:
        d = dict(m)

        transcript = d.get("transcript", "") or ""
        q_lower = q.lower()
        t_lower = transcript.lower()

        snippet = ""
        idx = t_lower.find(q_lower)

        if idx != -1:
            start = max(0, idx - 80)
            end = min(len(transcript), idx + len(q) + 80)
            snippet = "..." + transcript[start:end] + "..."

        d["snippet"] = snippet
        d.pop("transcript", None)
        results.append(d)

    conn.close()

    return {"results": results, "query": q}


# =========================================================
# Q&A (RAG over past meetings)
# =========================================================

@app.get("/ask")
def ask_question(q: str = ""):

    if not q or len(q.strip()) < 3:
        return {"answer": "", "source_meeting_ids": [], "query": q}

    result = qa_agent(q.strip())

    return {
        "answer": result["answer"],
        "source_meeting_ids": result["source_meeting_ids"],
        "query": q,
    }


# =========================================================
# PDF EXPORT
# =========================================================

@app.get("/meetings/{meeting_id}/export/pdf")
def export_pdf(meeting_id: str):

    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.lib import colors
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer,
        Table, TableStyle, HRFlowable
    )

    meeting = get_meeting(meeting_id)

    if not meeting:
        raise HTTPException(status_code=404, detail="Meeting not found")

    logs = get_activity_logs(meeting_id)

    buffer = io.BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=2*cm,
        leftMargin=2*cm,
        topMargin=2*cm,
        bottomMargin=2*cm,
    )

    styles = getSampleStyleSheet()

    # Custom styles
    title_style = ParagraphStyle(
        "CustomTitle",
        parent=styles["Title"],
        fontSize=20,
        textColor=colors.HexColor("#1e40af"),
        spaceAfter=6,
    )

    heading_style = ParagraphStyle(
        "CustomHeading",
        parent=styles["Heading2"],
        fontSize=13,
        textColor=colors.HexColor("#1e40af"),
        spaceBefore=16,
        spaceAfter=6,
        borderPad=4,
    )

    body_style = ParagraphStyle(
        "CustomBody",
        parent=styles["Normal"],
        fontSize=10,
        leading=15,
        spaceAfter=4,
    )

    meta_style = ParagraphStyle(
        "Meta",
        parent=styles["Normal"],
        fontSize=9,
        textColor=colors.HexColor("#64748b"),
        spaceAfter=4,
    )

    small_style = ParagraphStyle(
        "Small",
        parent=styles["Normal"],
        fontSize=9,
        leading=13,
        spaceAfter=3,
    )

    story = []

    # ── HEADER ──────────────────────────────────────────
    story.append(Paragraph("🤖 AI Meeting Intelligence Platform", title_style))
    story.append(Paragraph("Meeting Report", styles["Heading2"]))
    story.append(HRFlowable(width="100%", thickness=1,
                            color=colors.HexColor("#1e40af")))
    story.append(Spacer(1, 12))

    # ── MEETING META ────────────────────────────────────
    story.append(Paragraph("Meeting Details", heading_style))

    meta_data = [
        ["Meeting ID", meeting_id],
        ["Date", (meeting.get("created_at") or "")[:10]],
        ["Status", meeting.get("status", "").upper()],
        ["Approval", meeting.get("approval_status", "").upper()],
        ["Approved By", meeting.get("approved_by") or "—"],
    ]

    meta_table = Table(meta_data, colWidths=[4*cm, 13*cm])
    meta_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#e0e7ff")),
        ("TEXTCOLOR", (0, 0), (0, -1), colors.HexColor("#1e40af")),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("ROWBACKGROUNDS", (1, 0), (1, -1),
         [colors.white, colors.HexColor("#f8fafc")]),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#e2e8f0")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("PADDING", (0, 0), (-1, -1), 6),
    ]))

    story.append(meta_table)
    story.append(Spacer(1, 12))

    # ── AI SUMMARY ──────────────────────────────────────
    story.append(Paragraph("AI Generated Summary", heading_style))
    story.append(HRFlowable(width="100%", thickness=0.5,
                            color=colors.HexColor("#e2e8f0")))
    story.append(Spacer(1, 6))

    summary = meeting.get("summary") or "No summary available."
    story.append(Paragraph(summary, body_style))
    story.append(Spacer(1, 12))

    # ── TASKS ────────────────────────────────────────────
    tasks = meeting.get("tasks", [])
    story.append(Paragraph(f"Action Items ({len(tasks)})", heading_style))
    story.append(HRFlowable(width="100%", thickness=0.5,
                            color=colors.HexColor("#e2e8f0")))
    story.append(Spacer(1, 6))

    if tasks:
        task_data = [["#", "Task", "Owner", "Priority", "Deadline", "Status"]]

        for i, t in enumerate(tasks, 1):
            task_data.append([
                str(i),
                Paragraph(t.get("task", ""), small_style),
                t.get("owner", ""),
                t.get("priority", ""),
                t.get("deadline") or "—",
                t.get("status", "").replace("_", " ").title(),
            ])

        task_table = Table(
            task_data,
            colWidths=[0.8*cm, 6.5*cm, 2.5*cm, 2*cm, 2.5*cm, 2.5*cm]
        )

        priority_colors = {
            "High": colors.HexColor("#fee2e2"),
            "Medium": colors.HexColor("#fef9c3"),
            "Low": colors.HexColor("#dcfce7"),
        }

        task_style = TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e40af")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#e2e8f0")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("PADDING", (0, 0), (-1, -1), 6),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1),
             [colors.white, colors.HexColor("#f8fafc")]),
        ])

        for i, t in enumerate(tasks, 1):
            p = t.get("priority", "Medium")
            bg = priority_colors.get(p, colors.white)
            task_style.add("BACKGROUND", (3, i), (3, i), bg)

        task_table.setStyle(task_style)
        story.append(task_table)

    else:
        story.append(Paragraph("No tasks extracted.", meta_style))

    story.append(Spacer(1, 16))

    # ── TRANSCRIPT ───────────────────────────────────────
    story.append(Paragraph("Full Transcript", heading_style))
    story.append(HRFlowable(width="100%", thickness=0.5,
                            color=colors.HexColor("#e2e8f0")))
    story.append(Spacer(1, 6))

    transcript = meeting.get("transcript") or "No transcript available."

    for line in transcript.split("\n"):
        line = line.strip()
        if not line:
            continue
        if ":" in line[:20]:
            parts = line.split(":", 1)
            speaker = parts[0].strip()
            text = parts[1].strip() if len(parts) > 1 else ""
            story.append(Paragraph(
                f'<b><font color="#1e40af">{speaker}:</font></b> {text}',
                small_style
            ))
        else:
            story.append(Paragraph(line, small_style))

    story.append(Spacer(1, 16))

    # ── ACTIVITY LOG ─────────────────────────────────────
    story.append(Paragraph("Activity Log", heading_style))
    story.append(HRFlowable(width="100%", thickness=0.5,
                            color=colors.HexColor("#e2e8f0")))
    story.append(Spacer(1, 6))

    if logs:
        log_data = [["Timestamp", "Action"]]

        for log in reversed(logs):
            ts = (log.get("created_at") or "")[:19].replace("T", " ")
            log_data.append([ts, log.get("action", "")])

        log_table = Table(log_data, colWidths=[5*cm, 12*cm])
        log_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e40af")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#e2e8f0")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("PADDING", (0, 0), (-1, -1), 5),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1),
             [colors.white, colors.HexColor("#f8fafc")]),
        ]))

        story.append(log_table)

    else:
        story.append(Paragraph("No activity logs.", meta_style))

    # ── FOOTER ───────────────────────────────────────────
    story.append(Spacer(1, 20))
    story.append(HRFlowable(width="100%", thickness=1,
                            color=colors.HexColor("#e2e8f0")))
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        f"Generated by AI Meeting Intelligence Platform — {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        meta_style
    ))

    doc.build(story)
    buffer.seek(0)

    return StreamingResponse(
        buffer,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f"attachment; filename=meeting_{meeting_id}.pdf"
        }
    )
def process_pipeline(audio_path: str, meeting_id: str):

    try:
        print(f"[pipeline] Start: {meeting_id}")

        # The meeting record (with a real created_at) already exists —
        # create_meeting() ran in /upload before this background task
        # started. Used as the anchor for resolving relative deadlines
        # ("tomorrow", "Friday") in the Action Item Agent.
        meeting_date = get_meeting(meeting_id)["created_at"][:10]

        # STEP 1 — Transcription
        update_step(meeting_id, 1, "in_progress", "Transcribing audio...")

        use_speakers = os.getenv("USE_SPEAKER_DIARIZATION", "false").lower() == "true"

        if use_speakers:
            result_raw = transcribe_with_speakers(audio_path)
            transcript = result_raw["full_transcript"]
        else:
            transcript = transcribe_audio(audio_path, meeting_id)

        update_step(meeting_id, 1, "done", "Audio transcribed")
        log_activity(meeting_id, "Transcription complete")

        # STEP 2 — AI Analysis (LangGraph: Summarizer, Action Item,
        # Decision Tracker agents in parallel, then conflict detection
        # and the Judge if a real conflict is found)
        update_step(meeting_id, 2, "in_progress", "Analysing with AI agents...")
        graph_result = MEETING_GRAPH.invoke({
            "transcript": transcript,
            "meeting_date": meeting_date,
        })
        summary = graph_result.get("summary", "")

        # Field-name adapter: the graph's TaskItem uses "text" for the
        # description, but save_tasks()/the tasks table expect "task" —
        # mapping explicitly here rather than teaching storage.py two
        # different task shapes.
        tasks = [
            {
                "task": t["text"],
                "owner": t["owner"],
                "priority": t["priority"],
                "deadline": t["deadline"],
            }
            for t in graph_result.get("final_tasks", [])
        ]
        decisions = [
            {"decision_text": d["text"], "made_by": d["made_by"]}
            for d in graph_result.get("final_decisions", [])
        ]

        update_step(
            meeting_id, 2, "done",
            f"{len(tasks)} task(s), {len(decisions)} decision(s) extracted by AI agents"
        )
        log_activity(
            meeting_id,
            f"AI agents extracted {len(tasks)} task(s), {len(decisions)} decision(s)"
        )

        # STEP 3 — Task Assignment
        update_step(meeting_id, 3, "in_progress", "Assigning tasks...")
        assigned = assign_tasks(tasks)
        update_step(meeting_id, 3, "done", "Tasks assigned to employees")

        # STEP 4 — Save
        update_meeting(
            meeting_id,
            transcript=transcript,
            summary=summary,
            status="processed",
            approval_status="pending",
        )
        save_tasks(meeting_id, assigned)
        save_decisions(meeting_id, decisions)
        meeting_data = get_meeting(meeting_id)
        log_activity(meeting_id, "Meeting saved")

        # Index for Q&A — best-effort, protects its own errors
        # internally (see vector_store.ingest_meeting), so a failure
        # here never marks the meeting itself as failed
        ingest_meeting(meeting_id, transcript, meeting_data.get("created_at", ""))
        log_activity(meeting_id, "Indexed for Q&A")

        # STEP 5 — Approval Email
        update_step(meeting_id, 4, "in_progress", "Sending approval email...")
        meeting_data["_approval_token"] = make_token(meeting_id)
        send_manager_approval_email(meeting_data)
        update_step(meeting_id, 4, "done", "Approval email sent to manager")
        log_activity(meeting_id, "Approval email sent")

        # STEP 6 — Slack
        update_step(meeting_id, 5, "in_progress", "Sending Slack notification...")
        send_slack_notification(meeting_data)
        update_step(meeting_id, 5, "done", "Slack notification sent")
        log_activity(meeting_id, "Slack notification sent")

        print(f"[pipeline] Done: {meeting_id}")

    except Exception as e:
        print(f"[pipeline] FAILED: {e}")
        update_meeting(meeting_id, status="failed")
        log_activity(meeting_id, f"Pipeline failed: {e}")