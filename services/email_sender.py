import os
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from dotenv import load_dotenv

load_dotenv()

FROM_EMAIL = os.getenv("FROM_EMAIL")
MANAGER_EMAIL = os.getenv("MANAGER_EMAIL")
APP_URL = os.getenv("APP_URL")
SMTP_PASSWORD = os.getenv("SMTP_PASSWORD")


def send_email(to_email: str, subject: str, body: str):

    try:
        msg = MIMEMultipart()
        msg["From"] = FROM_EMAIL
        msg["To"] = to_email
        msg["Subject"] = subject
        msg.attach(MIMEText(body, "html"))

        server = smtplib.SMTP("smtp.gmail.com", 587)
        server.starttls()
        server.login(FROM_EMAIL, SMTP_PASSWORD)
        server.send_message(msg)
        server.quit()

        print(f"[email] Sent -> {to_email}")

    except Exception as e:
        print(f"[email] ERROR: {e}")


def send_manager_approval_email(meeting: dict):

    meeting_id = meeting.get("id")
    token = meeting.get("_approval_token", "")

    approve_link = f"{APP_URL}/approve/{meeting_id}?token={token}"
    reject_link = f"{APP_URL}/reject/{meeting_id}?token={token}"

    task_html = ""

    for task in meeting.get("tasks", []):

        color = {"High": "#ef4444", "Low": "#22c55e"}.get(
            task.get("priority"), "#f59e0b"
        )

        task_html += f"""
        <div style="background:#1e293b;padding:14px;margin-top:10px;
                    border-radius:10px;border-left:4px solid {color}">
            <p><b>Task:</b> {task.get('task')}</p>
            <p><b>Owner:</b> {task.get('owner')}</p>
            <p><b>Priority:</b>
                <span style="color:{color};font-weight:bold">
                    {task.get('priority')}
                </span>
            </p>
            <p><b>Deadline:</b> {task.get('deadline') or 'Not specified'}</p>
        </div>
        """

    body = f"""
    <html><body style="background:#020617;color:white;
                       font-family:Arial;padding:30px">
        <h1>🤖 AI Meeting — Approval Required</h1>
        <p><b>Meeting ID:</b> {meeting_id}</p>
        <div style="background:#1e293b;padding:20px;border-radius:12px;margin:20px 0">
            <h3>📝 AI Summary</h3>
            <p>{meeting.get('summary')}</p>
        </div>
        <h2>📌 Extracted Tasks ({len(meeting.get('tasks', []))})</h2>
        {task_html}
        <br><br>
        <a href="{approve_link}">
            <button style="background:#22c55e;color:black;border:none;
                           padding:14px 28px;border-radius:10px;
                           font-weight:bold;font-size:16px;cursor:pointer;
                           margin-right:15px">
                ✅ Approve &amp; Send Tasks
            </button>
        </a>
        <a href="{reject_link}">
            <button style="background:#ef4444;color:white;border:none;
                           padding:14px 28px;border-radius:10px;
                           font-weight:bold;font-size:16px;cursor:pointer">
                ❌ Reject Meeting
            </button>
        </a>
        <p style="color:#64748b;margin-top:30px;font-size:12px">
            Secure one-time link. Do not forward this email.
        </p>
    </body></html>
    """

    send_email(
        MANAGER_EMAIL,
        f"[AI Meeting] Approval Required — {meeting_id}",
        body,
    )


def send_employee_task_email(task: dict, meeting: dict):

    email = task.get("employee_email")

    if not email:
        print(f"[email] No email for: {task.get('owner')}")
        return

    start_link = f"{APP_URL}/employee/task/{task['id']}/start"
    complete_link = f"{APP_URL}/employee/task/{task['id']}/complete"

    color = {"High": "#ef4444", "Low": "#22c55e"}.get(
        task.get("priority"), "#f59e0b"
    )

    body = f"""
    <html><body style="background:#020617;color:white;
                       font-family:Arial;padding:30px">
        <h1>📋 New Task Assigned</h1>
        <p><b>Meeting:</b> {meeting.get('id')}</p>
        <div style="background:#1e293b;padding:20px;border-radius:12px;margin:10px 0">
            <h3>📝 Meeting Summary</h3>
            <p>{meeting.get('summary')}</p>
        </div>
        <div style="background:#1e293b;padding:20px;border-radius:12px;
                    margin-top:20px;border-left:4px solid {color}">
            <p><b>Task:</b> {task.get('task')}</p>
            <p><b>Priority:</b>
                <span style="color:{color};font-weight:bold">
                    {task.get('priority')}
                </span>
            </p>
            <p><b>Deadline:</b> {task.get('deadline') or 'Not specified'}</p>
            <p><b>Status:</b> Pending</p>
        </div>
        <br>
        <a href="{start_link}">
            <button style="background:#38bdf8;color:black;border:none;
                           padding:14px 22px;border-radius:10px;
                           font-weight:bold;cursor:pointer;margin-right:15px">
                🚀 Start Task
            </button>
        </a>
        <a href="{complete_link}">
            <button style="background:#22c55e;color:black;border:none;
                           padding:14px 22px;border-radius:10px;
                           font-weight:bold;cursor:pointer">
                ✅ Mark Completed
            </button>
        </a>
    </body></html>
    """

    send_email(email, "📋 New Task Assigned — Action Required", body)