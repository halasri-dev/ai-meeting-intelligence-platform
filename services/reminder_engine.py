from datetime import datetime
from modules.storage import get_all_meetings
from modules.email_sender import send_email


def run_reminder_engine():

    print("[reminder] Running reminder check...")

    meetings = get_all_meetings()
    sent = 0

    for meeting in meetings:

        for task in meeting.get("tasks", []):

            deadline = task.get("deadline")
            status = task.get("status")
            email = task.get("employee_email")

            if not deadline or not email:
                continue

            if status == "completed":
                continue

            try:
                deadline_date = datetime.fromisoformat(deadline)
                days_left = (deadline_date - datetime.now()).days

                if 0 <= days_left <= 1:

                    send_email(
                        email,
                        "⚠️ Task Deadline Reminder",
                        f"""
                        <html><body style="background:#020617;color:white;
                                          font-family:Arial;padding:30px">
                            <h2>⚠️ Task Due Soon</h2>
                            <p><b>Task:</b> {task.get('task')}</p>
                            <p><b>Deadline:</b> {deadline}</p>
                            <p><b>Priority:</b> {task.get('priority')}</p>
                            <p>Please complete this task as soon as possible.</p>
                        </body></html>
                        """,
                    )

                    sent += 1

            except Exception as e:
                print(f"[reminder] Error: {e}")

    print(f"[reminder] Done — {sent} reminders sent")