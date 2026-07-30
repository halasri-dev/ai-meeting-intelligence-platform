from modules.storage import update_meeting
from modules.email_sender import send_employee_task_email


def approve_meeting(meeting: dict):

    update_meeting(meeting["id"], approval_status="approved")

    for task in meeting.get("tasks", []):
        send_employee_task_email(task, meeting)


def reject_meeting(meeting_id: str):

    update_meeting(meeting_id, approval_status="rejected")