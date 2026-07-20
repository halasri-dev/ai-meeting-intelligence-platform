# NOT WIRED IN — future work. start_email_listener() is never called
# from api.py, main.py, or anywhere else in this repo (confirmed via
# repo-wide grep on 2026-07-21). This is a second, parallel workflow —
# manager replies to the approval email get parsed for extra tasks —
# that was built but never hooked up to the running app.

import time
from modules.email_reader import read_latest_email
from modules.llm_processor import process_manager_reply
from modules.task_assigner import assign_tasks
from modules.storage import get_all_meetings, save_tasks


def get_latest_meeting() -> dict:
    meetings = get_all_meetings()
    return meetings[0] if meetings else {}


def start_email_listener(poll_interval: int = 20):

    print("[workflow] Email listener started...")

    while True:

        try:
            email_data = read_latest_email()

            if email_data:

                reply_body = email_data.get("body", "")
                meeting_id = email_data.get("meeting_id")

                if not meeting_id:
                    meeting_id = get_latest_meeting().get("id", "unknown")

                extracted = process_manager_reply(reply_body)
                tasks = extracted.get("tasks", [])
                assigned = assign_tasks(tasks, source="auto_reply")
                save_tasks(meeting_id, assigned)

                print("[workflow] Reply processed")

            else:
                print("[workflow] No new emails")

        except Exception as e:
            print(f"[workflow] Error: {e}")

        time.sleep(poll_interval)