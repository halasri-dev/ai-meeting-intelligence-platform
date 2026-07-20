import os
import requests
from dotenv import load_dotenv

load_dotenv()

SLACK_WEBHOOK_URL = os.getenv("SLACK_WEBHOOK_URL")


def send_slack_notification(meeting: dict):

    if not SLACK_WEBHOOK_URL:
        print("[slack] No webhook URL configured")
        return

    tasks = meeting.get("tasks", [])

    task_lines = "\n".join(
        f"• {t.get('owner')} → {t.get('task')} [{t.get('priority')}]"
        for t in tasks
    )

    text = (
        f"🤖 *AI Meeting Processed*\n\n"
        f"📝 *Summary:*\n{meeting.get('summary')}\n\n"
        f"📌 *Tasks ({len(tasks)}):*\n{task_lines}"
    )

    try:
        response = requests.post(
            SLACK_WEBHOOK_URL,
            json={"text": text},
            timeout=10,
        )
        print(f"[slack] Sent — status {response.status_code}")

    except Exception as e:
        print(f"[slack] ERROR: {e}")