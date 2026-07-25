from datetime import datetime
from modules.storage import get_employee_email


def assign_tasks(tasks: list, source: str = "meeting") -> list:

    assigned = []

    for task in tasks:

        owner = task.get("owner", "").strip()
        email = get_employee_email(owner)

        print(f"[assigner] Owner: '{owner}' -> Email: {email}")

        assigned.append({
            **task,
            "owner": owner,
            "status": "pending",
            "assigned_at": datetime.now().isoformat(),
            "employee_email": email,
        })

    return assigned