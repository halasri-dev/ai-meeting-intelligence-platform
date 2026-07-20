# NOT WIRED IN — future work. Nothing in api.py or main.py calls this;
# it's only consumed by modules/workflow.py's start_email_listener,
# which is itself never started anywhere. Confirmed via repo-wide grep
# on 2026-07-21.

import imaplib
import email
import os
from email.header import decode_header
from dotenv import load_dotenv

load_dotenv()

IMAP_EMAIL = os.getenv("IMAP_EMAIL")
IMAP_PASSWORD = os.getenv("IMAP_PASSWORD")
IMAP_HOST = "imap.gmail.com"
IMAP_PORT = 993


def _decode_header(value: str) -> str:
    try:
        parts = decode_header(value)
        result = ""
        for part, charset in parts:
            if isinstance(part, bytes):
                result += part.decode(charset or "utf-8", errors="replace")
            else:
                result += str(part)
        return result
    except Exception:
        return str(value)


def _get_body(msg) -> str:
    if msg.is_multipart():
        for part in msg.walk():
            if part.get_content_type() == "text/plain":
                return part.get_payload(decode=True).decode(
                    "utf-8", errors="replace"
                )
    return msg.get_payload(decode=True).decode("utf-8", errors="replace")


def read_latest_email() -> dict:

    try:
        mail = imaplib.IMAP4_SSL(IMAP_HOST, IMAP_PORT)
        mail.login(IMAP_EMAIL, IMAP_PASSWORD)
        mail.select("INBOX")

        status, messages = mail.search(None, "UNSEEN")

        if not messages[0]:
            mail.logout()
            return {}

        latest_id = messages[0].split()[-1]
        status, msg_data = mail.fetch(latest_id, "(RFC822)")
        msg = email.message_from_bytes(msg_data[0][1])

        subject = _decode_header(msg.get("Subject", ""))
        sender = _decode_header(msg.get("From", ""))
        body = _get_body(msg)

        meeting_id = None
        if "MEETING_ID:" in subject:
            meeting_id = subject.split("MEETING_ID:")[1].split("|")[0].strip()

        mail.store(latest_id, "+FLAGS", "\\Seen")
        mail.logout()

        return {
            "subject": subject,
            "sender": sender,
            "body": body,
            "meeting_id": meeting_id,
        }

    except Exception as e:
        print(f"[email_reader] ERROR: {e}")
        return {}