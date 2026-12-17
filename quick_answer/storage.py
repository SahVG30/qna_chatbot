"""Read and write the local chat history file."""

import json
import uuid
from pathlib import Path


CHAT_FILE = Path(__file__).resolve().parent.parent / "chat_history.json"


def load_chat():
    """Load the last saved conversation, or create a new one."""
    if CHAT_FILE.exists():
        data = json.loads(CHAT_FILE.read_text(encoding="utf-8"))
        return data["thread_id"], data["history"]
    return str(uuid.uuid4()), []


def save_chat(thread_id, history):
    """Save the conversation so it is available after an app restart."""
    data = {"thread_id": thread_id, "history": history}
    CHAT_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")
