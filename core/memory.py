import logging
from typing import List, Optional

from sqlalchemy.orm import Session

from .db import Message

logger = logging.getLogger(__name__)


def fetch_last_messages(db: Session, session_id: int, limit: int = 5) -> List[Message]:
    """Fetch latest N messages for a session (newest first)."""
    return (
        db.query(Message)
        .filter(Message.session_id == session_id)
        .order_by(Message.created_at.desc())
        .limit(limit)
        .all()
    )


def fetch_messages_page(db: Session, session_id: int, page: int, page_size: int = 5) -> List[Message]:
    """Fetch paginated messages for a session (newest first)."""
    offset = max(0, (int(page) - 1) * int(page_size))
    return (
        db.query(Message)
        .filter(Message.session_id == session_id)
        .order_by(Message.created_at.desc())
        .offset(offset)
        .limit(page_size)
        .all()
    )


def save_message(
    db: Session,
    session_id: int,
    role: str,
    text: str,
    run_id: Optional[str] = None,
    commit: bool = True,
) -> Message:
    """Save a message. Use commit=False when batching writes in a transaction."""
    m = Message(session_id=session_id, role=role, text=text, run_id=run_id)
    db.add(m)
    if commit:
        db.commit()
        db.refresh(m)
    else:
        db.flush()
    return m
