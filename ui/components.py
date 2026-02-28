import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, List, Optional

import pandas as pd
import streamlit as st
from sqlalchemy.orm import Session

from core.memory import fetch_last_messages, fetch_messages_page

logger = logging.getLogger(__name__)
HISTORY_PAGE_SIZE = int(os.getenv('HISTORY_PAGE_SIZE', '8'))
MAX_CODE_PREVIEW_BYTES = int(os.getenv('MAX_CODE_PREVIEW_BYTES', str(256 * 1024)))
MAX_TABLE_PREVIEW_ROWS = int(os.getenv('MAX_TABLE_PREVIEW_ROWS', '1000'))
MAX_TABLE_PREVIEW_BYTES = int(os.getenv('MAX_TABLE_PREVIEW_BYTES', str(10 * 1024 * 1024)))


def _safe_str(v: Any, default: str = '') -> str:
    try:
        return default if v is None else str(v)
    except Exception:
        logger.exception("_safe_str conversion failed")
        return default


def _format_ts(ts: Optional[datetime]) -> str:
    if ts is None:
        return 'unknown time'
    try:
        return ts.strftime('%Y-%m-%d %H:%M')
    except Exception:
        logger.exception("_format_ts failed for %r", ts)
        return 'unknown time'


def _role(role: Any) -> str:
    r = _safe_str(role, 'assistant').lower().strip()
    return r if r in {'user', 'assistant', 'system'} else 'assistant'


def _read_text(path: Path, max_bytes: int = MAX_CODE_PREVIEW_BYTES) -> str:
    if path.stat().st_size > max_bytes:
        raise ValueError('File too large to preview')
    return path.read_text(encoding='utf-8')


def _render_msg(role: str, text: str, ts_label: str) -> None:
    avatar = '🧑' if role == 'user' else ('🤖' if role == 'assistant' else '⚙️')
    with st.chat_message(role if role in {'user', 'assistant'} else 'assistant', avatar=avatar):
        st.markdown(text or '')
        st.caption(ts_label)


def _render_artifact(art: Any) -> None:
    art_type = _safe_str(getattr(art, 'type', '')).lower()
    path_raw = getattr(art, 'path', None)
    if not path_raw:
        return
    path = Path(str(path_raw))
    if not path.exists():
        st.caption(f'Missing artifact: {path.name}')
        return

    if art_type == 'figure':
        st.image(str(path), use_container_width=True)
        return

    if art_type == 'table':
        if path.stat().st_size > MAX_TABLE_PREVIEW_BYTES:
            st.caption(f'Table saved: {path.name} (preview skipped: too large)')
            return
        try:
            if path.suffix.lower() == '.csv':
                df = pd.read_csv(path, nrows=MAX_TABLE_PREVIEW_ROWS)
            elif path.suffix.lower() in {'.xlsx', '.xls'}:
                df = pd.read_excel(path, nrows=MAX_TABLE_PREVIEW_ROWS)
            elif path.suffix.lower() in {'.parquet', '.pq'}:
                df = pd.read_parquet(path).head(MAX_TABLE_PREVIEW_ROWS)
            else:
                st.caption(f'Table saved: {path.name}')
                return
            st.dataframe(df, use_container_width=True)
        except Exception as e:
            logger.exception('table render failed')
            st.caption(f'Table saved: {path.name} (preview unavailable: {e})')
        return

    if art_type == 'code':
        with st.expander('Show generated code', expanded=False):
            try:
                st.code(_read_text(path), language='python')
            except Exception as e:
                logger.exception('Code preview failed: %s', e)
                st.caption(f'Code saved: {path.name} (preview unavailable: {e})')
        return

    st.caption(f'Artifact saved: {path.name}')


def _fetch(db: Session, session_id: int, show_all: bool, page: int) -> List[Any]:
    if show_all:
        return list(fetch_messages_page(db, session_id, page=page, page_size=HISTORY_PAGE_SIZE) or [])
    return list(fetch_last_messages(db, session_id, limit=HISTORY_PAGE_SIZE) or [])


def render_history(db: Session, session_id: int, show_all: bool = False, page: int = 1) -> None:
    try:
        msgs = list(reversed(_fetch(db, session_id, show_all, page)))
    except Exception:
        logger.exception('history fetch failed')
        st.error('Could not load chat history.')
        return

    if not msgs:
        st.info('No messages yet. Upload a dataset and ask a question.')
        return

    for msg in msgs:
        role = _role(getattr(msg, 'role', None))
        _render_msg(role, _safe_str(getattr(msg, 'text', None)), _format_ts(getattr(msg, 'created_at', None)))
        for art in (getattr(msg, 'artifacts', []) or []):
            _render_artifact(art)
