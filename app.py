import logging
import os
import secrets
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from core.auth import create_user, get_user_by_email, verify_password
from core.db import (
    Artifact,
    Dataset,
    Session as ChatSession,
    SessionLocal,
    init_db,
)
from core.memory import save_message
from core.orchestrator import run_qa_pipeline
from core.schema import profile_dataframe

# ------------------------------------------------------------------------------
# App bootstrap
# ------------------------------------------------------------------------------

load_dotenv()

# Initialize DB once at startup
init_db()

st.set_page_config(
    page_title="DataWhiz",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------------------

APP_NAME = "DataWhiz"
APP_SUBTITLE = "Private Analytics"
DATA_DIR = Path(os.getenv("APP_DATA_DIR", "data"))
RUNS_DIR = Path(os.getenv("APP_RUNS_DIR", "runs"))

# File upload guardrails
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "50"))
ALLOWED_EXTENSIONS = {".csv", ".xlsx"}

# History paging
HISTORY_PAGE_SIZE = 5

# ------------------------------------------------------------------------------
# Logging
# ------------------------------------------------------------------------------

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=LOG_LEVEL,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("app")

# ------------------------------------------------------------------------------
# Utility helpers
# ------------------------------------------------------------------------------


def utcnow() -> datetime:
    """Timezone-aware UTC now."""
    return datetime.now(timezone.utc)


def ensure_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)


def sanitize_filename(name: str) -> str:
    """
    Minimal filename sanitization to reduce path traversal / weird chars.
    Keeps alnum, dot, dash, underscore. Replaces others with underscore.
    """
    safe = "".join(c if c.isalnum() or c in {".", "-", "_"} else "_" for c in name)
    # Prevent hidden/empty names
    safe = safe.strip("._") or f"file_{secrets.token_hex(4)}"
    return safe


def file_size_mb(file_obj) -> float:
    """
    Best-effort file size in MB for Streamlit UploadedFile.
    """
    try:
        # UploadedFile supports getbuffer()
        return len(file_obj.getbuffer()) / (1024 * 1024)
    except Exception:
        return 0.0


def is_allowed_file(filename: str) -> bool:
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


def init_session_state() -> None:
    """Initialize all expected session state keys to avoid scattered defaults."""
    defaults = {
        "user_id": None,
        "current_session_id": None,
        "active_dataset_id": None,
        "show_all": False,
        "page": 1,
        "processed_upload_ids": set(),  # Track uploaded file IDs to avoid reprocessing
    }
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)


@contextmanager
def db_session_scope():
    """
    Transaction-safe SQLAlchemy session scope for Streamlit requests.
    Rolls back on errors and always closes session.
    """
    db = SessionLocal()
    try:
        yield db
        db.commit()
    except SQLAlchemyError:
        db.rollback()
        logger.exception("Database error")
        raise
    except Exception:
        db.rollback()
        logger.exception("Unexpected error in DB session")
        raise
    finally:
        db.close()


def safe_db_commit(db: Session, context: str = "db operation") -> bool:
    try:
        db.commit()
        return True
    except SQLAlchemyError:
        db.rollback()
        logger.exception("DB commit failed during %s", context)
        st.error(f"A database error occurred during {context}. Please try again.")
        return False


def get_current_user_id() -> int:
    uid = st.session_state.get("user_id")
    if not uid:
        raise RuntimeError("User is not authenticated.")
    return int(uid)


def get_or_create_chat_session(db: Session, user_id: int) -> int:
    """Ensure current chat session exists and belongs to user."""
    if st.session_state.get("current_session_id"):
        cs = (
            db.query(ChatSession)
            .filter(
                ChatSession.id == st.session_state.current_session_id,
                ChatSession.user_id == user_id,
            )
            .first()
        )
        if cs:
            return cs.id
        # stale/invalid session id in state
        st.session_state.current_session_id = None

    latest = (
        db.query(ChatSession)
        .filter(ChatSession.user_id == user_id)
        .order_by(ChatSession.created_at.desc())
        .first()
    )
    if latest:
        st.session_state.current_session_id = latest.id
        return latest.id

    new_session = ChatSession(user_id=user_id, name="My Chat")
    db.add(new_session)
    db.flush()  # get ID without full commit yet
    st.session_state.current_session_id = new_session.id
    return new_session.id


def get_active_dataset_for_user(db: Session, user_id: int) -> Optional[Dataset]:
    dataset_id = st.session_state.get("active_dataset_id")
    if not dataset_id:
        return None
    return (
        db.query(Dataset)
        .filter(Dataset.id == dataset_id, Dataset.user_id == user_id)
        .first()
    )


def persist_uploaded_dataset(db: Session, user_id: int, uploaded_file) -> Optional[Dataset]:
    """
    Read uploaded file safely, profile it, save as parquet, and persist dataset metadata.
    Returns Dataset on success, None on failure (and displays Streamlit error).
    """
    original_name = uploaded_file.name or "uploaded_file"
    safe_name = sanitize_filename(original_name)

    if not is_allowed_file(safe_name):
        st.error("Unsupported file type. Please upload a CSV or XLSX file.")
        return None

    size_mb = file_size_mb(uploaded_file)
    if size_mb > MAX_UPLOAD_MB:
        st.error(f"File is too large ({size_mb:.1f} MB). Max allowed is {MAX_UPLOAD_MB} MB.")
        return None

    try:
        # Parse input
        suffix = Path(safe_name).suffix.lower()
        if suffix == ".csv":
            df = pd.read_csv(uploaded_file)
        elif suffix == ".xlsx":
            df = pd.read_excel(uploaded_file)
        else:
            st.error("Unsupported file type.")
            return None

        if df.empty:
            st.error("Uploaded dataset is empty.")
            return None

        prof = profile_dataframe(df)

        # Ensure storage dirs exist
        ensure_dirs()

        # Use deterministic, collision-resistant storage name
        timestamp = utcnow().strftime("%Y%m%dT%H%M%SZ")
        rand = secrets.token_hex(4)
        parquet_name = f"user{user_id}_{timestamp}_{rand}_{safe_name}.parquet"
        parquet_path = DATA_DIR / parquet_name

        df.to_parquet(parquet_path, index=False)

        ds = Dataset(
            user_id=user_id,
            name=original_name,
            path=str(parquet_path),
            schema_signature=prof.get("schema_signature"),
            profile_json=prof,
            row_count=int(len(df)),
        )
        db.add(ds)
        db.flush()  # assign ID

        st.session_state.active_dataset_id = ds.id
        st.success(f"Loaded dataset: {original_name} ({len(df):,} rows)")
        logger.info("Dataset uploaded | user_id=%s dataset_id=%s name=%s", user_id, ds.id, original_name)
        return ds

    except Exception as e:
        logger.exception("Failed to read/process uploaded file")
        st.error(f"Failed to read file: {e}")
        return None


# ------------------------------------------------------------------------------
# UI: Authentication
# ------------------------------------------------------------------------------


def auth_view(db: Session) -> None:
    st.title(f"🔐 {APP_NAME}")
    st.caption("Sign in or create an account")

    tabs = st.tabs(["Sign In", "Sign Up"])

    with tabs[0]:
        with st.form("signin", clear_on_submit=False):
            email = st.text_input("Email", placeholder="you@company.com").strip().lower()
            password = st.text_input("Password", type="password")
            submit_signin = st.form_submit_button("Sign In", use_container_width=True)

            if submit_signin:
                if not email or not password:
                    st.error("Email and password are required.")
                    return

                try:
                    user = get_user_by_email(db, email)
                    if not user or not verify_password(password, user.password_hash):
                        st.error("Invalid credentials")
                        return

                    st.session_state.user_id = user.id
                    logger.info("User signed in | user_id=%s", user.id)
                    st.success("Signed in")
                    st.rerun()

                except Exception:
                    logger.exception("Sign-in failure")
                    st.error("Could not sign in. Please try again.")

    with tabs[1]:
        with st.form("signup", clear_on_submit=False):
            email = st.text_input("Email", key="su_email", placeholder="you@company.com").strip().lower()
            password = st.text_input("Password", type="password", key="su_pwd")
            submit_signup = st.form_submit_button("Create Account", use_container_width=True)

            if submit_signup:
                if not email or not password:
                    st.error("Email and password are required.")
                    return

                # Minimal client-side policy; enforce stronger policy in core.auth too.
                if len(password) < 8:
                    st.error("Password must be at least 8 characters.")
                    return

                try:
                    if get_user_by_email(db, email):
                        st.error("Email already registered")
                        return

                    user = create_user(db, email, password)
                    db.flush()

                    st.session_state.user_id = user.id
                    logger.info("User signed up | user_id=%s", user.id)
                    st.success("Account created and signed in")
                    st.rerun()

                except Exception:
                    logger.exception("Sign-up failure")
                    st.error("Could not create account. Please try again.")


# ------------------------------------------------------------------------------
# UI: Sidebar
# ------------------------------------------------------------------------------


def render_sidebar(db: Session) -> None:
    user_id = get_current_user_id()

    st.sidebar.title("Workspace")

    # --- Chat session selector ---
    st.sidebar.markdown("### Chat Session")

    sessions = (
        db.query(ChatSession)
        .filter(ChatSession.user_id == user_id)
        .order_by(ChatSession.created_at.desc())
        .all()
    )

    if sessions:
        session_map: Dict[str, int] = {}
        for s in sessions:
            # created_at may be naive depending on DB config; format defensively
            created_label = s.created_at.strftime("%Y-%m-%d %H:%M") if s.created_at else "unknown"
            label = f"{s.name} • {created_label}"
            # avoid collisions in labels
            if label in session_map:
                label = f"{label} • {s.id}"
            session_map[label] = s.id

        existing_current = st.session_state.get("current_session_id")
        options = list(session_map.keys())

        # Preselect current session if present
        default_idx = 0
        if existing_current in session_map.values():
            default_idx = list(session_map.values()).index(existing_current)

        pick = st.sidebar.selectbox("Select chat", options=options, index=default_idx)
        st.session_state.current_session_id = session_map[pick]
    else:
        cs = ChatSession(user_id=user_id, name="My Chat")
        db.add(cs)
        db.flush()
        st.session_state.current_session_id = cs.id
        logger.info("Created initial chat session | user_id=%s session_id=%s", user_id, cs.id)

    col1, col2 = st.sidebar.columns(2)
    with col1:
        if st.button("New Chat", use_container_width=True):
            new_name = f"Chat {utcnow().strftime('%H:%M:%S')}"
            cs = ChatSession(user_id=user_id, name=new_name)
            db.add(cs)
            db.flush()
            st.session_state.current_session_id = cs.id
            logger.info("Created new chat | user_id=%s session_id=%s", user_id, cs.id)
            safe_db_commit(db, "creating chat session")
            st.rerun()

    with col2:
        if st.button("Sign Out", use_container_width=True):
            for k in ["user_id", "current_session_id", "active_dataset_id", "show_all", "page", "processed_upload_ids"]:
                st.session_state.pop(k, None)
            st.success("Signed out")
            st.rerun()

    # --- Dataset upload/select ---
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Dataset")

    uploaded = st.sidebar.file_uploader(
        f"Upload CSV/XLSX (max {MAX_UPLOAD_MB} MB)",
        type=["csv", "xlsx"],
        accept_multiple_files=False,
        help="Files are stored server-side as Parquet after profiling.",
    )

    if uploaded is not None:
        # Create unique ID based on file name and size to detect if it's a new upload
        upload_id = f"{uploaded.name}_{file_size_mb(uploaded)}"
        
        # Only process if we haven't seen this file before
        if upload_id not in st.session_state.processed_upload_ids:
            persist_uploaded_dataset(db, user_id, uploaded)
            safe_db_commit(db, "saving uploaded dataset")
            st.session_state.processed_upload_ids.add(upload_id)

    datasets = (
        db.query(Dataset)
        .filter(Dataset.user_id == user_id)
        .order_by(Dataset.created_at.desc())
        .all()
    )

    if datasets:
        ds_map: Dict[str, int] = {}
        for d in datasets:
            label = f"{d.name} • {getattr(d, 'row_count', '?')} rows"
            if label in ds_map:
                label = f"{label} • {d.id}"
            ds_map[label] = d.id

        options = list(ds_map.keys())
        current_ds = st.session_state.get("active_dataset_id")
        default_idx = 0
        if current_ds in ds_map.values():
            default_idx = list(ds_map.values()).index(current_ds)

        picked_ds = st.sidebar.selectbox("Select dataset", options=options, index=default_idx)
        st.session_state.active_dataset_id = ds_map[picked_ds]
    else:
        st.sidebar.info("No datasets uploaded yet.")

    # --- History controls ---
    st.sidebar.markdown("---")
    st.sidebar.markdown("### History")

    st.session_state.show_all = st.sidebar.checkbox(
        "Load older messages",
        value=bool(st.session_state.get("show_all", False)),
    )

    if st.session_state.show_all:
        st.session_state.page = int(
            st.sidebar.number_input(
                f"Page ({HISTORY_PAGE_SIZE} msgs/page)",
                min_value=1,
                value=int(st.session_state.get("page", 1)),
                step=1,
            )
        )
    else:
        st.session_state.page = 1


# ------------------------------------------------------------------------------
# Core chat flow
# ------------------------------------------------------------------------------


def render_chat_history(db: Session) -> None:
    # Lazy import so app can still load even if UI module is temporarily broken
    try:
        from ui.components import render_history
    except Exception:
        logger.exception("Failed to import ui.components.render_history")
        st.error("Failed to load chat history UI component.")
        return

    session_id = st.session_state.get("current_session_id")
    if not session_id:
        st.info("Create or select a chat session to begin.")
        return

    try:
        render_history(
            db,
            session_id,
            show_all=bool(st.session_state.get("show_all", False)),
            page=int(st.session_state.get("page", 1)),
        )
    except Exception:
        logger.exception("Failed rendering chat history")
        st.error("Could not render chat history.")


def persist_artifacts(db: Session, assistant_msg_id: int, art: Dict[str, Any]) -> None:
    """Persist generated artifacts defensively."""
    if not art:
        return

    for t in art.get("tables", []) or []:
        if t.get("path"):
            db.add(
                Artifact(
                    message_id=assistant_msg_id,
                    type="table",
                    name=t.get("name", "table"),
                    path=t["path"],
                )
            )

    for f in art.get("figures", []) or []:
        if f.get("path"):
            db.add(
                Artifact(
                    message_id=assistant_msg_id,
                    type="figure",
                    name=f.get("name", "figure"),
                    path=f["path"],
                )
            )

    code_art = art.get("code") or {}
    if code_art.get("path"):
        db.add(
            Artifact(
                message_id=assistant_msg_id,
                type="code",
                name=code_art.get("name", "code.py"),
                path=code_art["path"],
            )
        )


def process_query(db: Session, ds: Dataset, question: str) -> None:
    """
    Runs end-to-end query processing:
    - save user message
    - load dataset
    - run pipeline
    - save assistant response + artifacts
    """
    session_id = st.session_state.get("current_session_id")
    user_id = get_current_user_id()

    if not session_id:
        st.error("No active chat session found.")
        return

    # Verify session ownership
    owned_session = (
        db.query(ChatSession)
        .filter(ChatSession.id == session_id, ChatSession.user_id == user_id)
        .first()
    )
    if not owned_session:
        st.error("Invalid chat session.")
        return

    question = (question or "").strip()
    if not question:
        st.warning("Please enter a question.")
        return

    if len(question) > 20_000:
        st.error("Question is too long. Please keep it under 20,000 characters.")
        return

    # Save user message first
    try:
        user_msg = save_message(db, session_id, "user", question)
        db.flush()
    except Exception:
        logger.exception("Failed to save user message")
        st.error("Could not save your message.")
        return

    # Load dataset
    try:
        data_path = Path(ds.path)
        if not data_path.exists():
            st.error("Dataset file not found on server. Please re-upload it.")
            return

        df = pd.read_parquet(data_path)
        if df.empty:
            st.error("Selected dataset is empty.")
            return

    except Exception as e:
        logger.exception("Failed to load dataset | dataset_id=%s", ds.id)
        st.error(f"Failed to load dataset: {e}")
        return

    # Run orchestration pipeline
    payload: Optional[Dict[str, Any]] = None
    try:
        run_dir = RUNS_DIR / f"session_{session_id}" / f"msg_{user_msg.id}"
        run_dir.mkdir(parents=True, exist_ok=True)

        with st.spinner("Planning, generating code, and executing locally..."):
            payload, _ = run_qa_pipeline(
                df=df,
                question=question,
                run_dir=run_dir,
                max_retries=5,
            )

    except TypeError:
        # Fallback to positional signature compatibility
        try:
            run_dir = RUNS_DIR / f"session_{session_id}" / f"msg_{user_msg.id}"
            run_dir.mkdir(parents=True, exist_ok=True)

            with st.spinner("Planning, generating code, and executing locally..."):
                payload, _ = run_qa_pipeline(
                    df,
                    question,
                    run_dir,
                    max_retries=5,
                )
        except Exception:
            logger.exception("Pipeline execution failed (fallback signature)")
            st.error("Analysis pipeline failed. Please try again.")
            return
    except Exception:
        logger.exception("Pipeline execution failed")
        st.error("Analysis pipeline failed. Please try again.")
        return

    if not payload:
        st.error("Pipeline failed with no output.")
        return

    assistant_text = (payload.get("summary") or "Analysis completed.").strip()

    try:
        assistant_msg = save_message(db, session_id, "assistant", assistant_text)
        db.flush()

        persist_artifacts(db, assistant_msg.id, payload.get("artifacts") or {})
        logger.info(
            "Query processed | user_id=%s session_id=%s dataset_id=%s user_msg_id=%s assistant_msg_id=%s",
            user_id,
            session_id,
            ds.id,
            getattr(user_msg, "id", None),
            getattr(assistant_msg, "id", None),
        )
    except Exception:
        logger.exception("Failed to persist assistant response/artifacts")
        st.error("Analysis completed, but saving results failed.")
        return

    # Explicit commit before rerun so the UI reflects latest message immediately
    if safe_db_commit(db, "saving assistant response"):
        st.rerun()


# ------------------------------------------------------------------------------
# Main app
# ------------------------------------------------------------------------------


def main() -> None:
    ensure_dirs()
    init_session_state()

    try:
        with db_session_scope() as db:
            # Authentication gate
            if not st.session_state.get("user_id"):
                auth_view(db)
                return

            st.title(f"📊 {APP_NAME} ({APP_SUBTITLE})")
            user_id = get_current_user_id()

            # Ensure a valid current session exists
            get_or_create_chat_session(db, user_id)

            # Sidebar controls (chat selection, upload, dataset selection, history)
            render_sidebar(db)

            # Resolve active dataset (with ownership check)
            ds = get_active_dataset_for_user(db, user_id)

            # Main content
            st.subheader("Chat")
            render_chat_history(db)

            # Input stays at bottom
            with st.form("ask", clear_on_submit=True):
                q = st.text_area(
                    "Ask about your data (analytics, plots, suggestions)",
                    height=100,
                    placeholder="E.g., Which segments had the highest growth quarter-over-quarter?",
                )
                submitted = st.form_submit_button("Send", use_container_width=True)

            if not submitted:
                return

            if not ds:
                st.error("Upload or select a dataset first.")
                return

            process_query(db, ds, q)

    except SQLAlchemyError:
        logger.exception("Uncaught database error at app level")
        st.error("A database error occurred. Please refresh and try again.")
    except Exception:
        logger.exception("Unhandled application error")
        st.error("An unexpected error occurred. Please refresh and try again.")


if __name__ == "__main__":
    main()