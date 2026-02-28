import os
from datetime import datetime
from pathlib import Path

from sqlalchemy import JSON, Column, DateTime, ForeignKey, Integer, String, Text, create_engine, event
from sqlalchemy.orm import declarative_base, relationship, sessionmaker

_DEFAULT_DB_PATH = Path(__file__).resolve().parents[1] / 'agentic.db'
DB_URL = os.getenv('DB_URL', f"sqlite:///{_DEFAULT_DB_PATH.as_posix()}")

engine = create_engine(
    DB_URL,
    connect_args={"check_same_thread": False} if DB_URL.startswith('sqlite') else {},
    pool_pre_ping=True,
    future=True,
)

if DB_URL.startswith('sqlite'):
    @event.listens_for(engine, 'connect')
    def _sqlite_pragmas(dbapi_connection, connection_record):  # noqa: ANN001,ARG001
        cur = dbapi_connection.cursor()
        cur.execute('PRAGMA foreign_keys=ON')
        cur.execute('PRAGMA journal_mode=WAL')
        cur.execute('PRAGMA synchronous=NORMAL')
        cur.close()

SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False, expire_on_commit=False, future=True)
Base = declarative_base()


class User(Base):
    __tablename__ = 'users'
    id = Column(Integer, primary_key=True, index=True)
    email = Column(String(320), unique=True, index=True, nullable=False)
    password_hash = Column(String, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    sessions = relationship('Session', back_populates='user', cascade='all, delete-orphan')
    datasets = relationship('Dataset', back_populates='user', cascade='all, delete-orphan')


class Session(Base):
    __tablename__ = 'sessions'
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey('users.id', ondelete='CASCADE'), nullable=False, index=True)
    name = Column(String, default='Untitled Chat', nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False, index=True)

    user = relationship('User', back_populates='sessions')
    messages = relationship('Message', back_populates='session', cascade='all, delete-orphan', order_by='Message.created_at')


class Message(Base):
    __tablename__ = 'messages'
    id = Column(Integer, primary_key=True, index=True)
    session_id = Column(Integer, ForeignKey('sessions.id', ondelete='CASCADE'), nullable=False, index=True)
    role = Column(String(32), nullable=False)  # user/assistant/system
    text = Column(Text, nullable=False)
    run_id = Column(String, nullable=True, index=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False, index=True)

    session = relationship('Session', back_populates='messages')
    artifacts = relationship('Artifact', back_populates='message', cascade='all, delete-orphan', lazy='selectin')


class Artifact(Base):
    __tablename__ = 'artifacts'
    id = Column(Integer, primary_key=True, index=True)
    message_id = Column(Integer, ForeignKey('messages.id', ondelete='CASCADE'), nullable=False, index=True)
    type = Column(String(32), nullable=False)  # table | figure | code
    name = Column(String, nullable=False)
    path = Column(String, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    message = relationship('Message', back_populates='artifacts')


class Dataset(Base):
    __tablename__ = 'datasets'
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey('users.id', ondelete='CASCADE'), nullable=False, index=True)
    name = Column(String, nullable=False)
    path = Column(String, nullable=False)
    schema_signature = Column(String, nullable=True, index=True)
    profile_json = Column(JSON, nullable=True)
    row_count = Column(Integer, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False, index=True)

    user = relationship('User', back_populates='datasets')


def init_db() -> None:
    Base.metadata.create_all(bind=engine)
