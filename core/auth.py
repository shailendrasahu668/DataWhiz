from passlib.context import CryptContext
from sqlalchemy.orm import Session
from typing import Optional

from .db import User

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")


# -------------------- PASSWORD UTILS --------------------

def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify a plain password against its hash."""
    return pwd_context.verify(plain_password, hashed_password)


def get_password_hash(password: str) -> str:
    """Hash a password for storing."""
    return pwd_context.hash(password)


# -------------------- USER QUERIES --------------------

def get_user_by_email(db: Session, email: str) -> Optional[User]:
    """Retrieve a user by email."""
    return db.query(User).filter(User.email == email).first()


def create_user(db: Session, email: str, password: str) -> User:
    """Create a new user with hashed password."""
    user = User(email=email, password_hash=get_password_hash(password))
    db.add(user)
    db.commit()
    db.refresh(user)
    return user
