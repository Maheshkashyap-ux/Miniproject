"""SQLite database setup for WoundTrack Edge."""

from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATABASE_PATH = PROJECT_ROOT / "woundtrack.db"
ENGINE = create_engine(f"sqlite:///{DATABASE_PATH}", future=True)
SessionLocal = sessionmaker(bind=ENGINE, autoflush=False, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


def init_db() -> None:
    from src.database.models import Base as ModelsBase
    ModelsBase.metadata.create_all(ENGINE)
