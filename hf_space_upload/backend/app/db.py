"""Persistence layer (SDS 4.4). SQLite by default; PostgreSQL + PostGIS when DATABASE_URL points to it.

Geometries are stored as GeoJSON text in every backend. On PostgreSQL an extra PostGIS
`geom` column (EPSG:4326) is maintained so spatial SQL (ST_Intersects, ST_Area...) works.
"""
from datetime import datetime

from sqlalchemy import DateTime, Float, ForeignKey, Integer, String, Text, create_engine, text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

from .config import DATABASE_URL

IS_PG = DATABASE_URL.startswith("postgresql")
connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, connect_args=connect_args, pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


class Base(DeclarativeBase):
    pass


class Scene(Base):
    __tablename__ = "scenes"
    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    filename: Mapped[str] = mapped_column(String(255))
    path: Mapped[str] = mapped_column(Text)
    source: Mapped[str | None] = mapped_column(String(64), nullable=True)
    crs: Mapped[str | None] = mapped_column(String(128), nullable=True)
    bounds: Mapped[str | None] = mapped_column(Text, nullable=True)          # JSON [w,s,e,n] in WGS84
    width: Mapped[int] = mapped_column(Integer, default=0)
    height: Mapped[int] = mapped_column(Integer, default=0)
    bands: Mapped[int] = mapped_column(Integer, default=0)
    acquisition_date: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class ProcessingRun(Base):
    __tablename__ = "processing_runs"
    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    scene_id: Mapped[str] = mapped_column(ForeignKey("scenes.id"))
    restoration_type: Mapped[str] = mapped_column(String(32))
    branch: Mapped[str | None] = mapped_column(String(32), nullable=True)
    model_version: Mapped[str] = mapped_column(Text, default="")
    status: Mapped[str] = mapped_column(String(32), default="queued")
    progress: Mapped[str | None] = mapped_column(String(128), nullable=True)
    quality_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    result_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class SegmentationOutput(Base):
    __tablename__ = "segmentation_outputs"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("processing_runs.id"))
    class_name: Mapped[str] = mapped_column(String(32))
    area: Mapped[float] = mapped_column(Float, default=0.0)
    geometry: Mapped[str] = mapped_column(Text)                            # GeoJSON


class InfrastructureOutput(Base):
    __tablename__ = "infrastructure_outputs"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("processing_runs.id"))
    object_type: Mapped[str] = mapped_column(String(32))                  # building | road
    area: Mapped[float] = mapped_column(Float, default=0.0)
    geometry: Mapped[str] = mapped_column(Text)


class ChangeResult(Base):
    __tablename__ = "change_results"
    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    scene_a_id: Mapped[str] = mapped_column(ForeignKey("scenes.id"))
    scene_b_id: Mapped[str] = mapped_column(ForeignKey("scenes.id"))
    method: Mapped[str] = mapped_column(String(32))
    summary_json: Mapped[str] = mapped_column(Text)
    geometry: Mapped[str | None] = mapped_column(Text, nullable=True)     # GeoJSON FeatureCollection
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class Report(Base):
    __tablename__ = "reports"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    change_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    provider: Mapped[str] = mapped_column(String(64))
    summary: Mapped[str] = mapped_column(Text)
    generated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


SPATIAL_TABLES = ("segmentation_outputs", "infrastructure_outputs")


def init_db():
    if IS_PG:
        with engine.begin() as c:
            c.execute(text("CREATE EXTENSION IF NOT EXISTS postgis"))
    Base.metadata.create_all(bind=engine)
    if IS_PG:
        with engine.begin() as c:
            for t in SPATIAL_TABLES:
                c.execute(text(f"ALTER TABLE {t} ADD COLUMN IF NOT EXISTS geom geometry(Geometry, 4326)"))
                c.execute(text(f"CREATE INDEX IF NOT EXISTS {t}_geom_idx ON {t} USING GIST (geom)"))


def sync_postgis(db, run_id: str):
    """Fill the PostGIS geometry column from GeoJSON for one run (no-op on SQLite)."""
    if not IS_PG:
        return
    for t in SPATIAL_TABLES:
        db.execute(text(f"UPDATE {t} SET geom = ST_SetSRID(ST_GeomFromGeoJSON(geometry), 4326) "
                        f"WHERE run_id = :r AND geom IS NULL"), {"r": run_id})
    db.commit()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
