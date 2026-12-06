"""The tutorial's SQLite database: download, date shifting and query helpers."""

import os
import shutil
import sqlite3
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Union

import requests

DB_URL = "https://storage.googleapis.com/benchmarks-artifacts/travel-db/travel2.sqlite"

DATA_DIR = Path(os.environ.get("SUPPORT_BOT_DATA_DIR", "data")).resolve()
# The backup lets us restart from a clean state
BACKUP_FILE = DATA_DIR / "travel2.backup.sqlite"
DB_FILE = DATA_DIR / "travel2.sqlite"

# Timestamps in the flights table all carry this offset; read from the data in setup_db()
_db_tz = timezone(timedelta(hours=-4))


def connect() -> sqlite3.Connection:
    return sqlite3.connect(DB_FILE)


def _format_ts(dt: datetime) -> str:
    """Format like the stored timestamps, e.g. '2024-05-26 03:59:03.561731-04:00'."""
    return dt.isoformat(sep=" ", timespec="microseconds")


def download_db(overwrite: bool = False) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if overwrite or not BACKUP_FILE.exists():
        print(f"Downloading tutorial database to {BACKUP_FILE} (~115 MB)...")
        tmp = BACKUP_FILE.with_suffix(".part")
        with requests.get(DB_URL, stream=True, timeout=60) as response:
            response.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in response.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
        tmp.replace(BACKUP_FILE)


def prepare_db() -> None:
    """Copy the backup over the working DB, shift flight/booking dates to the present,
    and add the per-passenger ownership columns."""
    global _db_tz
    shutil.copy(BACKUP_FILE, DB_FILE)
    conn = connect()
    cursor = conn.cursor()

    (latest,) = cursor.execute(
        "SELECT max(actual_departure) FROM flights WHERE actual_departure IS NOT NULL"
        " AND actual_departure != '\\N'"
    ).fetchone()
    example_time = datetime.fromisoformat(latest)
    _db_tz = example_time.tzinfo
    # Fixed: the notebook localized naive UTC "now" to the -04:00 offset,
    # which shifted every date by four hours.
    time_diff = datetime.now(timezone.utc) - example_time

    def shift(value):
        if value is None or value == "\\N":
            return value
        return _format_ts(datetime.fromisoformat(value) + time_diff)

    # Index first: the per-row updates below look flights up by ID
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_flights_id ON flights (flight_id)")

    columns = [
        "scheduled_departure",
        "scheduled_arrival",
        "actual_departure",
        "actual_arrival",
    ]
    rows = cursor.execute(f"SELECT flight_id, {', '.join(columns)} FROM flights")
    cursor.executemany(
        f"UPDATE flights SET {', '.join(f'{c} = ?' for c in columns)} WHERE flight_id = ?",
        [(*(shift(v) for v in row[1:]), row[0]) for row in rows.fetchall()],
    )
    rows = cursor.execute("SELECT rowid, book_date FROM bookings")
    cursor.executemany(
        "UPDATE bookings SET book_date = ? WHERE rowid = ?",
        [(shift(book_date), rowid) for rowid, book_date in rows.fetchall()],
    )

    # Fixed: hotels, car rentals and excursions only had a global "booked" flag,
    # so any user could change or cancel anyone's reservation.
    for table in ("hotels", "car_rentals", "trip_recommendations"):
        cursor.execute(f"ALTER TABLE {table} ADD COLUMN passenger_id TEXT")

    cursor.execute("CREATE INDEX IF NOT EXISTS idx_tickets_passenger ON tickets (passenger_id)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_ticket_flights_ticket ON ticket_flights (ticket_no)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_boarding_passes_ticket ON boarding_passes (ticket_no)")
    conn.commit()
    conn.close()


def setup_db(reset: bool = False) -> None:
    """Download the database if needed and prepare the working copy."""
    global _db_tz
    download_db()
    if reset or not DB_FILE.exists():
        print("Preparing database (shifting dates to the present)...")
        prepare_db()
    else:
        conn = connect()
        (sample,) = conn.execute("SELECT scheduled_departure FROM flights LIMIT 1").fetchone()
        conn.close()
        _db_tz = datetime.fromisoformat(sample).tzinfo


def to_db_time(value: Union[date, datetime], end_of_day: bool = False) -> str:
    """Convert a tool argument into a string comparable with the stored timestamps.

    Fixed: the notebook bound date/datetime objects directly, which relies on
    sqlite3's deprecated default adapters and produces 'T'-separated strings
    that don't compare correctly with the stored space-separated ones.
    """
    # Pydantic parses a plain date like "2026-12-13" into midnight, so an end
    # time of exactly midnight is taken to mean "through the end of that day".
    if end_of_day and isinstance(value, datetime) and value.tzinfo is None and value.time() == time.min:
        value = value.date()
    if not isinstance(value, datetime):
        value = datetime.combine(value, time.max if end_of_day else time.min)
    if value.tzinfo is not None:
        value = value.astimezone(_db_tz)
    return value.strftime("%Y-%m-%d %H:%M:%S.%f")


def to_db_date(value: Union[date, datetime]) -> str:
    if isinstance(value, datetime):
        value = value.date()
    return value.isoformat()
