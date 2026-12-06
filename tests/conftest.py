"""Run the tests against a fresh copy of the database in a temporary folder.

Needs the downloaded backup (data/travel2.backup.sqlite, created by the first
run of the bot) or SUPPORT_BOT_TEST_BACKUP pointing at one.
"""

import os
import tempfile
from pathlib import Path

import pytest

BACKUP = Path(os.environ.get("SUPPORT_BOT_TEST_BACKUP", "data/travel2.backup.sqlite")).resolve()

# Must be set before customer_support_bot.db is imported
_tmp = tempfile.mkdtemp(prefix="support-bot-test-")
os.environ["SUPPORT_BOT_DATA_DIR"] = _tmp
if BACKUP.exists():
    (Path(_tmp) / "travel2.backup.sqlite").symlink_to(BACKUP)


@pytest.fixture(scope="session", autouse=True)
def database():
    if not BACKUP.exists():
        pytest.skip(f"database backup not found at {BACKUP}; run the bot once first")
    from customer_support_bot.db import setup_db

    setup_db(reset=True)
