#!/usr/bin/env python3
"""CLI entry point for database seeding."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from loguru import logger

from src.db.seed import seed_flagged_transactions
from src.db.session import get_session_factory, init_db


def main() -> None:
    """Initialize DB and seed sample flagged transactions."""
    init_db()
    session = get_session_factory()()
    try:
        ids = seed_flagged_transactions(session, n_samples=50)
        logger.info("Seeded transaction IDs: {}...", ids[:3])
    finally:
        session.close()


if __name__ == "__main__":
    main()
