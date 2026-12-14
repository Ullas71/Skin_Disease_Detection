"""
Initialize the MySQL database and tables for SkinScan AI.

Safe to run multiple times — uses CREATE DATABASE/TABLE IF NOT EXISTS only.
Does NOT drop existing data.
"""

import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from backend.models.database import init_db, CONNECTION_ERROR_MSG


def main():
    print("Setting up MySQL database for SkinScan AI...")
    try:
        init_db()
    except ConnectionError as exc:
        print(str(exc))
        sys.exit(1)
    except Exception as exc:
        print(f"Database setup failed: {exc}")
        sys.exit(1)

    print("MySQL database and tables are ready.")


if __name__ == "__main__":
    main()
