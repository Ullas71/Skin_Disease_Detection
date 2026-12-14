"""
Migrate existing SQLite data (skin_disease.db) to MySQL.

This script READS from the original SQLite file and WRITES to MySQL.
The original SQLite database file is NOT modified or deleted.
"""

import os
import sys
import sqlite3

sys.path.insert(0, os.path.dirname(__file__))

from backend.models.database import (
    SQLITE_DB_FILE,
    DB_CONFIG,
    CONNECTION_ERROR_MSG,
    ensure_database_exists,
    get_db_connection,
    init_db,
    fetch_one,
)


TABLES = [
    "users",
    "prediction_history",
    "password_otps",
    "sessions",
    "audit_logs",
]


def _sqlite_rows(table_name):
    if not os.path.exists(SQLITE_DB_FILE):
        raise FileNotFoundError(f"SQLite database not found: {SQLITE_DB_FILE}")

    conn = sqlite3.connect(SQLITE_DB_FILE)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute(f"SELECT * FROM {table_name}")
    rows = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return rows


def _mysql_count(table_name):
    row = fetch_one(f"SELECT COUNT(*) AS cnt FROM {table_name}")
    return row["cnt"] if row else 0


def _reset_auto_increment(cursor, table_name, id_column="id"):
    cursor.execute(f"SELECT COALESCE(MAX({id_column}), 0) AS max_id FROM {table_name}")
    max_id = cursor.fetchone()[0]
    if max_id:
        cursor.execute(f"ALTER TABLE {table_name} AUTO_INCREMENT = {max_id + 1}")


def migrate_table(cursor, table_name, insert_sql, row_mapper):
    rows = _sqlite_rows(table_name)
    inserted = 0

    for row in rows:
        values = row_mapper(row)
        cursor.execute(insert_sql, values)
        inserted += 1

    return inserted, len(rows)


def main():
    print("=" * 60)
    print("SkinScan AI: SQLite -> MySQL Migration")
    print("=" * 60)
    print(f"Source SQLite file: {SQLITE_DB_FILE}")

    if not os.path.exists(SQLITE_DB_FILE):
        print(f"ERROR: SQLite database not found at {SQLITE_DB_FILE}")
        sys.exit(1)

    try:
        ensure_database_exists()
        init_db()
        conn = get_db_connection()
    except ConnectionError as exc:
        print(str(exc))
        sys.exit(1)
    except Exception as exc:
        print(f"ERROR: Could not connect to MySQL: {exc}")
        sys.exit(1)

    cursor = conn.cursor()
    summary = {}

    try:
        conn.start_transaction()

        # Users (must be first due to foreign keys)
        users_inserted, users_total = migrate_table(
            cursor,
            "users",
            """
            INSERT INTO users (
                id, user_id, full_name, email, phone, age, gender,
                password_hash, created_date, last_login, profile_image,
                role, status, failed_login_attempts, locked_until
            ) VALUES (
                %s, %s, %s, %s, %s, %s, %s,
                %s, %s, %s, %s,
                %s, %s, %s, %s
            )
            ON DUPLICATE KEY UPDATE
                full_name = VALUES(full_name),
                email = VALUES(email),
                phone = VALUES(phone),
                age = VALUES(age),
                gender = VALUES(gender),
                password_hash = VALUES(password_hash),
                created_date = VALUES(created_date),
                last_login = VALUES(last_login),
                profile_image = VALUES(profile_image),
                role = VALUES(role),
                status = VALUES(status),
                failed_login_attempts = VALUES(failed_login_attempts),
                locked_until = VALUES(locked_until)
            """,
            lambda r: (
                r["id"], r["user_id"], r["full_name"], r["email"],
                r.get("phone", ""), r.get("age", 0), r.get("gender", ""),
                r["password_hash"], r["created_date"], r["last_login"],
                r.get("profile_image", "default_avatar.png"),
                r.get("role", "user"), r.get("status", "active"),
                r.get("failed_login_attempts", 0), r.get("locked_until"),
            ),
        )
        summary["users"] = (users_inserted, users_total)
        _reset_auto_increment(cursor, "users")

        # Prediction history
        pred_inserted, pred_total = migrate_table(
            cursor,
            "prediction_history",
            """
            INSERT INTO prediction_history (
                id, user_id, date, time, uploaded_image, predicted_disease,
                confidence, description, symptoms, recommendation, created_at
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON DUPLICATE KEY UPDATE
                user_id = VALUES(user_id),
                date = VALUES(date),
                time = VALUES(time),
                uploaded_image = VALUES(uploaded_image),
                predicted_disease = VALUES(predicted_disease),
                confidence = VALUES(confidence),
                description = VALUES(description),
                symptoms = VALUES(symptoms),
                recommendation = VALUES(recommendation),
                created_at = VALUES(created_at)
            """,
            lambda r: (
                r["id"], r["user_id"], r["date"], r["time"],
                r["uploaded_image"], r["predicted_disease"], r["confidence"],
                r.get("description", ""), r.get("symptoms", ""),
                r.get("recommendation", ""), r.get("created_at"),
            ),
        )
        summary["prediction_history"] = (pred_inserted, pred_total)
        _reset_auto_increment(cursor, "prediction_history")

        # Password OTPs
        otp_inserted, otp_total = migrate_table(
            cursor,
            "password_otps",
            """
            INSERT INTO password_otps (id, email, otp, expires_at, used, created_at)
            VALUES (%s, %s, %s, %s, %s, %s)
            ON DUPLICATE KEY UPDATE
                email = VALUES(email),
                otp = VALUES(otp),
                expires_at = VALUES(expires_at),
                used = VALUES(used),
                created_at = VALUES(created_at)
            """,
            lambda r: (
                r["id"], r["email"], r["otp"], r["expires_at"],
                r.get("used", 0), r.get("created_at"),
            ),
        )
        summary["password_otps"] = (otp_inserted, otp_total)
        _reset_auto_increment(cursor, "password_otps")

        # Sessions
        sessions_inserted, sessions_total = migrate_table(
            cursor,
            "sessions",
            """
            INSERT INTO sessions (token, user_id, created_at, expires_at)
            VALUES (%s, %s, %s, %s)
            ON DUPLICATE KEY UPDATE
                user_id = VALUES(user_id),
                created_at = VALUES(created_at),
                expires_at = VALUES(expires_at)
            """,
            lambda r: (
                r["token"], r["user_id"], r["created_at"], r["expires_at"],
            ),
        )
        summary["sessions"] = (sessions_inserted, sessions_total)

        # Audit logs
        audit_inserted, audit_total = migrate_table(
            cursor,
            "audit_logs",
            """
            INSERT INTO audit_logs (id, user_id, event_type, ip_address, timestamp)
            VALUES (%s, %s, %s, %s, %s)
            ON DUPLICATE KEY UPDATE
                user_id = VALUES(user_id),
                event_type = VALUES(event_type),
                ip_address = VALUES(ip_address),
                timestamp = VALUES(timestamp)
            """,
            lambda r: (
                r["id"], r["user_id"], r["event_type"],
                r.get("ip_address", ""), r["timestamp"],
            ),
        )
        summary["audit_logs"] = (audit_inserted, audit_total)
        _reset_auto_increment(cursor, "audit_logs")

        conn.commit()
    except Exception as exc:
        conn.rollback()
        print(f"ERROR: Migration failed and was rolled back: {exc}")
        sys.exit(1)
    finally:
        cursor.close()
        conn.close()

    # Verification
    print("\nMigration completed.\n")
    print("Verification:")
    all_match = True

    for table in TABLES:
        sqlite_count = len(_sqlite_rows(table))
        mysql_count = _mysql_count(table)
        match = sqlite_count == mysql_count
        all_match = all_match and match
        status = "OK" if match else "MISMATCH"
        print(f"  [{status}] {table}: SQLite={sqlite_count}, MySQL={mysql_count}")

    print("\nSummary:")
    print(f"  Users migrated: {summary['users'][0]}")
    print(f"  Prediction records migrated: {summary['prediction_history'][0]}")
    print(f"  Password OTP records migrated: {summary['password_otps'][0]}")
    print(f"  Session records migrated: {summary['sessions'][0]}")
    print(f"  Audit logs migrated: {summary['audit_logs'][0]}")

    if all_match:
        print("\nAll row counts match. Migration verified successfully.")
        print(f"Original SQLite file preserved at: {SQLITE_DB_FILE}")
    else:
        print("\nWARNING: Some row counts do not match. Review the discrepancies above.")
        sys.exit(2)


if __name__ == "__main__":
    main()
