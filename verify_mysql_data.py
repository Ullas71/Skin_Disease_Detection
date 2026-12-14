import sqlite3
from dotenv import load_dotenv

load_dotenv(".env")
from backend.models.database import fetch_all, fetch_one

print("=== SQLITE (skin_disease.db) ===")
c = sqlite3.connect("skin_disease.db")
for t in ["users", "prediction_history", "sessions", "audit_logs"]:
    print(f"{t}: {c.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0]}")
c.close()

print("\n=== MYSQL (skin_disease) ===")
for t in ["users", "prediction_history", "sessions", "audit_logs"]:
    r = fetch_one(f"SELECT COUNT(*) AS cnt FROM {t}")
    print(f"{t}: {r['cnt']}")

print("\n=== USERS IN MYSQL ===")
for u in fetch_all("SELECT user_id, full_name, email FROM users"):
    print(f"  - {u['user_id']} | {u['full_name']} | {u['email']}")

print("\nDone. Open MySQL Workbench -> skin_disease schema to view these tables.")
