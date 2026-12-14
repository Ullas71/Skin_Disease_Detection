import hashlib
import os
import secrets
import string
import datetime
from backend.models.database import execute_query, fetch_one

# Check for bcrypt, otherwise fallback to standard library hashlib pbkdf2
try:
    import bcrypt
    HAS_BCRYPT = True
except ImportError:
    HAS_BCRYPT = False

def hash_password(password: str) -> str:
    if HAS_BCRYPT:
        salt = bcrypt.gensalt(12)
        hashed = bcrypt.hashpw(password.encode('utf-8'), salt)
        return hashed.decode('utf-8')
    else:
        salt = os.urandom(16)
        pwd_hash = hashlib.pbkdf2_hmac('sha256', password.encode('utf-8'), salt, 100000)
        return f"pbkdf2_sha256${salt.hex()}${pwd_hash.hex()}"

def verify_password(password: str, password_hash: str) -> bool:
    try:
        if password_hash.startswith("pbkdf2_sha256$"):
            _, salt_hex, pwd_hash_hex = password_hash.split("$")
            salt = bytes.fromhex(salt_hex)
            expected_hash = hashlib.pbkdf2_hmac('sha256', password.encode('utf-8'), salt, 100000).hex()
            return secrets.compare_digest(expected_hash, pwd_hash_hex)
        elif HAS_BCRYPT:
            return bcrypt.checkpw(password.encode('utf-8'), password_hash.encode('utf-8'))
        else:
            return False
    except Exception:
        return False

def generate_token(user_id: str, days_valid: int = 7) -> str:
    token = secrets.token_hex(32)
    created_at = datetime.datetime.now().isoformat()
    expires_at = (datetime.datetime.now() + datetime.timedelta(days=days_valid)).isoformat()
    execute_query(
        "INSERT INTO sessions (token, user_id, created_at, expires_at) VALUES (%s, %s, %s, %s)",
        (token, user_id, created_at, expires_at)
    )
    return token

def verify_token(token: str):
    if not token:
        return None
    session = fetch_one("SELECT * FROM sessions WHERE token = %s", (token,))
    if not session:
        return None
    now = datetime.datetime.now().isoformat()
    if session['expires_at'] < now:
        execute_query("DELETE FROM sessions WHERE token = %s", (token,))
        return None
    user = fetch_one("SELECT * FROM users WHERE user_id = %s", (session['user_id'],))
    return user

def delete_token(token: str):
    execute_query("DELETE FROM sessions WHERE token = %s", (token,))

def generate_otp(email: str) -> str:
    otp = ''.join(secrets.choice(string.digits) for _ in range(6))
    expires_at = (datetime.datetime.now() + datetime.timedelta(minutes=10)).isoformat()
    execute_query(
        "INSERT INTO password_otps (email, otp, expires_at) VALUES (%s, %s, %s)",
        (email, otp, expires_at)
    )
    return otp

def verify_otp(email: str, otp: str) -> bool:
    record = fetch_one(
        "SELECT * FROM password_otps WHERE email = %s AND otp = %s AND used = 0 ORDER BY id DESC LIMIT 1",
        (email, otp)
    )
    if not record:
        return False
    now = datetime.datetime.now().isoformat()
    if record['expires_at'] < now:
        return False
    execute_query("UPDATE password_otps SET used = 1 WHERE id = %s", (record['id'],))
    return True
