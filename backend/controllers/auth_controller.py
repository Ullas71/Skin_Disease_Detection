import datetime
from backend.models.database import fetch_one, execute_query
from backend.utils.validator import (
    validate_full_name, validate_email, validate_user_id, validate_password
)
from backend.utils.security import (
    hash_password, verify_password, generate_token, delete_token, generate_otp, verify_otp
)

def log_audit(user_id, event_type, ip_address=''):
    now = datetime.datetime.now().isoformat()
    execute_query(
        "INSERT INTO audit_logs (user_id, event_type, ip_address, timestamp) VALUES (%s, %s, %s, %s)",
        (user_id, event_type, ip_address, now)
    )

def handle_register(data):
    full_name = data.get("full_name", "").strip()
    email = data.get("email", "").strip()
    user_id = data.get("user_id", "").strip()
    password = data.get("password", "")
    confirm_password = data.get("confirm_password", "")
    phone = data.get("phone", "").strip()
    gender = data.get("gender", "").strip()
    age = data.get("age", 0)

    # Validations
    valid, msg = validate_full_name(full_name)
    if not valid:
        return {"status": "error", "message": msg}, 400

    valid, msg = validate_email(email)
    if not valid:
        return {"status": "error", "message": msg}, 400

    valid, msg = validate_user_id(user_id)
    if not valid:
        return {"status": "error", "message": msg}, 400

    valid, msg = validate_password(password)
    if not valid:
        return {"status": "error", "message": msg}, 400

    if password != confirm_password:
        return {"status": "error", "message": "Passwords do not match."}, 400

    # Uniqueness checks
    existing_user_id = fetch_one("SELECT id FROM users WHERE user_id = %s", (user_id,))
    if existing_user_id:
        return {"status": "error", "message": "User ID is already taken."}, 400

    existing_email = fetch_one("SELECT id FROM users WHERE email = %s", (email,))
    if existing_email:
        return {"status": "error", "message": "Email address is already registered."}, 400

    pwd_hash = hash_password(password)
    now = datetime.datetime.now().isoformat()

    execute_query(
        '''INSERT INTO users (user_id, full_name, email, phone, age, gender, password_hash, created_date, last_login)
           VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)''',
        (user_id, full_name, email, phone, age, gender, pwd_hash, now, now)
    )

    log_audit(user_id, "USER_REGISTERED")

    return {
        "status": "success",
        "message": "Account created successfully! Please login."
    }, 201

def handle_login(data):
    user_id_input = data.get("user_id", "").strip()
    password = data.get("password", "")
    remember_me = data.get("remember_me", False)

    if not user_id_input:
        return {"status": "error", "message": "User ID or Email is required."}, 400
    if not password:
        return {"status": "error", "message": "Password is required."}, 400

    # Find user by user_id or email
    user = fetch_one(
        "SELECT * FROM users WHERE user_id = %s OR email = %s",
        (user_id_input, user_id_input)
    )

    if not user:
        return {"status": "error", "message": "Invalid User ID/Email or password."}, 401

    # Check lock
    if user.get("locked_until"):
        now = datetime.datetime.now().isoformat()
        if user["locked_until"] > now:
            return {"status": "error", "message": "Account is temporarily locked due to multiple failed attempts. Please try again later."}, 403

    if not verify_password(password, user["password_hash"]):
        # Increment failed attempts
        failed = user.get("failed_login_attempts", 0) + 1
        locked_until = None
        if failed >= 5:
            locked_until = (datetime.datetime.now() + datetime.timedelta(minutes=15)).isoformat()
            message = "Account locked for 15 minutes due to 5 consecutive failed login attempts."
        else:
            message = f"Invalid User ID/Email or password. ({5 - failed} attempts remaining)"

        execute_query(
            "UPDATE users SET failed_login_attempts = %s, locked_until = %s WHERE id = %s",
            (failed, locked_until, user["id"])
        )
        log_audit(user["user_id"], "FAILED_LOGIN")
        return {"status": "error", "message": message}, 401

    # Success
    now = datetime.datetime.now().isoformat()
    days = 30 if remember_me else 7
    token = generate_token(user["user_id"], days_valid=days)

    execute_query(
        "UPDATE users SET failed_login_attempts = 0, locked_until = NULL, last_login = %s WHERE id = %s",
        (now, user["id"])
    )

    log_audit(user["user_id"], "USER_LOGGED_IN")

    user_info = {
        "user_id": user["user_id"],
        "full_name": user["full_name"],
        "email": user["email"],
        "phone": user["phone"],
        "age": user["age"],
        "gender": user["gender"],
        "profile_image": user["profile_image"],
        "role": user["role"],
        "status": user["status"],
        "created_date": user["created_date"],
        "last_login": now
    }

    return {
        "status": "success",
        "message": "Login successful!",
        "token": token,
        "user": user_info
    }, 200

def handle_logout(token):
    if token:
        delete_token(token)
    return {"status": "success", "message": "Logged out successfully."}, 200

def handle_forgot_password(data):
    email = data.get("email", "").strip()
    valid, msg = validate_email(email)
    if not valid:
        return {"status": "error", "message": msg}, 400

    user = fetch_one("SELECT user_id FROM users WHERE email = %s", (email,))
    if not user:
        return {"status": "error", "message": "No account found with this email address."}, 404

    otp = generate_otp(email)
    log_audit(user["user_id"], "FORGOT_PASSWORD_REQUESTED")

    return {
        "status": "success",
        "message": f"OTP sent successfully to {email}. (For demo purposes, OTP is: {otp})",
        "otp": otp
    }, 200

def handle_verify_otp(data):
    email = data.get("email", "").strip()
    otp = data.get("otp", "").strip()

    if not email or not otp:
        return {"status": "error", "message": "Email and OTP are required."}, 400

    if verify_otp(email, otp):
        return {"status": "success", "message": "OTP verified successfully."}, 200
    else:
        return {"status": "error", "message": "Invalid or expired OTP."}, 400

def handle_reset_password(data):
    email = data.get("email", "").strip()
    otp = data.get("otp", "").strip()
    new_password = data.get("new_password", "")
    confirm_password = data.get("confirm_password", "")

    if not email or not otp:
        return {"status": "error", "message": "Email and OTP are required."}, 400

    valid, msg = validate_password(new_password)
    if not valid:
        return {"status": "error", "message": msg}, 400

    if new_password != confirm_password:
        return {"status": "error", "message": "Passwords do not match."}, 400

    user = fetch_one("SELECT user_id FROM users WHERE email = %s", (email,))
    if not user:
        return {"status": "error", "message": "User not found."}, 404

    pwd_hash = hash_password(new_password)
    execute_query("UPDATE users SET password_hash = %s WHERE email = %s", (pwd_hash, email))

    log_audit(user["user_id"], "PASSWORD_RESET_COMPLETED")

    return {"status": "success", "message": "Password reset successfully. Please log in with your new password."}, 200
