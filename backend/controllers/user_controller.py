from backend.models.database import fetch_one, execute_query
from backend.utils.validator import validate_full_name, validate_password
from backend.utils.security import hash_password, verify_password

def get_user_profile(user):
    return {
        "status": "success",
        "user": {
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
            "last_login": user["last_login"]
        }
    }, 200

def update_user_profile(user, data):
    full_name = data.get("full_name", "").strip()
    phone = data.get("phone", "").strip()
    gender = data.get("gender", "").strip()
    age = data.get("age", user.get("age", 0))
    profile_image = data.get("profile_image", user.get("profile_image", "default_avatar.png"))

    if full_name:
        valid, msg = validate_full_name(full_name)
        if not valid:
            return {"status": "error", "message": msg}, 400

    execute_query(
        '''UPDATE users SET full_name = %s, phone = %s, gender = %s, age = %s, profile_image = %s
           WHERE user_id = %s''',
        (full_name or user["full_name"], phone, gender, age, profile_image, user["user_id"])
    )

    updated_user = fetch_one("SELECT * FROM users WHERE user_id = %s", (user["user_id"],))

    return {
        "status": "success",
        "message": "Profile updated successfully!",
        "user": {
            "user_id": updated_user["user_id"],
            "full_name": updated_user["full_name"],
            "email": updated_user["email"],
            "phone": updated_user["phone"],
            "age": updated_user["age"],
            "gender": updated_user["gender"],
            "profile_image": updated_user["profile_image"],
            "role": updated_user["role"],
            "status": updated_user["status"],
            "created_date": updated_user["created_date"],
            "last_login": updated_user["last_login"]
        }
    }, 200

def change_password(user, data):
    current_password = data.get("current_password", "")
    new_password = data.get("new_password", "")
    confirm_password = data.get("confirm_password", "")

    if not current_password or not new_password or not confirm_password:
        return {"status": "error", "message": "All password fields are required."}, 400

    if not verify_password(current_password, user["password_hash"]):
        return {"status": "error", "message": "Current password is incorrect."}, 400

    valid, msg = validate_password(new_password)
    if not valid:
        return {"status": "error", "message": msg}, 400

    if new_password != confirm_password:
        return {"status": "error", "message": "New passwords do not match."}, 400

    pwd_hash = hash_password(new_password)
    execute_query("UPDATE users SET password_hash = %s WHERE user_id = %s", (pwd_hash, user["user_id"]))

    return {"status": "success", "message": "Password changed successfully."}, 200
