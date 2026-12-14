import re

def validate_full_name(full_name):
    if not full_name or not full_name.strip():
        return False, "Full Name is required."
    full_name = full_name.strip()
    if not re.match(r"^[A-Za-z\s.\'-]+$", full_name):
        return False, "Full Name can only contain alphabets, spaces, dots, hyphens, and apostrophes."
    return True, ""

def validate_email(email):
    if not email or not email.strip():
        return False, "Email address is required."
    email = email.strip()
    email_regex = r"^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+$"
    if not re.match(email_regex, email):
        return False, "Invalid email format."
    return True, ""

def validate_user_id(user_id):
    if not user_id or not user_id.strip():
        return False, "User ID is required."
    user_id = user_id.strip()
    if " " in user_id:
        return False, "User ID cannot contain spaces."
    if len(user_id) < 3:
        return False, "User ID must be at least 3 characters long."
    if not re.match(r"^[A-Za-z0-9_-]+$", user_id):
        return False, "User ID can only contain letters, numbers, underscores, and hyphens."
    return True, ""

def validate_password(password):
    if not password:
        return False, "Password is required."
    if len(password) < 8:
        return False, "Password must be at least 8 characters long."
    if not re.search(r"[A-Z]", password):
        return False, "Password must contain at least one uppercase letter."
    if not re.search(r"[a-z]", password):
        return False, "Password must contain at least one lowercase letter."
    if not re.search(r"[0-9]", password):
        return False, "Password must contain at least one number."
    if not re.search(r"[!@#$%^&*()_+\-=\[\]{};':\"\\|,.<>/?]", password):
        return False, "Password must contain at least one special character."
    return True, ""
