import sys
import os
import json
import unittest

sys.path.insert(0, os.path.dirname(__file__))

from backend.models.database import init_db, fetch_one, execute_query
from backend.utils.validator import (
    validate_full_name, validate_email, validate_user_id, validate_password
)
from backend.utils.security import (
    hash_password, verify_password, generate_token, verify_token, generate_otp, verify_otp
)
from backend.controllers.auth_controller import (
    handle_register, handle_login, handle_forgot_password, handle_verify_otp, handle_reset_password
)
from backend.controllers.user_controller import get_user_profile, update_user_profile, change_password
from backend.controllers.history_controller import save_prediction, get_history, delete_history_item, export_history_csv

class TestAuthenticationAndBackend(unittest.TestCase):
    def setUp(self):
        init_db()

    def test_validators(self):
        # Full Name
        self.assertTrue(validate_full_name("Dr. Sarah Jenkins")[0])
        self.assertFalse(validate_full_name("Sarah123")[0])
        
        # Email
        self.assertTrue(validate_email("test@hospital.org")[0])
        self.assertFalse(validate_email("invalid-email")[0])
        
        # User ID
        self.assertTrue(validate_user_id("doctor_sarah")[0])
        self.assertFalse(validate_user_id("sarah j")[0])
        self.assertFalse(validate_user_id("ab")[0])
        
        # Password
        self.assertTrue(validate_password("Medical@2026")[0])
        self.assertFalse(validate_password("weakpwd")[0])
        self.assertFalse(validate_password("NoSpecial123")[0])

    def test_security_hashing(self):
        pwd = "SecurePassword#123"
        hashed = hash_password(pwd)
        self.assertTrue(verify_password(pwd, hashed))
        self.assertFalse(verify_password("WrongPassword", hashed))

    def test_user_registration_login_flow(self):
        uid = "test_doc_01"
        email = "test_doc_01@hospital.org"

        # Cleanup prior test data
        execute_query("DELETE FROM users WHERE user_id = %s OR email = %s", (uid, email))
        execute_query("DELETE FROM prediction_history WHERE user_id = %s", (uid,))

        # Register
        reg_data = {
            "full_name": "Test Doctor",
            "email": email,
            "user_id": uid,
            "password": "DoctorPass#2026",
            "confirm_password": "DoctorPass#2026",
            "phone": "+1 555-0192",
            "gender": "Female",
            "age": 35
        }
        res, code = handle_register(reg_data)
        self.assertEqual(code, 201)
        self.assertEqual(res["status"], "success")

        # Login
        login_data = {
            "user_id": uid,
            "password": "DoctorPass#2026",
            "remember_me": True
        }
        login_res, login_code = handle_login(login_data)
        self.assertEqual(login_code, 200)
        self.assertIn("token", login_res)

        token = login_res["token"]
        verified_user = verify_token(token)
        self.assertIsNotNone(verified_user)
        self.assertEqual(verified_user["user_id"], uid)

    def test_history_and_profile(self):
        uid = "test_doc_02"
        email = "test_doc_02@hospital.org"
        execute_query("DELETE FROM users WHERE user_id = %s OR email = %s", (uid, email))
        execute_query("DELETE FROM prediction_history WHERE user_id = %s", (uid,))

        reg_res, reg_code = handle_register({
            "full_name": "Dr. Alex Rivera",
            "email": email,
            "user_id": uid,
            "password": "ClinicalPass#99",
            "confirm_password": "ClinicalPass#99"
        })
        self.assertEqual(reg_code, 201, msg=f"Registration failed: {reg_res}")

        user = fetch_one("SELECT * FROM users WHERE user_id = %s", (uid,))
        self.assertIsNotNone(user)

        # Update Profile
        up_res, up_code = update_user_profile(user, {"full_name": "Dr. Alex Rivera MD", "age": 42})
        self.assertEqual(up_code, 200)
        self.assertEqual(up_res["user"]["full_name"], "Dr. Alex Rivera MD")

        # Save Prediction
        pred_res = save_prediction(uid, {
            "label": "Basal Cell Carcinoma (BCC)",
            "confidence": 94.50,
            "description": "Common skin lesion",
            "symptoms": "Pearly bump",
            "recommendation": "Consult dermatologist"
        }, "data:image/png;base64,sample")

        self.assertEqual(pred_res["status"], "success")

        # Fetch History
        hist_res, hist_code = get_history(uid)
        self.assertEqual(hist_code, 200)
        self.assertEqual(hist_res["count"], 1)

        # Export CSV
        csv_data = export_history_csv(uid)
        self.assertIn("Basal Cell Carcinoma", csv_data)

if __name__ == "__main__":
    unittest.main()
