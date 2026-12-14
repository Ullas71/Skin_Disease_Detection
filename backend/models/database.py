import os
import datetime
from decimal import Decimal

import mysql.connector
from mysql.connector import Error as MySQLError

# Load environment variables from .env if python-dotenv is available
try:
    from dotenv import load_dotenv

    _project_root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
    load_dotenv(os.path.join(_project_root, ".env"))
except ImportError:
    pass

DB_CONFIG = {
    "host": os.getenv("DB_HOST", "localhost"),
    "port": int(os.getenv("DB_PORT", "3306")),
    "user": os.getenv("DB_USER", "root"),
    "password": os.getenv("DB_PASSWORD", ""),
    "database": os.getenv("DB_NAME", "skin_disease"),
}

CONNECTION_ERROR_MSG = (
    "Unable to connect to MySQL. Please make sure MySQL Server is running "
    "and check DB_HOST, DB_PORT, DB_USER, DB_PASSWORD, and DB_NAME."
)

SQLITE_DB_FILE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
    "skin_disease.db",
)


def get_server_connection():
    """Connect to MySQL server without selecting a database."""
    config = {k: v for k, v in DB_CONFIG.items() if k != "database"}
    try:
        return mysql.connector.connect(**config)
    except MySQLError as exc:
        raise ConnectionError(CONNECTION_ERROR_MSG) from exc


def get_db_connection():
    """Return a connection to the configured MySQL database."""
    try:
        return mysql.connector.connect(**DB_CONFIG)
    except MySQLError as exc:
        raise ConnectionError(CONNECTION_ERROR_MSG) from exc


def ensure_database_exists():
    """Create the application database if it does not already exist."""
    db_name = DB_CONFIG["database"]
    conn = get_server_connection()
    cursor = conn.cursor()
    try:
        cursor.execute(
            f"CREATE DATABASE IF NOT EXISTS `{db_name}` "
            "CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
        )
        conn.commit()
    finally:
        cursor.close()
        conn.close()


def _create_tables(cursor):
    """Create all application tables (idempotent)."""
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INT AUTO_INCREMENT PRIMARY KEY,
            user_id VARCHAR(255) UNIQUE NOT NULL,
            full_name VARCHAR(255) NOT NULL,
            email VARCHAR(255) UNIQUE NOT NULL,
            phone VARCHAR(50) DEFAULT '',
            age INT DEFAULT 0,
            gender VARCHAR(50) DEFAULT '',
            password_hash VARCHAR(255) NOT NULL,
            created_date VARCHAR(50) NOT NULL,
            last_login VARCHAR(50) NOT NULL,
            profile_image VARCHAR(255) DEFAULT 'default_avatar.png',
            role VARCHAR(50) DEFAULT 'user',
            status VARCHAR(50) DEFAULT 'active',
            failed_login_attempts INT DEFAULT 0,
            locked_until VARCHAR(50) DEFAULT NULL,
            INDEX idx_users_email (email)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
        """
    )

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS prediction_history (
            id INT AUTO_INCREMENT PRIMARY KEY,
            user_id VARCHAR(255) NOT NULL,
            date VARCHAR(20) NOT NULL,
            time VARCHAR(20) NOT NULL,
            uploaded_image LONGTEXT NOT NULL,
            predicted_disease VARCHAR(255) NOT NULL,
            confidence DOUBLE NOT NULL,
            description TEXT,
            symptoms TEXT,
            recommendation TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            INDEX idx_prediction_history_user_id (user_id),
            CONSTRAINT fk_prediction_history_user
                FOREIGN KEY (user_id) REFERENCES users (user_id) ON DELETE CASCADE
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
        """
    )

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS password_otps (
            id INT AUTO_INCREMENT PRIMARY KEY,
            email VARCHAR(255) NOT NULL,
            otp VARCHAR(20) NOT NULL,
            expires_at VARCHAR(50) NOT NULL,
            used TINYINT(1) DEFAULT 0,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            INDEX idx_password_otps_email (email)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
        """
    )

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS sessions (
            token VARCHAR(255) PRIMARY KEY,
            user_id VARCHAR(255) NOT NULL,
            created_at VARCHAR(50) NOT NULL,
            expires_at VARCHAR(50) NOT NULL,
            INDEX idx_sessions_user_id (user_id),
            CONSTRAINT fk_sessions_user
                FOREIGN KEY (user_id) REFERENCES users (user_id) ON DELETE CASCADE
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
        """
    )

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS audit_logs (
            id INT AUTO_INCREMENT PRIMARY KEY,
            user_id VARCHAR(255) NOT NULL,
            event_type VARCHAR(100) NOT NULL,
            ip_address VARCHAR(100) DEFAULT '',
            timestamp VARCHAR(50) NOT NULL,
            INDEX idx_audit_logs_user_id (user_id),
            INDEX idx_audit_logs_event_type (event_type)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
        """
    )

    # Multi-image analysis sessions (future support)
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS analysis_sessions (
            id INT AUTO_INCREMENT PRIMARY KEY,
            user_id VARCHAR(255) NOT NULL,
            status VARCHAR(50) DEFAULT 'completed',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            INDEX idx_analysis_sessions_user_id (user_id),
            CONSTRAINT fk_analysis_sessions_user
                FOREIGN KEY (user_id) REFERENCES users (user_id) ON DELETE CASCADE
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
        """
    )

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS analysis_images (
            id INT AUTO_INCREMENT PRIMARY KEY,
            session_id INT NOT NULL,
            user_id VARCHAR(255) NOT NULL,
            uploaded_image LONGTEXT NOT NULL,
            image_order INT DEFAULT 1,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            INDEX idx_analysis_images_session_id (session_id),
            INDEX idx_analysis_images_user_id (user_id),
            CONSTRAINT fk_analysis_images_session
                FOREIGN KEY (session_id) REFERENCES analysis_sessions (id) ON DELETE CASCADE,
            CONSTRAINT fk_analysis_images_user
                FOREIGN KEY (user_id) REFERENCES users (user_id) ON DELETE CASCADE
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
        """
    )

    # Dual-model prediction results (CNN and CNN + Transformer)
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS model_predictions (
            id INT AUTO_INCREMENT PRIMARY KEY,
            prediction_history_id INT NULL,
            analysis_image_id INT NULL,
            model_name VARCHAR(100) NOT NULL,
            predicted_class VARCHAR(255) NOT NULL,
            confidence DOUBLE NOT NULL,
            probabilities JSON NULL,
            inference_time DOUBLE NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            INDEX idx_model_predictions_history_id (prediction_history_id),
            INDEX idx_model_predictions_image_id (analysis_image_id),
            INDEX idx_model_predictions_model_name (model_name),
            CONSTRAINT fk_model_predictions_history
                FOREIGN KEY (prediction_history_id) REFERENCES prediction_history (id) ON DELETE CASCADE,
            CONSTRAINT fk_model_predictions_image
                FOREIGN KEY (analysis_image_id) REFERENCES analysis_images (id) ON DELETE CASCADE
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
        """
    )

    # Agentic Clinical Assessments table
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS agentic_assessments (
            id INT AUTO_INCREMENT PRIMARY KEY,
            assessment_id VARCHAR(50) UNIQUE NOT NULL,
            user_id VARCHAR(255) NOT NULL,
            triage_level VARCHAR(50) NOT NULL,
            predicted_disease VARCHAR(255) NOT NULL,
            confidence DOUBLE NOT NULL,
            quality_score INT DEFAULT 0,
            symptoms_json TEXT,
            execution_trace_json LONGTEXT,
            report_json LONGTEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            INDEX idx_agentic_assessments_user_id (user_id),
            INDEX idx_agentic_assessments_aid (assessment_id),
            CONSTRAINT fk_agentic_assessments_user
                FOREIGN KEY (user_id) REFERENCES users (user_id) ON DELETE CASCADE
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
        """
    )


def serialize_value(value):
    """Convert MySQL values to JSON-safe Python types."""
    if isinstance(value, datetime.datetime):
        return value.isoformat(sep=" ", timespec="seconds")
    if isinstance(value, datetime.date):
        return value.isoformat()
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def serialize_row(row):
    if row is None:
        return None
    return {key: serialize_value(val) for key, val in row.items()}


def serialize_rows(rows):
    return [serialize_row(row) for row in rows]


def init_db():
    """Initialize MySQL database and tables. Safe to run multiple times."""
    ensure_database_exists()
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        _create_tables(cursor)
        conn.commit()
    finally:
        cursor.close()
        conn.close()


def execute_query(query, params=()):
    """Execute a write query and return the last inserted row id."""
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        cursor.execute(query, params)
        conn.commit()
        return cursor.lastrowid
    except Exception:
        conn.rollback()
        raise
    finally:
        cursor.close()
        conn.close()


def fetch_one(query, params=()):
    """Execute a query and return a single row as a dict, or None."""
    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)
    try:
        cursor.execute(query, params)
        return cursor.fetchone()
    finally:
        cursor.close()
        conn.close()


def fetch_all(query, params=()):
    """Execute a query and return all rows as a list of dicts."""
    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)
    try:
        cursor.execute(query, params)
        return cursor.fetchall()
    finally:
        cursor.close()
        conn.close()


def execute_transaction(queries_with_params):
    """
    Execute multiple parameterized queries in a single transaction.
    Returns the last inserted row id from the final statement, if any.
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    last_id = None
    try:
        conn.start_transaction()
        for query, params in queries_with_params:
            cursor.execute(query, params)
            last_id = cursor.lastrowid
        conn.commit()
        return last_id
    except Exception:
        conn.rollback()
        raise
    finally:
        cursor.close()
        conn.close()


def save_agentic_assessment_record(user_id: str, assessment_data: dict) -> int:
    """Save an agentic workflow assessment to the database."""
    import json
    aid = assessment_data.get("assessment_id", "")
    triage = assessment_data.get("triage", {})
    triage_level = triage.get("triage_level", "Unknown")
    img_analysis = assessment_data.get("image_analysis", {})
    top_pred = img_analysis.get("top_prediction") or {}
    pred_disease = top_pred.get("display_title", "Unknown")
    confidence = top_pred.get("confidence_percentage", 0.0)
    img_quality = assessment_data.get("image_quality", {})
    quality_score = img_quality.get("quality_score", 0)

    symptoms_json = json.dumps(assessment_data.get("symptom_analysis", {}).get("reported_symptoms", {}))
    trace_json = json.dumps(assessment_data.get("execution_trace", []))
    report_json = json.dumps(assessment_data.get("report", {}))

    query = """
        INSERT INTO agentic_assessments
        (assessment_id, user_id, triage_level, predicted_disease, confidence, quality_score, symptoms_json, execution_trace_json, report_json)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
    """
    params = (
        aid, user_id, triage_level, pred_disease, float(confidence),
        int(quality_score), symptoms_json, trace_json, report_json
    )
    return execute_query(query, params)


def get_agentic_assessment_record(assessment_id: str, user_id: str = None) -> dict:
    """Retrieve an assessment record by its unique assessment ID."""
    if user_id:
        query = "SELECT * FROM agentic_assessments WHERE assessment_id = %s AND user_id = %s"
        params = (assessment_id, user_id)
    else:
        query = "SELECT * FROM agentic_assessments WHERE assessment_id = %s"
        params = (assessment_id,)
    row = fetch_one(query, params)
    return serialize_row(row)


def get_user_agentic_assessments(user_id: str, limit: int = 20) -> list:
    """Retrieve recent agentic assessments for a specific user."""
    query = """
        SELECT id, assessment_id, user_id, triage_level, predicted_disease, confidence, quality_score, created_at
        FROM agentic_assessments
        WHERE user_id = %s
        ORDER BY id DESC
        LIMIT %s
    """
    rows = fetch_all(query, (user_id, limit))
    return serialize_rows(rows)
