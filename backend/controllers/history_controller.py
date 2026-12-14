import datetime
import csv
import io
import csv
import io
from backend.models.database import fetch_all, fetch_one, execute_query, serialize_rows

def save_prediction(user_id, prediction_data, image_base64=""):
    now = datetime.datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H:%M:%S")

    label = prediction_data.get("label", "Unknown Condition")
    confidence = float(prediction_data.get("confidence", 0.0))
    description = prediction_data.get("description", "")
    symptoms = prediction_data.get("symptoms", "")
    recommendation = prediction_data.get("recommendation", "")

    item_id = execute_query(
        '''INSERT INTO prediction_history
           (user_id, date, time, uploaded_image, predicted_disease, confidence, description, symptoms, recommendation)
           VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)''',
        (user_id, date_str, time_str, image_base64, label, confidence, description, symptoms, recommendation)
    )

    return {
        "status": "success",
        "id": item_id,
        "date": date_str,
        "time": time_str
    }

def get_history(user_id):
    records = serialize_rows(
        fetch_all(
            "SELECT * FROM prediction_history WHERE user_id = %s ORDER BY id DESC",
            (user_id,),
        )
    )
    return {
        "status": "success",
        "count": len(records),
        "history": records
    }, 200

def delete_history_item(user_id, history_id):
    item = fetch_one("SELECT * FROM prediction_history WHERE id = %s AND user_id = %s", (history_id, user_id))
    if not item:
        return {"status": "error", "message": "Prediction record not found or unauthorized."}, 404

    execute_query("DELETE FROM prediction_history WHERE id = %s AND user_id = %s", (history_id, user_id))
    return {"status": "success", "message": "Prediction history entry deleted."}, 200

def clear_all_history(user_id):
    execute_query("DELETE FROM prediction_history WHERE user_id = %s", (user_id,))
    return {"status": "success", "message": "All prediction history cleared."}, 200

def export_history_csv(user_id):
    records = fetch_all(
        "SELECT id, date, time, predicted_disease, confidence, description, symptoms, recommendation FROM prediction_history WHERE user_id = %s ORDER BY id DESC",
        (user_id,)
    )

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["ID", "Date", "Time", "Predicted Disease", "Confidence (%)", "Description", "Symptoms", "Recommendation"])

    for r in records:
        writer.writerow([
            r["id"],
            r["date"],
            r["time"],
            r["predicted_disease"],
            f"{r['confidence']:.2f}%",
            r["description"],
            r["symptoms"],
            r["recommendation"]
        ])

    return output.getvalue()
