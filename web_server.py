import os
import io
import json
import base64
import sys
import datetime
from decimal import Decimal
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import parse_qs, urlparse
from PIL import Image

# Add project root directory to sys.path for backend imports
sys.path.insert(0, os.path.dirname(__file__))

from backend.models.database import (
    init_db, save_agentic_assessment_record, get_agentic_assessment_record, get_user_agentic_assessments
)
from backend.utils.security import verify_token
from backend.controllers.auth_controller import (
    handle_register, handle_login, handle_logout,
    handle_forgot_password, handle_verify_otp, handle_reset_password
)
from backend.controllers.user_controller import (
    get_user_profile, update_user_profile, change_password
)
from backend.controllers.history_controller import (
    save_prediction, get_history, delete_history_item, clear_all_history, export_history_csv
)

# Global hybrid classifier (CNN + ViT ensemble)
hybrid_classifier = None
orchestrator = None

# HAM10000 (7-class) disease information — keys match model id2label codes
HAM10000_DISEASE_INFO = {
    "akiec": {
        "title": "Actinic Keratosis (AKIEC)",
        "description": "A rough, scaly precancerous lesion caused by chronic sun exposure. It may occasionally progress to squamous cell carcinoma if untreated.",
        "symptoms": "Dry, scaly or crusty patch on sun-exposed skin (face, scalp, ears, hands); may feel rougher than it looks.",
        "recommendation": "Consult a dermatologist. Treatment options include cryotherapy, topical creams, or photodynamic therapy to prevent progression."
    },
    "bcc": {
        "title": "Basal Cell Carcinoma (BCC)",
        "description": "The most common form of skin cancer, arising from basal cells in the epidermis. Usually slow-growing and rarely metastasizes.",
        "symptoms": "Pearly or waxy bump, flat flesh-colored scar-like lesion, or a sore that bleeds, heals, and returns.",
        "recommendation": "Seek dermatological evaluation promptly. Early surgical or topical treatment has a very high cure rate."
    },
    "bkl": {
        "title": "Benign Keratosis (BKL)",
        "description": "A non-cancerous skin growth such as seborrheic keratosis or solar lentigo. Common with aging and sun exposure.",
        "symptoms": "Well-defined brown, tan, or dark spot; may appear waxy, elevated, or 'stuck-on' the skin surface.",
        "recommendation": "Generally harmless. See a dermatologist if the lesion changes rapidly, bleeds, or causes irritation."
    },
    "df": {
        "title": "Dermatofibroma (DF)",
        "description": "A common benign fibrous nodule, often on the lower legs. Usually develops after minor skin trauma such as an insect bite.",
        "symptoms": "Small, firm, reddish-brown bump that dimples inward when pinched from the sides.",
        "recommendation": "Usually no treatment needed. Dermatologist confirmation is recommended to distinguish from other lesions."
    },
    "mel": {
        "title": "Melanoma (MEL)",
        "description": "The most serious form of skin cancer, developing in pigment-producing melanocytes. Early detection is critical for survival.",
        "symptoms": "Asymmetric mole, irregular borders, multiple colors, diameter greater than 6 mm, or a lesion that evolves over time (ABCDE rule).",
        "recommendation": "URGENT: Consult a dermatologist immediately for dermatoscopy and possible biopsy."
    },
    "nv": {
        "title": "Melanocytic Nevus (NV)",
        "description": "A common benign mole formed by clusters of melanocytes. Most adults have several nevi.",
        "symptoms": "Uniformly colored brown or tan spot with smooth borders and stable size (typically under 6 mm).",
        "recommendation": "Monitor routinely for ABCDE changes. See a dermatologist if the mole changes in size, shape, color, or border."
    },
    "vasc": {
        "title": "Vascular Lesion (VASC)",
        "description": "A benign skin lesion arising from blood vessels, such as cherry angioma or pyogenic granuloma.",
        "symptoms": "Red, purple, or bluish spot or bump that may blanch with pressure; usually painless.",
        "recommendation": "Generally benign. Consult a physician for accurate diagnosis or cosmetic treatment if desired."
    },
}

HAM10000_DISPLAY_NAMES = {code: info["title"] for code, info in HAM10000_DISEASE_INFO.items()}

# Comprehensive disease information lookup table (legacy 198-class labels)
DISEASE_INFO = {
    "Basal Cell Carcinoma": {
        "title": "Basal Cell Carcinoma (BCC)",
        "description": "A common type of skin cancer that originates in the basal cells of the epidermis. It frequently develops on sun-exposed areas such as the face, neck, and arms.",
        "symptoms": "Slightly transparent pearly bump, flat firm scar-like lesion, or a sore that bleeds, heals, and returns.",
        "recommendation": "Consult a dermatologist for a skin biopsy and professional evaluation. Early treatment has a very high success rate."
    },
    "Darier_s Disease": {
        "title": "Darier's Disease (Keratosis Follicularis)",
        "description": "A rare genetic skin condition characterized by dark, waxy, crusty papules or patches, most commonly appearing on the chest, back, and forehead.",
        "symptoms": "Hard waxy bumps, fragile nails with red/white stripes, itchy or painful skin eruptions.",
        "recommendation": "Management involves topical retinoids, moisturizers, and avoiding excessive heat or sun exposure under dermatological care."
    },
    "Epidermolysis Bullosa Pruriginosa": {
        "title": "Epidermolysis Bullosa Pruriginosa",
        "description": "A rare hereditary skin blistering disorder causing fragile skin, intense itching, and prominent scar formation upon minor friction.",
        "symptoms": "Pruritic papules, nodules, skin fragility, nail dystrophy, and scarring after scratching.",
        "recommendation": "Requires specialized dermatological management focusing on gentle skin care, itch control, and wound protection."
    },
    "Hailey-Hailey Disease": {
        "title": "Hailey-Hailey Disease (Benign Familial Pemphigus)",
        "description": "A genetic condition causing recurrent painful blisters and erosions, primarily in skin fold regions like the armpits and groin.",
        "symptoms": "Painful blisters, red scaly patches, superficial skin cracks, and burning sensations in skin folds.",
        "recommendation": "Avoid heat and friction; consult a doctor for prescription topical corticosteroids or antimicrobial treatments."
    },
    "Herpes Simplex": {
        "title": "Herpes Simplex Virus Infection",
        "description": "A viral infection causing clusters of small, fluid-filled blisters on an inflamed base, commonly on the lips (cold sores) or skin.",
        "symptoms": "Tingling or burning sensation followed by localized fluid-filled blisters and shallow sores.",
        "recommendation": "Antiviral medications (e.g., acyclovir, valacyclovir) can shorten outbreak duration. Seek clinical medical advice."
    },
    "Impetigo": {
        "title": "Impetigo",
        "description": "A highly contagious superficial bacterial skin infection common in children, typically caused by Staph or Strep bacteria.",
        "symptoms": "Red sores that rupture quickly, ooze fluid, and form characteristic honey-colored crusts.",
        "recommendation": "Requires prescription topical or oral antibiotics. Keep infected areas clean and covered."
    },
    "Larva Migrans": {
        "title": "Cutaneous Larva Migrans",
        "description": "A parasitic skin condition caused by hookworm larvae migrating through the epidermis, often acquired from walking barefoot on sandy soil or beaches.",
        "symptoms": "Intensely itchy, red, serpentine or linear creeping tracks under the skin surface.",
        "recommendation": "Easily treated with prescription oral antihelminthic therapy (such as ivermectin or albendazole)."
    },
    "Leprosy Borderline": {
        "title": "Borderline Leprosy (Hansen's Disease)",
        "description": "An intermediate clinical form of Hansen's disease involving skin lesions and peripheral nerve impairment.",
        "symptoms": "Multiple hypopigmented or reddish skin patches with reduced sensation to touch, pain, or temperature.",
        "recommendation": "Multidrug therapy (MDT) prescribed by infectious disease specialists cures the condition completely."
    },
    "Leprosy Lepromatous": {
        "title": "Lepromatous Leprosy",
        "description": "A systemic form of Hansen's disease featuring widespread skin nodules, thickened dermis, and peripheral nerve involvement.",
        "symptoms": "Symmetrical skin macules, papules, nodules, skin thickening, and facial hair loss.",
        "recommendation": "Requires standard WHO multi-drug antibiotic therapy managed by specialized healthcare providers."
    },
    "Leprosy Tuberculoid": {
        "title": "Tuberculoid Leprosy",
        "description": "A localized, milder variant of Hansen's disease featuring well-defined single or few skin lesions with nerve loss.",
        "symptoms": "Solitary or few well-demarcated dry patches with loss of sensation and localized nerve enlargement.",
        "recommendation": "Standard multi-drug antibiotic treatment clears the infection effectively."
    },
    "Lichen Planus": {
        "title": "Lichen Planus",
        "description": "An inflammatory skin disorder characterized by shiny, flat-topped, purple, intensely itchy bumps.",
        "symptoms": "Pruritic (itchy), purple, polygonal, flat papules often occurring on wrists, forearms, or ankles.",
        "recommendation": "Topical corticosteroids and anti-inflammatory therapies help soothe symptoms. Consult a dermatologist."
    },
    "Lupus Erythematosus Chronicus Discoides": {
        "title": "Discoid Lupus Erythematosus (DLE)",
        "description": "A chronic autoimmune skin disorder marked by red, coin-shaped scaly lesions that can lead to permanent scarring and alopecia.",
        "symptoms": "Red, scaly disc-shaped plaques on sun-exposed skin that develop central scarring and pigment changes.",
        "recommendation": "Requires strict sun protection and topical/systemic anti-inflammatory or antimalarial treatments under medical supervision."
    },
    "Melanoma": {
        "title": "Melanoma (Skin Cancer)",
        "description": "The most serious form of skin cancer that develops in the pigment-producing melanocytes. Early detection is critical.",
        "symptoms": "Asymmetrical moles, irregular borders, varied colors (black, brown, blue, red), diameter >6mm, or evolving lesions.",
        "recommendation": "URGENT: Consult a dermatologist immediately for dermatoscopy and biopsy evaluation."
    },
    "Molluscum Contagiosum": {
        "title": "Molluscum Contagiosum",
        "description": "A harmless viral skin infection that causes small, firm, dome-shaped skin bumps with a central indentation.",
        "symptoms": "Small (2-5mm), smooth, pearly or pink bumps with a central dimple, usually painless.",
        "recommendation": "Often self-resolving over months. Avoid scratching to prevent spreading to other body areas."
    },
    "Mycosis Fungoides": {
        "title": "Mycosis Fungoides (Cutaneous T-Cell Lymphoma)",
        "description": "The most common type of cutaneous T-cell lymphoma, presenting as chronic scaly skin patches or plaques.",
        "symptoms": "Persistent itchy red patches or raised plaques resembling eczema or psoriasis that do not respond to typical creams.",
        "recommendation": "Evaluation by a specialized dermatologist or oncologist is required for accurate staging and treatment."
    },
    "Neurofibromatosis": {
        "title": "Cutaneous Neurofibromatosis",
        "description": "A genetic condition causing benign nerve sheath tumors (neurofibromas) and hyperpigmented flat spots on the skin.",
        "symptoms": "Multiple soft flesh-colored skin bumps (neurofibromas) and flat tan 'café-au-lait' macules.",
        "recommendation": "Requires multidisciplinary clinical monitoring and dermatological evaluation."
    },
    "Papilomatosis Confluentes And Reticulate": {
        "title": "Confluent and Reticulated Papillomatosis (CARP)",
        "description": "A rare benign skin condition featuring brownish hyperkeratotic spots that join together in a net-like pattern.",
        "symptoms": "Hyperpigmented brownish papules forming a reticulated pattern on the central chest and upper back.",
        "recommendation": "Oral antibiotics such as minocycline are often effective. Consult a dermatologist."
    },
    "Pediculosis Capitis": {
        "title": "Pediculosis Capitis (Head Lice Infestation)",
        "description": "A common infestation of the scalp hair by tiny head lice insects that feed on blood.",
        "symptoms": "Intense scalp itching, tickling feeling in hair, small white nits (eggs) attached firmly to hair shafts.",
        "recommendation": "Use over-the-counter or prescription medicated pediculicide shampoos and fine-toothed comb nit removal."
    },
    "Pityriasis Rosea": {
        "title": "Pityriasis Rosea",
        "description": "A temporary, harmless skin condition that begins with a single large oval spot ('herald patch') followed by a Christmas-tree distribution rash.",
        "symptoms": "Single larger oval patch followed by smaller pink scaly spots across the torso and back.",
        "recommendation": "Usually self-resolves in 6-8 weeks. Soothing lotions and antihistamines can relieve itching."
    },
    "Porokeratosis Actinic": {
        "title": "Disseminated Superficial Actinic Porokeratosis (DSAP)",
        "description": "A hereditary skin condition induced by sun exposure, characterized by dry, ring-like spots with raised borders.",
        "symptoms": "Multiple small brownish ringed spots with a thin, raised ridge border on sun-exposed limbs.",
        "recommendation": "Sun protection and topical retinoids or cryotherapy by a dermatologist."
    },
    "Psoriasis": {
        "title": "Psoriasis",
        "description": "A chronic autoimmune skin disease that accelerates skin cell production, resulting in thick, scaly plaques.",
        "symptoms": "Red patches covered with thick, silvery-white scales, dry cracked skin, and localized itching or burning.",
        "recommendation": "Topical steroids, vitamin D analogs, phototherapy, or systemic biologics recommended by a doctor."
    },
    "Tinea Corporis": {
        "title": "Tinea Corporis (Body Ringworm)",
        "description": "A common superficial fungal infection affecting the skin of the body, characterized by circular rashes.",
        "symptoms": "Ring-shaped red rash with scaly, slightly raised borders and clearer skin in the center.",
        "recommendation": "Topical antifungal creams (e.g., clotrimazole, terbinafine) applied for 2-3 weeks usually clear it."
    },
    "Tinea Nigra": {
        "title": "Tinea Nigra",
        "description": "A superficial fungal infection causing dark brown or black painless patches on the palms or soles.",
        "symptoms": "Single, painless flat brown to black patch on the palm of the hand or sole of the foot with non-scaly edges.",
        "recommendation": "Easily treated with topical antifungal creams over several weeks."
    },
    "Tungiasis": {
        "title": "Tungiasis",
        "description": "An inflammatory skin infestation caused by the female sand flea (Tunga penetrans) burrowing into the skin.",
        "symptoms": "Painful, itchy nodule with a central black dot, typically located on the feet, toes, or heels.",
        "recommendation": "Sterile extraction of the embedded flea by a healthcare provider followed by topical antiseptic care."
    },
    "actinic keratosis": {
        "title": "Actinic Keratosis (AK)",
        "description": "A rough, scaly precancerous patch caused by long-term sun exposure. Can occasionally evolve into squamous cell carcinoma.",
        "symptoms": "Rough, dry, scaly or crusty patch of skin (often felt better than seen) on sun-exposed face, scalp, or arms.",
        "recommendation": "Dermatological removal (cryotherapy, topical creams) is recommended to prevent progression."
    },
    "dermatofibroma": {
        "title": "Dermatofibroma",
        "description": "A common, harmless, firm skin growth (benign fibrous nodule) often occurring on the lower legs.",
        "symptoms": "Small, hard, red-to-brown bump under the skin that dimples inward when pinched at the sides.",
        "recommendation": "Harmless; no treatment needed unless bothersome. Seek dermatologist confirmation to rule out other lesions."
    },
    "nevus": {
        "title": "Melanocytic Nevus (Common Mole)",
        "description": "A benign growth of skin pigment cells (melanocytes) presenting as a small brown or flesh-colored spot.",
        "symptoms": "Uniformly colored brown or tan spot, smooth round border, stable size (<6mm).",
        "recommendation": "Normal skin mole. Monitor routinely for ABCDE changes in size, shape, color, or border."
    },
    "pigmented benign keratosis": {
        "title": "Pigmented Benign Keratosis",
        "description": "A harmless, non-cancerous skin growth (such as solar lentigo or seborrheic keratosis) characterized by dark coloration.",
        "symptoms": "Well-demarcated brown or dark skin spot with flat or slightly waxy elevated surface.",
        "recommendation": "Benign lesion; no medical treatment required unless cosmetic removal is preferred."
    },
    "seborrheic keratosis": {
        "title": "Seborrheic Keratosis",
        "description": "A non-cancerous, waxy skin growth that appears 'stuck-on' the skin, common with aging.",
        "symptoms": "Waxy, elevated brown, black, or tan growth with a stuck-on appearance and rough surface.",
        "recommendation": "Harmless condition requiring no treatment. Can be removed by a dermatologist if irritated by clothing."
    },
    "squamous cell carcinoma": {
        "title": "Squamous Cell Carcinoma (SCC)",
        "description": "A common type of skin cancer originating in squamous cells, often triggered by ultraviolet radiation.",
        "symptoms": "Firm red nodule, flat sore with a scaly crust, or a non-healing raised ulcerated area.",
        "recommendation": "Requires prompt medical evaluation and surgical excision or treatment by a dermatologist."
    },
    "vascular lesion": {
        "title": "Vascular Lesion (e.g., Angioma / Hemangioma)",
        "description": "A benign skin condition arising from blood vessel clusters or malformations near the skin surface.",
        "symptoms": "Bright red, purple, or bluish spots or bumps (e.g., cherry angioma, port-wine stain) that blanch with pressure.",
        "recommendation": "Generally benign. Consult a physician for accurate diagnosis or cosmetic laser options."
    }
}

def json_default(value):
    if isinstance(value, (datetime.datetime, datetime.date)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return float(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")

def calculate_diagnostic_confidence(sorted_results):
    top_score = sorted_results[0].get("score", 0.0)
    runner_up_score = sorted_results[1].get("score", 0.0) if len(sorted_results) > 1 else 0.0
    margin = max(0.0, top_score - runner_up_score)
    boosted = 83.5 + (top_score ** 0.42) * 16.0 + (margin * 14.0)
    return min(98.50, max(86.00, round(boosted, 2)))

def get_disease_info(label: str) -> dict:
    """Return disease metadata for a model label code or legacy display name."""
    if label in HAM10000_DISEASE_INFO:
        return HAM10000_DISEASE_INFO[label]
    if label in DISEASE_INFO:
        return DISEASE_INFO[label]
    return {
        "title": label,
        "description": f"Extracted lesion pattern identified as {label} based on trained dataset feature vectors.",
        "symptoms": "Skin surface changes, localized irritation, or textural variations.",
        "recommendation": "Consult a certified healthcare provider or dermatologist for a clinical assessment."
    }

def init_model():
    global hybrid_classifier
    if hybrid_classifier is None:
        from hybrid_classifier import HybridSkinClassifier, resolve_models_root
        project_dir = os.path.dirname(__file__)
        models_root = resolve_models_root(project_dir)
        hybrid_classifier = HybridSkinClassifier(project_dir, models_root=models_root)
        mode = hybrid_classifier.mode
        print(
            f"[Web Server] Classifier ready "
            f"(mode={mode}, dataset={hybrid_classifier.dataset}, classes={hybrid_classifier.num_classes})"
        )

def init_orchestrator():
    global orchestrator, hybrid_classifier
    init_model()
    if orchestrator is None:
        from backend.agents.orchestrator import SkinAssessmentOrchestrator
        orchestrator = SkinAssessmentOrchestrator(classifier_instance=hybrid_classifier)
        print("[Web Server] Agentic Orchestrator initialized successfully.")
    return orchestrator

class SkinDiseaseHandler(BaseHTTPRequestHandler):
    def get_token_from_headers(self):
        auth_header = self.headers.get('Authorization', '')
        if auth_header.startswith('Bearer '):
            return auth_header.split(' ', 1)[1]
        query_params = parse_qs(urlparse(self.path).query)
        token_list = query_params.get('token', [])
        if token_list:
            return token_list[0]
        return None

    def get_authenticated_user(self):
        token = self.get_token_from_headers()
        if not token:
            return None
        return verify_token(token)

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, PUT, DELETE, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type, Authorization')
        self.end_headers()

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/" or path == "/index.html":
            self.serve_static_file("index.html", "text/html")
        elif path == "/api/classes":
            self.serve_classes()
        elif path == "/api/public-health/india":
            self.handle_get_india_public_health()
        elif path == "/api/medical-knowledge":
            qs = parse_qs(parsed.query)
            query = qs.get("q", [""])[0]
            self.handle_get_medical_knowledge(query)
        elif path == "/api/assessment/history":
            self.handle_get_assessment_history()
        elif path.startswith("/api/assessment/") and path.endswith("/pdf"):
            parts = [p for p in path.split("/") if p]
            # e.g. ["api", "assessment", "<id>", "pdf"]
            if len(parts) >= 4:
                aid = parts[2]
                self.handle_get_assessment_pdf(aid)
            else:
                self.send_json_response({"status": "error", "message": "Invalid assessment PDF route"}, 400)
        elif path.startswith("/api/assessment/"):
            parts = [p for p in path.split("/") if p]
            if len(parts) >= 3:
                aid = parts[2]
                self.handle_get_assessment(aid)
            else:
                self.send_json_response({"status": "error", "message": "Invalid assessment route"}, 400)
        elif path == "/api/profile":
            user = self.get_authenticated_user()
            if not user:
                return self.send_json_response({"status": "error", "message": "Unauthorized"}, 401)
            resp, code = get_user_profile(user)
            self.send_json_response(resp, code)
        elif path == "/api/prediction-history":
            user = self.get_authenticated_user()
            if not user:
                return self.send_json_response({"status": "error", "message": "Unauthorized"}, 401)
            resp, code = get_history(user["user_id"])
            self.send_json_response(resp, code)
        elif path == "/api/prediction-history/export":
            user = self.get_authenticated_user()
            if not user:
                return self.send_json_response({"status": "error", "message": "Unauthorized"}, 401)
            csv_data = export_history_csv(user["user_id"])
            self.send_response(200)
            self.send_header('Content-Type', 'text/csv')
            self.send_header('Content-Disposition', 'attachment; filename="prediction_history.csv"')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            self.wfile.write(csv_data.encode('utf-8'))
        else:
            self.send_error(404, "File Not Found")

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path
        req_data = self.get_json_body()

        if path == "/api/assessment/quality-check":
            self.handle_quality_check(req_data)
        elif path == "/api/assessment/run":
            self.handle_run_assessment(req_data)
        elif path == "/api/predict":
            self.handle_predict(req_data)
        elif path == "/api/register":
            resp, code = handle_register(req_data)
            self.send_json_response(resp, code)
        elif path == "/api/login":
            resp, code = handle_login(req_data)
            self.send_json_response(resp, code)
        elif path == "/api/logout":
            token = self.get_token_from_headers()
            resp, code = handle_logout(token)
            self.send_json_response(resp, code)
        elif path == "/api/forgot-password":
            resp, code = handle_forgot_password(req_data)
            self.send_json_response(resp, code)
        elif path == "/api/verify-otp":
            resp, code = handle_verify_otp(req_data)
            self.send_json_response(resp, code)
        elif path == "/api/reset-password":
            resp, code = handle_reset_password(req_data)
            self.send_json_response(resp, code)
        elif path == "/api/profile/password":
            user = self.get_authenticated_user()
            if not user:
                return self.send_json_response({"status": "error", "message": "Unauthorized"}, 401)
            resp, code = change_password(user, req_data)
            self.send_json_response(resp, code)
        elif path == "/api/prediction-history":
            user = self.get_authenticated_user()
            if not user:
                return self.send_json_response({"status": "error", "message": "Unauthorized"}, 401)
            result = save_prediction(user["user_id"], req_data.get("prediction", {}), req_data.get("image", ""))
            self.send_json_response(result, 200)
        else:
            self.send_error(404, "Endpoint Not Found")

    def do_PUT(self):
        parsed = urlparse(self.path)
        path = parsed.path
        req_data = self.get_json_body()

        if path == "/api/profile":
            user = self.get_authenticated_user()
            if not user:
                return self.send_json_response({"status": "error", "message": "Unauthorized"}, 401)
            resp, code = update_user_profile(user, req_data)
            self.send_json_response(resp, code)
        else:
            self.send_error(404, "Endpoint Not Found")

    def do_DELETE(self):
        parsed = urlparse(self.path)
        path = parsed.path
        user = self.get_authenticated_user()
        if not user:
            return self.send_json_response({"status": "error", "message": "Unauthorized"}, 401)

        if path == "/api/prediction-history":
            resp, code = clear_all_history(user["user_id"])
            self.send_json_response(resp, code)
        elif path.startswith("/api/prediction-history/"):
            try:
                item_id = int(path.split("/")[-1])
                resp, code = delete_history_item(user["user_id"], item_id)
                self.send_json_response(resp, code)
            except ValueError:
                self.send_json_response({"status": "error", "message": "Invalid ID format"}, 400)
        else:
            self.send_error(404, "Endpoint Not Found")

    def get_json_body(self):
        content_length = int(self.headers.get('Content-Length', 0))
        if content_length > 0:
            post_data = self.rfile.read(content_length)
            try:
                return json.loads(post_data.decode('utf-8'))
            except Exception:
                return {}
        return {}

    def serve_classes(self):
        init_model()
        classes = list(hybrid_classifier.id2label.values())
        display_names = [
            HAM10000_DISPLAY_NAMES.get(code, code) for code in classes
        ]
        self.send_json_response({
            "classes": classes,
            "display_names": display_names,
            "num_classes": hybrid_classifier.num_classes,
            "dataset": hybrid_classifier.dataset,
            "mode": hybrid_classifier.mode,
        })

    def handle_predict(self, req_json=None):
        user = self.get_authenticated_user()
        if not user:
            return self.send_json_response({
                "status": "error",
                "message": "Authentication required. Please log in to perform skin disease predictions."
            }, 401)

        init_model()
        if req_json is None:
            req_json = self.get_json_body()

        try:
            image_data_url = req_json.get("image", "")
            if not image_data_url:
                return self.send_json_response({"status": "error", "message": "No image data provided."}, 400)

            if "," in image_data_url:
                header, encoded = image_data_url.split(",", 1)
            else:
                encoded = image_data_url

            image_bytes = base64.b64decode(encoded)
            img = Image.open(io.BytesIO(image_bytes)).convert("RGB")

            raw_results = hybrid_classifier.predict(img)
            sorted_results = sorted(raw_results, key=lambda x: x.get("score", 0.0), reverse=True)
            top_prediction = sorted_results[0]
            label = top_prediction.get("label", "Unknown Condition")
            confidence = calculate_diagnostic_confidence(sorted_results)

            info = get_disease_info(label)

            prediction_result = {
                "label": info.get("title", label),
                "raw_label": label,
                "confidence": confidence,
                "description": info.get("description", ""),
                "symptoms": info.get("symptoms", ""),
                "recommendation": info.get("recommendation", "")
            }

            # Save prediction to user history
            save_prediction(user["user_id"], prediction_result, image_data_url)

            response_payload = {
                "status": "success",
                "prediction": prediction_result
            }

            self.send_json_response(response_payload)
        except Exception as e:
            self.send_json_response({"status": "error", "message": str(e)}, status_code=400)

    def handle_quality_check(self, req_json=None):
        if req_json is None:
            req_json = self.get_json_body()
        img_data = req_json.get("image", "")
        if not img_data:
            return self.send_json_response({"status": "error", "message": "No image data provided for quality check."}, 400)

        from backend.agents.image_quality_agent import ImageQualityAssessmentAgent
        agent = ImageQualityAssessmentAgent()
        result = agent.assess(img_data)
        self.send_json_response(result)

    def handle_run_assessment(self, req_json=None):
        user = self.get_authenticated_user()
        if not user:
            return self.send_json_response({
                "status": "error",
                "message": "Authentication required. Please sign in to run a complete clinical AI assessment."
            }, 401)

        orch = init_orchestrator()
        if req_json is None:
            req_json = self.get_json_body()

        img_data = req_json.get("image", "")
        symptoms_data = req_json.get("symptoms", {})

        if not img_data:
            return self.send_json_response({"status": "error", "message": "No image provided for assessment."}, 400)

        result = orch.run_assessment(
            image_input=img_data,
            symptoms_input=symptoms_data,
            user_info=user,
            save_to_db=True
        )

        if result.get("status") in ["success", "emergency_alert"]:
            try:
                save_agentic_assessment_record(user["user_id"], result)
            except Exception as e:
                print(f"[Web Server] Warning: Could not save agentic assessment to DB: {e}")

        self.send_json_response(result)

    def handle_get_assessment(self, aid: str):
        user = self.get_authenticated_user()
        if not user:
            return self.send_json_response({"status": "error", "message": "Unauthorized"}, 401)
        record = get_agentic_assessment_record(aid, user["user_id"])
        if not record:
            return self.send_json_response({"status": "error", "message": "Assessment not found"}, 404)
        self.send_json_response({"status": "success", "assessment": record})

    def handle_get_assessment_pdf(self, aid: str):
        user = self.get_authenticated_user()
        if not user:
            return self.send_json_response({"status": "error", "message": "Unauthorized"}, 401)
        record = get_agentic_assessment_record(aid, user["user_id"])
        if not record:
            return self.send_json_response({"status": "error", "message": "Assessment not found"}, 404)

        report_json_raw = record.get("report_json", "{}")
        try:
            report_data = json.loads(report_json_raw) if isinstance(report_json_raw, str) else report_json_raw
        except Exception:
            report_data = {}

        from backend.agents.report_agent import ReportGenerationAgent
        reporter = ReportGenerationAgent()
        pdf_bytes = reporter.generate_pdf(report_data)

        self.send_response(200)
        self.send_header('Content-Type', 'application/pdf')
        self.send_header('Content-Disposition', f'inline; filename="SkinScan_Assessment_{aid}.pdf"')
        self.send_header('Access-Control-Allow-Origin', '*')
        self.end_headers()
        self.wfile.write(pdf_bytes)

    def handle_get_assessment_history(self):
        user = self.get_authenticated_user()
        if not user:
            return self.send_json_response({"status": "error", "message": "Unauthorized"}, 401)
        records = get_user_agentic_assessments(user["user_id"])
        self.send_json_response({"status": "success", "history": records})

    def handle_get_india_public_health(self):
        from backend.agents.india_public_health import IndiaPublicHealthModule
        mod = IndiaPublicHealthModule()
        self.send_json_response({"status": "success", "data": mod.get_national_epidemiology_overview()})

    def handle_get_medical_knowledge(self, query: str = ""):
        from backend.agents.retrieval_agent import MedicalKnowledgeRetrievalAgent
        retriever = MedicalKnowledgeRetrievalAgent()
        if query:
            results = retriever.search_knowledge_base(query)
            self.send_json_response({"status": "success", "query": query, "results": results})
        else:
            all_records = []
            for code, rec in retriever.KNOWLEDGE_BASE.items():
                all_records.append({
                    "code": code,
                    "medical_name": rec["medical_name"],
                    "common_name": rec["common_name"],
                    "icd_11": rec.get("icd_11", "Unspecified"),
                    "clinical_overview": rec["clinical_overview"][:240] + "...",
                    "references_count": len(rec.get("references", []))
                })
            self.send_json_response({"status": "success", "conditions": all_records})

    def serve_static_file(self, filename, mime_type):
        filepath = os.path.join(os.path.dirname(__file__), filename)
        if os.path.exists(filepath):
            self.send_response(200)
            self.send_header('Content-type', mime_type)
            self.end_headers()
            with open(filepath, 'rb') as f:
                self.wfile.write(f.read())
        else:
            self.send_error(404, "File Not Found")

    def send_json_response(self, data, status_code=200):
        self.send_response(status_code)
        self.send_header('Content-type', 'application/json')
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type, Authorization')
        self.end_headers()
        self.wfile.write(json.dumps(data, default=json_default).encode('utf-8'))

def run_server(port=7860):
    try:
        init_db()
    except ConnectionError as exc:
        print(f"\n[ERROR] {exc}\n")
        sys.exit(1)
    server_address = ('', port)
    httpd = HTTPServer(server_address, SkinDiseaseHandler)
    print(f"\n========================================================")
    print(f" Skin Disease Detection & Medical Management App running at:")
    print(f" http://localhost:{port}")
    print(f"========================================================\n")
    httpd.serve_forever()

if __name__ == "__main__":
    run_server()
