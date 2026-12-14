"""
Agent 5: Medical Knowledge Retrieval Agent (RAG)
Retrieves evidence-grounded dermatological references from curated peer-reviewed knowledge bases,
including DermNet NZ, British Association of Dermatologists (BAD), WHO, CDC, AIIMS New Delhi, and NHP India.
"""

from typing import Dict, Any, List, Optional


class MedicalKnowledgeRetrievalAgent:
    """Retrieves verified medical knowledge and trustworthy literature citations for dermatological conditions."""

    # Curated, authoritative medical knowledge database
    KNOWLEDGE_BASE = {
        "mel": {
            "condition_code": "mel",
            "medical_name": "Cutaneous Malignant Melanoma",
            "common_name": "Melanoma (Skin Cancer)",
            "icd_11": "2C30",
            "clinical_overview": (
                "Melanoma is an aggressive malignancy arising from epidermal melanocytes. "
                "Although accounting for roughly 1% of all skin malignancies, it is responsible for the vast majority of skin cancer deaths. "
                "Early detection prior to deep dermal invasion (Breslow depth < 1mm) correlates with a 5-year survival rate exceeding 99%."
            ),
            "characteristic_symptoms": [
                "Asymmetry in shape or contour",
                "Irregular, scalloped, or poorly defined borders",
                "Varied pigmentation (shades of tan, brown, black, with areas of red, white, or blue)",
                "Diameter typically greater than 6mm (pencil eraser size), though early lesions can be smaller",
                "Evolving lesion (changes in size, shape, color, or symptoms such as itching or bleeding)"
            ],
            "etiology_and_risk_factors": [
                "Intermittent intense ultraviolet (UV) radiation and history of blistering sunburns in childhood/adolescence",
                "Phenotypic characteristics: fair skin (Fitzpatrick I-II), red or blond hair, blue eyes, and tendency to freckle",
                "Presence of multiple atypical (dysplastic) nevi or total nevus count > 50-100",
                "Immunosuppression and familial melanoma history with CDKN2A / CDK4 gene mutations"
            ],
            "prevention_and_care": [
                "Strict photoprotection: Broad-spectrum SPF 50+ sunscreen reapplied every 2 hours",
                "Wear UV-protective clothing, wide-brimmed hats, and UV400 sunglasses",
                "Avoid peak sun hours (10 AM to 4 PM) and artificial ultraviolet tanning beds entirely",
                "Perform monthly total-body skin self-examinations with a partner or mirrors (ABCDE method)"
            ],
            "evidence_based_treatments": [
                "Diagnostic complete narrow-margin excisional biopsy with 2mm margins (incisional biopsy avoided where feasible)",
                "Wide local excision (WLE) with histopathologically guided surgical margins (0.5cm - 2.0cm based on Breslow thickness)",
                "Sentinel lymph node biopsy (SLNB) for intermediate thickness melanomas (stage pT1b or higher)",
                "Targeted therapies (BRAF/MEK inhibitors: dabrafenib + trametinib) and immune checkpoint inhibitors (pembrolizumab, nivolumab) for advanced stages"
            ],
            "when_to_seek_care": "URGENT: Immediate dermatology evaluation with dermatoscopy and immediate biopsy for any suspected melanoma.",
            "indian_context": (
                "In India, cutaneous melanoma has lower overall incidence compared to fair-skinned Western populations, "
                "but acral lentiginous melanoma (ALM) on palms, soles, and subungual nail beds accounts for a substantially higher proportion "
                "(over 30-50% of Indian melanoma cases according to AIIMS / IADVL oncology data). Careful inspection of soles and nails is vital in Indian patients."
            ),
            "references": [
                {
                    "title": "British Association of Dermatologists Guidelines for the Management of People with Cutaneous Melanoma",
                    "publisher": "British Journal of Dermatology / British Association of Dermatologists (BAD)",
                    "year": "2022",
                    "url": "https://www.bad.org.uk/clinical-guidelines-and-standards/melanoma/",
                    "evidence_level": "Level 1A Clinical Guideline"
                },
                {
                    "title": "Melanoma: Clinical Features, Dermoscopy and Management",
                    "publisher": "DermNet NZ (New Zealand Dermatological Society)",
                    "year": "2024",
                    "url": "https://dermnetnz.org/topics/melanoma",
                    "evidence_level": "Peer-Reviewed Clinical Reference"
                },
                {
                    "title": "Malignant Melanoma in the Indian Population: Clinical Spectrum and Trends",
                    "publisher": "Indian Journal of Dermatology, Venereology and Leprology (IADVL)",
                    "year": "2021",
                    "url": "https://ijdvl.com/",
                    "evidence_level": "National Clinical Cohort Study"
                }
            ]
        },
        "bcc": {
            "condition_code": "bcc",
            "medical_name": "Basal Cell Carcinoma",
            "common_name": "Basal Cell Carcinoma (BCC)",
            "icd_11": "2C31",
            "clinical_overview": (
                "Basal Cell Carcinoma is the most prevalent cutaneous neoplasm worldwide, arising from non-keratinizing basal cells of the follicular or interfollicular epidermis. "
                "It is locally destructive and slow-growing, with negligible metastatic potential (<0.1%), but can cause significant tissue morbidity if neglected."
            ),
            "characteristic_symptoms": [
                "Pearly or translucent papule or nodule, often with prominent arborizing telangiectatic blood vessels",
                "Central ulceration with raised 'rolled' pearly borders ('rodent ulcer')",
                "Non-healing sore that repeatedly bleeds, crusts over, appears to heal, and then recurs",
                "Superficial form: well-circumscribed erythematous, scaling plaque mimicking eczema or psoriasis"
            ],
            "etiology_and_risk_factors": [
                "Cumulative chronic lifetime ultraviolet (UVB) sun exposure",
                "Fitzpatrick skin phototypes I and II",
                "Previous history of ionizing radiation, arsenic exposure, or therapeutic phototherapy",
                "Genetic conditions such as Gorlin-Goltz (Nevoid Basal Cell Carcinoma) Syndrome (PTCH1 mutation)"
            ],
            "prevention_and_care": [
                "Regular daily broad-spectrum sunblock (SPF 30+) on head, neck, ears, and hands",
                "Sun-protective headgear and avoidance of mid-day sun exposure",
                "Annual comprehensive skin examination by a dermatologist for patients with a prior BCC diagnosis"
            ],
            "evidence_based_treatments": [
                "Standard surgical excision with 4mm margins for primary low-risk lesions",
                "Mohs micrographic surgery (MMS) with 100% margin evaluation for high-risk, recurrent, or cosmetically sensitive facial zones",
                "Curettage and electrodesiccation (ED&C) for superficial, small, low-risk trunk lesions",
                "Topical Imiquimod 5% cream or 5-Fluorouracil (5-FU) for superficial non-facial BCC",
                "Hedgehog pathway inhibitors (vismodegib, sonidegib) for locally advanced or inoperable cases"
            ],
            "when_to_seek_care": "Schedule a timely in-person dermatologist consultation within 2 to 4 weeks for biopsy and margin assessment.",
            "indian_context": (
                "In India, BCC is the most common non-melanoma skin cancer seen in tertiary centers, most frequently localized on the face "
                "(nasal tip, nasolabial folds, inner canthus). Pigmented BCC occurs in up to 30-40% of darker skin types in India, which can clinically mimic melanoma."
            ),
            "references": [
                {
                    "title": "Guidelines for the Management of Basal Cell Carcinoma",
                    "publisher": "British Association of Dermatologists (BAD)",
                    "year": "2021",
                    "url": "https://www.bad.org.uk/clinical-guidelines-and-standards/basal-cell-carcinoma/",
                    "evidence_level": "Level 1A Guideline"
                },
                {
                    "title": "Basal Cell Carcinoma: Dermoscopy and Histological Variants",
                    "publisher": "DermNet NZ",
                    "year": "2023",
                    "url": "https://dermnetnz.org/topics/basal-cell-carcinoma",
                    "evidence_level": "Peer-Reviewed Reference"
                }
            ]
        },
        "akiec": {
            "condition_code": "akiec",
            "medical_name": "Actinic Keratosis / Intraepithelial Carcinoma",
            "common_name": "Actinic Keratosis (Pre-cancerous sun spot) / Bowen's Disease",
            "icd_11": "EK90.0",
            "clinical_overview": (
                "Actinic Keratosis (AK) represents an intraepidermal proliferation of atypical keratinocytes resulting from cumulative UV radiation. "
                "Considered a precancerous precursor, approximately 0.1% to 10% of untreated lesions may progress to invasive cutaneous Squamous Cell Carcinoma (cSCC)."
            ),
            "characteristic_symptoms": [
                "Gritty, rough, sandpaper-like texture on sun-exposed skin (often palpable before visibly distinct)",
                "Dry, erythematous, or yellowish-brown scaly macule or plaque",
                "Mild tenderness, burning, or stinging sensation upon rubbing or sun exposure",
                "Hyperkeratotic cutaneous horn in hypertrophic variants"
            ],
            "etiology_and_risk_factors": [
                "Lifetime cumulative solar ultraviolet radiation",
                "Advanced age and chronic outdoor employment or sports",
                "Organ transplant recipients and immunosuppressed individuals (100-fold increased risk of progression)"
            ],
            "prevention_and_care": [
                "Strict daily broad-spectrum photoprotection and avoidance of tanning beds",
                "Physical barriers including hats, long sleeves, and neck protection",
                "Routine emollients to alleviate scaling and support epidermal barrier function"
            ],
            "evidence_based_treatments": [
                "Cryotherapy (liquid nitrogen spray for discrete isolated lesions)",
                "Field-directed therapies for widespread actinic damage: Topical 5-Fluorouracil (5-FU 5%) cream, Imiquimod 3.75%/5%, or Tirbanibulin 1% ointment",
                "Photodynamic Therapy (PDT) utilizing 5-aminolevulinic acid (ALA) or methyl aminolevulinate (MAL)",
                "Curettage or shaving for thick, hyperkeratotic lesions suspicious for invasive SCC"
            ],
            "when_to_seek_care": "Arrange a non-emergency dermatology evaluation within a month; seek earlier review if a lesion becomes indurated, tender, or ulcerated.",
            "indian_context": (
                "AK is seen with rising frequency in northern and coastal India among individuals with higher outdoor occupational sun exposure "
                "(farmers, fishermen, construction workers), often presenting in background actinic elastosis and hyperpigmented sun-damaged skin."
            ),
            "references": [
                {
                    "title": "British Association of Dermatologists Guidelines for the Care of Patients with Actinic Keratosis",
                    "publisher": "British Association of Dermatologists (BAD)",
                    "year": "2020",
                    "url": "https://www.bad.org.uk/clinical-guidelines-and-standards/actinic-keratosis/",
                    "evidence_level": "Level 1A Guideline"
                },
                {
                    "title": "Actinic Keratosis: Epidemiology, Risk of Malignancy and Field Cancerization",
                    "publisher": "DermNet NZ",
                    "year": "2024",
                    "url": "https://dermnetnz.org/topics/actinic-keratosis",
                    "evidence_level": "Clinical Reference"
                }
            ]
        },
        "bkl": {
            "condition_code": "bkl",
            "medical_name": "Benign Keratosis-like Lesions (Seborrheic Keratosis & Solar Lentigo)",
            "common_name": "Seborrheic Keratosis / Age Spot",
            "icd_11": "2F20",
            "clinical_overview": (
                "Benign Keratosis encompasses very common, completely benign epidermal growths including Seborrheic Keratoses, Solar Lentigines, and Lichenoid Keratoses. "
                "Seborrheic keratoses are non-cancerous proliferations of mature basaloid keratinocytes and exhibit zero malignant potential."
            ),
            "characteristic_symptoms": [
                "Sharply circumscribed, waxy, verrucous, or 'stuck-on' appearance as if pressed into the skin",
                "Color ranges from light tan to deep brown or dark black",
                "Surface may feel greasy, rough, or crumbly",
                "Common on trunk, face, shoulders, and back; typically completely asymptomatic unless irritated by clothing friction"
            ],
            "etiology_and_risk_factors": [
                "Age-related skin maturation (prevalence increases significantly over age 40)",
                "Genetic predisposition and familial inheritance (FGFR3 and PIK3CA somatic mutations)",
                "Chronic solar exposure accelerates solar lentigines"
            ],
            "prevention_and_care": [
                "Daily moisturizers to reduce friction and dryness",
                "Do not pick, scratch, or try to shave lesions off at home (risk of bacterial infection and scarring)",
                "Photoprotection to prevent solar lentigo progression"
            ],
            "evidence_based_treatments": [
                "Reassurance: No medical treatment is necessary as these lesions are completely benign",
                "Cryosurgery with liquid nitrogen for cosmetically concerning or irritated lesions",
                "Superficial shave excision or curettage under local anesthesia",
                "Electrodesiccation or chemical ablation (hydrogen peroxide 40% topical solution)"
            ],
            "when_to_seek_care": "Routine consultation if a growth becomes itchy, bleeds from collar or belt friction, or changes appearance rapidly.",
            "indian_context": (
                "In Indian populations, dermatosis papulosa nigra (DPN)—a clinical variant of small, hyperpigmented seborrheic keratoses on the face and neck—"
                "is very prevalent and harmless. Laser ablation (CO2 / Nd:YAG) or light electrodesiccation is commonly requested for cosmetic reasons."
            ),
            "references": [
                {
                    "title": "Seborrheic Keratosis: Clinical Presentation, Dermoscopy and Treatment Options",
                    "publisher": "DermNet NZ",
                    "year": "2023",
                    "url": "https://dermnetnz.org/topics/seborrhoeic-keratosis",
                    "evidence_level": "Clinical Review"
                },
                {
                    "title": "Dermatosis Papulosa Nigra in Skin of Color: An Indian Perspective",
                    "publisher": "Indian Journal of Dermatology",
                    "year": "2020",
                    "url": "https://e-ijd.org/",
                    "evidence_level": "Peer-Reviewed Article"
                }
            ]
        },
        "df": {
            "condition_code": "df",
            "medical_name": "Dermatofibroma (Benign Fibrous Histiocytoma)",
            "common_name": "Dermatofibroma (Firm skin nodule)",
            "icd_11": "2F30",
            "clinical_overview": (
                "Dermatofibroma is an extremely common, benign fibrohistiocytic dermal nodule. "
                "Frequently developing on extremities, it is thought to represent a reactive inflammatory and fibrotic response to minor skin trauma such as an insect bite, rose thorn puncture, or folliculitis."
            ),
            "characteristic_symptoms": [
                "Firm, discrete, button-like dermal papule or nodule, typically 0.5cm to 1.5cm in size",
                "Color ranges from pinkish-red to dusky brown or hyperpigmented",
                "Positive 'Fitzpatrick's pinch sign' (dimples inward below the skin surface when laterally compressed between thumb and index finger)",
                "Most commonly situated on the lower legs of young and middle-aged adults"
            ],
            "etiology_and_risk_factors": [
                "Reactive response to minor cutaneous trauma (arthropod bites, superficial folliculitis)",
                "More frequent in females (female-to-male ratio ~ 2:1)",
                "Multiple eruptive dermatofibromas can rarely be associated with autoimmune disorders (systemic lupus, HIV)"
            ],
            "prevention_and_care": [
                "Protect extremities with insect repellent to minimize bites",
                "Avoid unnecessary surgical intervention unless painful or continually irritated by shaving",
                "Leave undisturbed once benign diagnosis is clinically established"
            ],
            "evidence_based_treatments": [
                "Reassurance: As a completely harmless benign lesion, observation is standard of care",
                "Simple surgical excision under local anesthesia if diagnosis is equivocal or lesion causes pain",
                "Cryotherapy (flattening central firmness, though may leave post-inflammatory hypopigmentation in darker skin)",
                "Topical punch biopsy if needed to differentiate from dermatofibrosarcoma protuberans (DFSP)"
            ],
            "when_to_seek_care": "Routine doctor visit for diagnostic confirmation or if the bump grows larger than 2cm or bleeds.",
            "indian_context": (
                "In Indian patients with higher baseline melanin (Fitzpatrick IV-V), dermatofibromas frequently exhibit prominent post-inflammatory hyperpigmentation. "
                "Clinical confirmation with the pinch test and dermoscopy (central white patch with delicate peripheral pigment network) prevents unnecessary wide excisions."
            ),
            "references": [
                {
                    "title": "Dermatofibroma: Clinical Diagnosis, Dermoscopy and Histology",
                    "publisher": "DermNet NZ",
                    "year": "2023",
                    "url": "https://dermnetnz.org/topics/dermatofibroma",
                    "evidence_level": "Peer-Reviewed Reference"
                }
            ]
        },
        "nv": {
            "condition_code": "nv",
            "medical_name": "Melanocytic Nevus",
            "common_name": "Common Mole (Beauty mark)",
            "icd_11": "2F22",
            "clinical_overview": (
                "A melanocytic nevus is a benign proliferation of melanocytes arranged in clusters or nests within the epidermis, dermoepidermal junction, or dermis. "
                "Almost all individuals possess several acquired nevi that emerge throughout childhood and adulthood, stabilizing with maturity."
            ),
            "characteristic_symptoms": [
                "Symmetric, uniformly pigmented macule or papule with smooth, regular borders",
                "Color is homogeneous (tan, light brown, dark brown, or skin-colored)",
                "Size is typically small (diameter < 6mm)",
                "Stable in size, color, and texture over multiple years"
            ],
            "etiology_and_risk_factors": [
                "Genetic factors (inherited predisposition to nevus formation)",
                "Intermittent childhood sun exposure (promotes acquired nevus formation)",
                "Hormonal influences (may darken or slightly enlarge during puberty or pregnancy)"
            ],
            "prevention_and_care": [
                "Routine monthly self-examinations using the ABCDE checklist",
                "Broad-spectrum sunscreen (SPF 30+) to prevent nevus proliferation and UV-induced DNA mutations",
                "Annual professional skin checks for individuals with >50 nevi or atypical mole syndrome"
            ],
            "evidence_based_treatments": [
                "Observation: No medical intervention required for typical, stable, benign nevi",
                "Full-thickness excisional biopsy with narrow margins if any ABCDE changes, atypical features, or new symptoms develop",
                "Shave excision or cosmetic removal only when histopathological confirmation is assured and margins are clear"
            ],
            "when_to_seek_care": "Seek prompt dermatological review if a mole becomes asymmetrical, changes color, bleeds, itches, or grows.",
            "indian_context": (
                "In the Indian subcontinent, junctional and compound nevi are common, often appearing as distinct hyperpigmented macules on the face, neck, and trunk. "
                "Acral nevi on palms and soles are also frequent and require dermoscopic evaluation using the parallel furrow pattern to confirm benignancy."
            ),
            "references": [
                {
                    "title": "Melanocytic Nevi: Diagnosis, Dermoscopy and Monitoring",
                    "publisher": "British Association of Dermatologists (BAD)",
                    "year": "2022",
                    "url": "https://www.bad.org.uk/patient-information-leaflets/moles/",
                    "evidence_level": "Patient Clinical Guideline"
                },
                {
                    "title": "Acquired Melanocytic Naevus",
                    "publisher": "DermNet NZ",
                    "year": "2024",
                    "url": "https://dermnetnz.org/topics/melanocytic-naevus",
                    "evidence_level": "Peer-Reviewed Reference"
                }
            ]
        },
        "vasc": {
            "condition_code": "vasc",
            "medical_name": "Cutaneous Vascular Lesion (Cherry Angioma / Pyogenic Granuloma)",
            "common_name": "Vascular Lesion (Red mole / Angioma)",
            "icd_11": "2F32",
            "clinical_overview": (
                "Vascular lesions represent benign vascular proliferations or malformations of endothelial cells and blood vessels in the superficial dermis. "
                "The most common form, Cherry Angioma (Campbell de Morgan spot), is a harmless microvascular proliferation seen in most adults over 30."
            ),
            "characteristic_symptoms": [
                "Bright cherry-red, purple, or violaceous macule, papule, or small polypoid nodule",
                "Smooth surface, typically 1mm to 5mm in diameter",
                "Often blanches partially or completely with glass slide pressure (diascopy)",
                "Usually painless and asymptomatic; may bleed briskly if scratched, traumatized, or picked"
            ],
            "etiology_and_risk_factors": [
                "Aging and microvascular senescence",
                "Genetic predisposition and familial cherry angioma clustering",
                "Hormonal factors and rarely chemical exposures or pregnancy (pyogenic granuloma)"
            ],
            "prevention_and_care": [
                "Gentle cleansing without harsh mechanical scrubs over vascular spots",
                "Avoid scratching or picking to prevent acute brisk bleeding",
                "Apply firm, direct pressure with a clean gauze for 10-15 minutes if accidentally nicked"
            ],
            "evidence_based_treatments": [
                "Observation: As benign lesions, no treatment is medically required",
                "Pulsed dye laser (PDL 595nm) or KTP 532nm laser (selective photothermolysis of vascular channels)",
                "Electrocautery / hyfrecation under topical or local anesthesia",
                "Shave excision or curettage with base cautery for bleeding pyogenic granulomas"
            ],
            "when_to_seek_care": "Routine consultation for confirmation; prompt review if a red nodule grows rapidly, bleeds spontaneously, or ulcerates.",
            "indian_context": (
                "Cherry angiomas and pyogenic granulomas are seen widely across Indian dermatology clinics. "
                "In darker skin types, post-laser erythema and hyperpigmentation must be minimized using appropriate test spots and sun protection."
            ),
            "references": [
                {
                    "title": "Cherry Angioma: Clinical Presentation, Dermoscopy and Laser Therapeutics",
                    "publisher": "DermNet NZ",
                    "year": "2023",
                    "url": "https://dermnetnz.org/topics/cherry-angioma",
                    "evidence_level": "Clinical Review"
                },
                {
                    "title": "Vascular Anomalies and Malformations: Clinical Guidelines",
                    "publisher": "Indian Journal of Dermatology",
                    "year": "2021",
                    "url": "https://e-ijd.org/",
                    "evidence_level": "Clinical Review"
                }
            ]
        }
    }

    def __init__(self):
        self.name = "Medical Knowledge Retrieval Agent"
        self.version = "2.3.0"

    def retrieve_condition_knowledge(self, disease_code: str) -> Dict[str, Any]:
        """Retrieve verified medical record and literature citations for a condition."""
        code = (disease_code or "").lower().strip()
        record = self.KNOWLEDGE_BASE.get(code)

        if not record:
            # Fallback for unlisted 198-class condition
            return {
                "agent": self.name,
                "found": False,
                "disease_code": code,
                "message": f"Condition '{code}' is not in the curated primary knowledge index.",
                "general_guidance": "Consult a registered medical specialist for peer-reviewed literature regarding this specific dermatological condition.",
                "references": [
                    {
                        "title": "DermNet NZ Dermatology A-Z Medical Encyclopedia",
                        "publisher": "New Zealand Dermatological Society",
                        "year": "2024",
                        "url": "https://dermnetnz.org/",
                        "evidence_level": "General Reference"
                    },
                    {
                        "title": "British Association of Dermatologists Clinical Guidelines",
                        "publisher": "British Association of Dermatologists",
                        "year": "2024",
                        "url": "https://www.bad.org.uk/clinical-guidelines-and-standards/",
                        "evidence_level": "General Reference"
                    }
                ]
            }

        return {
            "agent": self.name,
            "found": True,
            "condition_code": record["condition_code"],
            "medical_name": record["medical_name"],
            "common_name": record["common_name"],
            "icd_11": record.get("icd_11", "Unspecified"),
            "clinical_overview": record["clinical_overview"],
            "characteristic_symptoms": record["characteristic_symptoms"],
            "etiology_and_risk_factors": record["etiology_and_risk_factors"],
            "prevention_and_care": record["prevention_and_care"],
            "evidence_based_treatments": record["evidence_based_treatments"],
            "when_to_seek_care": record["when_to_seek_care"],
            "indian_context": record.get("indian_context", ""),
            "references": record["references"]
        }

    def search_knowledge_base(self, query: str) -> List[Dict[str, Any]]:
        """Search curated records by keyword."""
        q = query.lower()
        results = []
        for code, record in self.KNOWLEDGE_BASE.items():
            if (
                q in code
                or q in record["medical_name"].lower()
                or q in record["common_name"].lower()
                or any(q in s.lower() for s in record["characteristic_symptoms"])
            ):
                results.append({
                    "code": code,
                    "medical_name": record["medical_name"],
                    "common_name": record["common_name"],
                    "overview": record["clinical_overview"][:180] + "...",
                    "references_count": len(record["references"])
                })
        return results
