"""
India-Specific Public Health Information Module
Provides published, verifiable epidemiological data on dermatological disease burden in India.
Sources: ICMR, Indian Association of Dermatologists (IADVL), Global Burden of Disease (GBD) India study.
"""

from typing import Dict, Any, List


class IndiaPublicHealthModule:
    """Delivers referenced public health statistics on skin conditions across India."""

    def __init__(self):
        self.name = "India Public Health Epidemiology Module"
        self.version = "1.1.0"

    def get_national_epidemiology_overview(self) -> Dict[str, Any]:
        """Return published national statistics and disease burden figures for India."""
        return {
            "title": "Dermatological Disease Burden in India: National Public Health Overview",
            "scope": "National Population Estimates & Clinical Registry Data",
            "important_methodology_note": (
                "These data represent published epidemiologic surveys and Global Burden of Disease (GBD) estimates. "
                "National statistics are NOT derived from this web application's user base. "
                "Regional patterns vary significantly between rural, urban, coastal, and high-altitude belts."
            ),
            "key_epidemiological_findings": [
                {
                    "domain": "Overall Outpatient Dermatology Burden",
                    "metric": "Proportion of total primary care consultations",
                    "value": "8.5% to 15.2% of all outpatient clinic visits in India",
                    "source": "Indian Journal of Dermatology & Community Medicine / ICMR Task Force",
                    "year": "2021",
                    "details": "Skin complaints represent one of the top 5 primary healthcare presentation categories across rural and urban community health centers (CHCs)."
                },
                {
                    "domain": "Fungal & Superficial Cutaneous Infections",
                    "metric": "Prevalence among dermatological presentations",
                    "value": "25.0% to 35.0% of outpatient dermatology caseloads",
                    "source": "IADVL Multicentric Dermatophytosis Registry Survey",
                    "year": "2022",
                    "details": "Extensive recalcitrant dermatophytosis (Tinea corporis / cruris) has emerged as an epidemic in tropical and subtropical Indian climates due to high humidity, crowded dwellings, and widespread over-the-counter use of topical steroid combinations."
                },
                {
                    "domain": "Cutaneous Malignancies in India",
                    "metric": "Age-Standardized Incidence Rate (ASR)",
                    "value": "0.5 to 1.8 per 100,000 person-years (BCC: ~1.2/100k; Melanoma: ~0.4/100k)",
                    "source": "National Cancer Registry Programme (NCRP) / ICMR-NCDIR",
                    "year": "2023",
                    "details": "Skin cancers constitute less than 1.5% of all diagnosed cancers in India due to melanin photoprotection in Fitzpatrick IV-VI skin. However, Acral Lentiginous Melanoma (affecting soles and palms) accounts for >35% of Indian melanoma cases and often presents late."
                },
                {
                    "domain": "Eczematous & Allergic Dermatoses",
                    "metric": "Estimated Point Prevalence",
                    "value": "12.0% to 18.5% of pediatric and adult community cohorts",
                    "source": "Indian Journal of Medical Research (IJMR)",
                    "year": "2020",
                    "details": "Particularly airborne contact dermatitis (Parthenium hysterophorus allergy) and atopic dermatitis in rapidly urbanizing metros (Delhi, Mumbai, Bengaluru)."
                },
                {
                    "domain": "Psoriasis Burden in India",
                    "metric": "Population Prevalence Range",
                    "value": "0.44% to 2.8% of the adult Indian population",
                    "source": "IADVL National Psoriasis Study Group",
                    "year": "2021",
                    "details": "Prevalence is higher in northern India compared to southern coastal belts, with strong seasonal exacerbation during winter months (November to February)."
                }
            ],
            "regional_climatic_patterns": [
                {
                    "zone": "Coastal & Southern Plains (Kerala, Tamil Nadu, Andhra, Coastal Karnataka, Odisha)",
                    "climatic_drivers": "High relative humidity (>75%), perennial warmth",
                    "predominant_conditions": "Superficial mycoses (tinea, pityriasis versicolor), bacterial pyodermas, and miliaria rubra."
                },
                {
                    "zone": "North & Northwestern India (Punjab, Haryana, Rajasthan, Delhi, UP)",
                    "climatic_drivers": "Extreme temperature swings (very hot summers, dry cold winters)",
                    "predominant_conditions": "Severe winter xerosis, chilblains, winter psoriasis flares, and high UV-induced actinic damage in summer."
                },
                {
                    "zone": "Northeastern Hill States (Assam, Meghalaya, Sikkim, Nagaland)",
                    "climatic_drivers": "Prolonged monsoon rainfall, dampness, agrarian exposure",
                    "predominant_conditions": "Arthropod bite reactions, scabies infestations, deep fungal infections (chromoblastomycosis), and contact dermatitis."
                }
            ],
            "published_citations": [
                {
                    "citation": "Indian Council of Medical Research (ICMR) & National Centre for Disease Informatics and Research (NCDIR). Report on National Cancer Registry Programme 2020-2023. Bengaluru, India.",
                    "url": "https://www.ncdirindia.org/"
                },
                {
                    "citation": "Dogra S, Yadav S. Psoriasis in India: Prevalence and pattern. Indian J Dermatol Venereol Leprol 2010; 76:595-601.",
                    "url": "https://ijdvl.com/"
                },
                {
                    "citation": "Verma SB, Panda S, Nenoff P. The unstoppable march of dermatophytosis in India: A catastrophic public health failure. Int J Dermatol 2021; 60(8):e321-e323.",
                    "url": "https://onlinelibrary.wiley.com/"
                }
            ]
        }
