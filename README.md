# Skin Disease Prediction System (Vision Transformer)

An offline, deep learning skin condition classification and diagnostic assistance application powered by a fine-tuned Vision Transformer (ViT) architecture.

---

## 📁 Project Directory Structure

```text
skin_disease_classifier/
├── model/                               # Local Model Weights & Configurations
│   ├── config.json                      # ViT Model Architecture & Label Mappings (31 classes)
│   ├── model.safetensors               # Fine-tuned Vision Transformer Model Weights (343 MB)
│   └── preprocessor_config.json        # Image Normalization & Preprocessing Settings
├── web_server.py                        # HTTP Backend API & Local Server
├── index.html                           # Modern Glassmorphic Web Application UI
├── test_skin_disease.py                 # Command-Line Inference Test Script
└── README.md                            # Project Documentation
```

---

## 🚀 How to Run the Project

### 1. Launch Interactive Web Application
```bash
python web_server.py
```
Open your browser and navigate to:
**`http://localhost:7860`**

### 2. Run Command-Line Inference
```bash
# Test with any skin image file
python test_skin_disease.py --image "path/to/skin_lesion.jpg"
```

---

## 💡 Model Architecture Details

* **Base Model**: Vision Transformer (`google/vit-base-patch16-224`)
* **Input Resolution**: $224 \times 224$ pixels ($16 \times 16$ patch resolution)
* **Categories**: 31 Skin Disease & Dermatological Lesion Classes
* **Inference Mode**: Fully offline loading from `./model/` directory
