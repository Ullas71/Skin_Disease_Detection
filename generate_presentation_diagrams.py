"""
Script to generate publication-grade technical architecture and workflow diagrams
for the 15-slide final year presentation.
"""

import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "paper_figures")
os.makedirs(OUTPUT_DIR, exist_ok=True)

plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['font.family'] = 'sans-serif'


def create_system_architecture_diagram():
    fig, ax = plt.subplots(figsize=(14, 7), dpi=300)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 7)
    ax.axis('off')

    # Background canvas
    fig.patch.set_facecolor('#F8FAFC')
    ax.set_facecolor('#F8FAFC')

    def draw_box(x, y, w, h, bg_color, border_color, title, subtitle="", radius=0.15):
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.03,rounding_size={radius}",
                                      facecolor=bg_color, edgecolor=border_color, linewidth=1.5, zorder=2)
        ax.add_patch(rect)
        if subtitle:
            ax.text(x + w/2, y + h*0.62, title, ha='center', va='center', fontsize=9.5, fontweight='bold', color='#0F172A', zorder=3)
            ax.text(x + w/2, y + h*0.30, subtitle, ha='center', va='center', fontsize=8, color='#475569', zorder=3)
        else:
            ax.text(x + w/2, y + h/2, title, ha='center', va='center', fontsize=9, fontweight='bold', color='#0F172A', zorder=3)

    def draw_arrow(x1, y1, x2, y2, color='#0D9488', lw=1.8, label=""):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", color=color, lw=lw, mutation_scale=14), zorder=4)
        if label:
            ax.text((x1+x2)/2, (y1+y2)/2 + 0.12, label, ha='center', va='bottom', fontsize=7.5, color='#0F172A', fontweight='semibold', zorder=5)

    # Containers / Phases
    # Phase 1: Presentation & Ingestion
    p1 = patches.FancyBboxPatch((0.4, 0.4), 2.8, 6.2, boxstyle="round,pad=0.1,rounding_size=0.2",
                                facecolor='#EFF6FF', edgecolor='#93C5FD', linewidth=1.2, linestyle='--')
    ax.add_patch(p1)
    ax.text(1.8, 6.35, "CLIENT / PRESENTATION", ha='center', fontsize=9.5, fontweight='bold', color='#1E40AF')

    draw_box(0.6, 4.8, 2.4, 1.2, '#FFFFFF', '#3B82F6', "User Portal (SPA)", "index.html (Vanilla JS)")
    draw_box(0.6, 3.2, 2.4, 1.2, '#FFFFFF', '#3B82F6', "Symptom Checklist", "Clinical Intake Form")
    draw_box(0.6, 1.6, 2.4, 1.2, '#FFFFFF', '#3B82F6', "Image Capture / Upload", "Base64 Lesion Encoder")

    # Phase 2: Gateway & Pre-Flight
    p2 = patches.FancyBboxPatch((3.5, 0.4), 3.0, 6.2, boxstyle="round,pad=0.1,rounding_size=0.2",
                                facecolor='#F0FDF4', edgecolor='#86EFAC', linewidth=1.2, linestyle='--')
    ax.add_patch(p2)
    ax.text(5.0, 6.35, "GATEWAY & PRE-FLIGHT", ha='center', fontsize=9.5, fontweight='bold', color='#166534')

    draw_box(3.7, 4.9, 2.6, 1.1, '#FFFFFF', '#10B981', "HTTP REST Server", "web_server.py (Port 7860)")
    draw_box(3.7, 3.5, 2.6, 1.1, '#FEF2F2', '#EF4444', "Emergency Pre-Screen", "Airway / SJS Safety Halt")
    draw_box(3.7, 2.1, 2.6, 1.1, '#FFFFFF', '#10B981', "Agent 1: Quality Gate", "Laplacian Blur, Lum, Contr")
    draw_box(3.7, 0.7, 2.6, 1.1, '#FFFFFF', '#10B981', "Auth & Security", "bcrypt / PBKDF2 / Sessions")

    # Phase 3: AI Inference Core
    p3 = patches.FancyBboxPatch((6.8, 0.4), 3.6, 6.2, boxstyle="round,pad=0.1,rounding_size=0.2",
                                facecolor='#F0FDFA', edgecolor='#5EEAD4', linewidth=1.2, linestyle='--')
    ax.add_patch(p3)
    ax.text(8.6, 6.35, "HYBRID AI CORE & AGENTS", ha='center', fontsize=9.5, fontweight='bold', color='#0F766E')

    draw_box(7.0, 4.7, 3.2, 1.3, '#FFFFFF', '#0D9488', "CNN: EfficientNet-B0", "Local Features (MBConv, SE)")
    draw_box(7.0, 3.1, 3.2, 1.3, '#FFFFFF', '#0D9488', "ViT: ViT-B/16 Patch-16", "Global Self-Attention (12L/12H)")
    draw_box(7.0, 1.6, 3.2, 1.2, '#FEF9C3', '#EAB308', "Late Fusion Ensemble", "P = 0.8*ViT + 0.2*CNN")
    draw_box(7.0, 0.6, 3.2, 0.8, '#FFFFFF', '#0D9488', "Agent 2: Uncertainty", "Shannon Entropy + Margin")

    # Phase 4: Clinical Triage & Persistence
    p4 = patches.FancyBboxPatch((10.7, 0.4), 2.9, 6.2, boxstyle="round,pad=0.1,rounding_size=0.2",
                                facecolor='#FAF5FF', edgecolor='#D8B4FE', linewidth=1.2, linestyle='--')
    ax.add_patch(p4)
    ax.text(12.15, 6.35, "CLINICAL TRIAGE & DATA", ha='center', fontsize=9.5, fontweight='bold', color='#6B21A8')

    draw_box(10.9, 4.9, 2.5, 1.1, '#FFFFFF', '#8B5CF6', "Agent 4: Medical Triage", "Deterministic Rules Engine")
    draw_box(10.9, 3.5, 2.5, 1.1, '#FFFFFF', '#8B5CF6', "Agent 5: RAG Engine", "BAD / DermNet / ICD-11 KB")
    draw_box(10.9, 2.1, 2.5, 1.1, '#FFFFFF', '#8B5CF6', "Agent 7: PDF Report", "ReportLab Generator")
    draw_box(10.9, 0.7, 2.5, 1.1, '#FFFFFF', '#8B5CF6', "MySQL 8.x Database", "skin_disease Schema")

    # Connectors
    draw_arrow(3.0, 5.4, 3.7, 5.4, label="REST / Auth")
    draw_arrow(5.0, 4.9, 5.0, 4.6)
    draw_arrow(5.0, 3.5, 5.0, 3.2)
    draw_arrow(6.3, 2.65, 7.0, 4.9, label="Pass Quality")
    draw_arrow(6.3, 2.65, 7.0, 3.5)
    draw_arrow(8.6, 4.7, 8.6, 2.8)
    draw_arrow(8.6, 3.1, 8.6, 2.8)
    draw_arrow(8.6, 1.6, 8.6, 1.4)
    draw_arrow(10.2, 2.2, 10.9, 5.2, label="Candidate dx")
    draw_arrow(12.15, 4.9, 12.15, 4.6)
    draw_arrow(12.15, 3.5, 12.15, 3.2)
    draw_arrow(12.15, 2.1, 12.15, 1.8)

    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, "diag_system_architecture.png")
    plt.savefig(out_path, dpi=300, facecolor=fig.get_facecolor(), edgecolor='none')
    plt.close()
    print(f"Saved: {out_path}")


def create_methodology_workflow_diagram():
    fig, ax = plt.subplots(figsize=(14, 6), dpi=300)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 6)
    ax.axis('off')

    fig.patch.set_facecolor('#F8FAFC')
    ax.set_facecolor('#F8FAFC')

    steps = [
        ("Step 1: Input", "Dermoscopic Image\n& Patient Symptoms\n(Base64 REST Payload)", "#EFF6FF", "#3B82F6"),
        ("Step 2: Quality Gate", "Laplacian Blur Check\nLuminance (18-240)\nContrast & Size >= 100px", "#F0FDF4", "#10B981"),
        ("Step 3: Preprocessing", "Resize to 224x224 RGB\nDual-Stream Normalization\nImageNet & Standard", "#F0FDFA", "#0D9488"),
        ("Step 4: Dual Inference", "Parallel CNN & ViT\nConvolution + Attention\nSoftmax Probability Vectors", "#FAF5FF", "#8B5CF6"),
        ("Step 5: Late Fusion", "Weighted Combination\n0.8 ViT + 0.2 CNN\nShannon Entropy & Margin", "#FEF9C3", "#EAB308"),
        ("Step 6: Triage & Output", "Deterministic Triage\nEvidence-based RAG\nReportLab PDF & MySQL", "#FEF2F2", "#EF4444")
    ]

    for i, (title, desc, bg, border) in enumerate(steps):
        x = 0.5 + i * 2.25
        y = 1.2
        w = 1.95
        h = 3.6
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.15",
                                      facecolor=bg, edgecolor=border, linewidth=1.6, zorder=2)
        ax.add_patch(rect)

        # Header tag
        tag = patches.FancyBboxPatch((x+0.1, y+h-0.65), w-0.2, 0.5, boxstyle="round,pad=0.02,rounding_size=0.08",
                                     facecolor=border, edgecolor='none', zorder=3)
        ax.add_patch(tag)
        ax.text(x + w/2, y + h - 0.40, title, ha='center', va='center', fontsize=8.5, fontweight='bold', color='#FFFFFF', zorder=4)

        # Description
        ax.text(x + w/2, y + h/2 - 0.2, desc, ha='center', va='center', fontsize=8, color='#1E293B', zorder=3, multialignment='center')

        # Arrow to next
        if i < len(steps) - 1:
            ax.annotate("", xy=(x + w + 0.28, y + h/2), xytext=(x + w + 0.02, y + h/2),
                        arrowprops=dict(arrowstyle="->", color='#0D9488', lw=2.2, mutation_scale=16), zorder=5)

    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, "diag_methodology_workflow.png")
    plt.savefig(out_path, dpi=300, facecolor=fig.get_facecolor(), edgecolor='none')
    plt.close()
    print(f"Saved: {out_path}")


def create_cnn_architecture_diagram():
    fig, ax = plt.subplots(figsize=(14, 6), dpi=300)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 6)
    ax.axis('off')

    fig.patch.set_facecolor('#F8FAFC')
    ax.set_facecolor('#F8FAFC')

    stages = [
        ("Input", "Dermoscopic\nLesion Image\n224 x 224 x 3", "#E2E8F0", "#64748B"),
        ("Stem Conv", "Conv3x3, s=2\n32 filters\nSwish + BN", "#DBEAFE", "#3B82F6"),
        ("MBConv 1", "MBConv1, k3x3\n16 channels\nSE Ratio = 0.25", "#CFFAFE", "#06B6D4"),
        ("MBConv 2-3", "MBConv6, k3x3/k5\n24-40 channels\nDownsampling", "#D1FAE5", "#10B981"),
        ("MBConv 4-5", "MBConv6, k3x3/k5\n80-112 channels\nFeature Stacking", "#FEF3C7", "#F59E0B"),
        ("MBConv 6-7", "MBConv6, k3x3/k5\n192-320 channels\nHigh-level Semantics", "#EDE9FE", "#8B5CF6"),
        ("Head", "Conv1x1 (1280)\nGlobal Avg Pool\nDropout (0.2)", "#FCE7F3", "#EC4899"),
        ("Classifier", "Linear(1280, 7)\nSoftmax Probabilities\n83.43% Test Acc", "#FEE2E2", "#EF4444")
    ]

    for i, (name, details, bg, border) in enumerate(stages):
        x = 0.4 + i * 1.68
        y = 1.3
        w = 1.48
        h = 3.4
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.12",
                                      facecolor=bg, edgecolor=border, linewidth=1.5, zorder=2)
        ax.add_patch(rect)

        # Header tag
        tag = patches.FancyBboxPatch((x+0.08, y+h-0.55), w-0.16, 0.42, boxstyle="round,pad=0.02,rounding_size=0.06",
                                     facecolor=border, edgecolor='none', zorder=3)
        ax.add_patch(tag)
        ax.text(x + w/2, y + h - 0.34, name, ha='center', va='center', fontsize=8, fontweight='bold', color='#FFFFFF', zorder=4)

        # Details
        ax.text(x + w/2, y + h/2 - 0.2, details, ha='center', va='center', fontsize=7.5, color='#1E293B', zorder=3, multialignment='center')

        if i < len(stages) - 1:
            ax.annotate("", xy=(x + w + 0.18, y + h/2), xytext=(x + w + 0.02, y + h/2),
                        arrowprops=dict(arrowstyle="->", color='#475569', lw=1.8, mutation_scale=12), zorder=5)

    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, "diag_cnn_architecture.png")
    plt.savefig(out_path, dpi=300, facecolor=fig.get_facecolor(), edgecolor='none')
    plt.close()
    print(f"Saved: {out_path}")


def create_hybrid_architecture_diagram():
    fig, ax = plt.subplots(figsize=(14, 7), dpi=300)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 7)
    ax.axis('off')

    fig.patch.set_facecolor('#F8FAFC')
    ax.set_facecolor('#F8FAFC')

    def draw_block(x, y, w, h, bg, border, title, desc="", r=0.12):
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.03,rounding_size={r}",
                                      facecolor=bg, edgecolor=border, linewidth=1.5, zorder=2)
        ax.add_patch(rect)
        if desc:
            ax.text(x + w/2, y + h*0.64, title, ha='center', va='center', fontsize=9, fontweight='bold', color='#0F172A', zorder=3)
            ax.text(x + w/2, y + h*0.30, desc, ha='center', va='center', fontsize=7.5, color='#475569', zorder=3, multialignment='center')
        else:
            ax.text(x + w/2, y + h/2, title, ha='center', va='center', fontsize=8.5, fontweight='bold', color='#0F172A', zorder=3)

    # Input image
    draw_block(0.4, 2.5, 1.8, 2.0, '#E2E8F0', '#64748B', "Input Lesion", "224 x 224 x 3 RGB\nDermoscopic Image")

    # Top Branch: CNN
    ax.text(5.2, 6.4, "CNN BRANCH: LOCAL TEXTURE EXTRACTION", fontsize=9.5, fontweight='bold', color='#1E40AF')
    draw_block(2.8, 5.0, 2.1, 1.2, '#EFF6FF', '#3B82F6', "EfficientNet-B0", "MBConv Residual Blocks\nSqueeze & Excitation")
    draw_block(5.4, 5.0, 2.1, 1.2, '#EFF6FF', '#3B82F6', "CNN Classifier", "Linear(1280, 7)\nSoftmax Probabilities")
    draw_block(8.0, 5.0, 1.8, 1.2, '#DBEAFE', '#2563EB', "P_cnn in R^7", "Local Texture Vector\n(Weight = 0.2)")

    # Bottom Branch: ViT
    ax.text(5.2, 0.45, "TRANSFORMER BRANCH: GLOBAL CONTEXT & ATTENTION", fontsize=9.5, fontweight='bold', color='#0F766E')
    draw_block(2.8, 1.0, 2.1, 1.2, '#F0FDFA', '#0D9488', "Patch Partition", "16 x 16 Non-overlap\n196 Patches + [CLS]")
    draw_block(5.4, 1.0, 2.1, 1.2, '#F0FDFA', '#0D9488', "ViT-B/16 Encoder", "12 Transformer Layers\n12 Attention Heads")
    draw_block(8.0, 1.0, 1.8, 1.2, '#CCFBF1', '#0F766E', "P_vit in R^7", "Global Context Vector\n(Weight = 0.8)")

    # Center: Late Fusion Module
    p_fuse = patches.FancyBboxPatch((10.3, 2.0), 3.3, 3.0, boxstyle="round,pad=0.06,rounding_size=0.18",
                                    facecolor='#FEF9C3', edgecolor='#EAB308', linewidth=2.0, zorder=2)
    ax.add_patch(p_fuse)
    ax.text(11.95, 4.6, "LATE FUSION MODULE", ha='center', fontsize=9.5, fontweight='bold', color='#854D0E', zorder=3)
    ax.text(11.95, 3.8, "P_hybrid = 0.8 * P_vit + 0.2 * P_cnn", ha='center', fontsize=8.5, fontweight='bold', color='#0F172A', zorder=3)
    ax.text(11.95, 3.0, "Shannon Entropy: H = -sum(p * ln p)\nMargin: delta_p = p(1) - p(2)\nTest Accuracy: 87.23% | Macro F1: 79.02%",
            ha='center', fontsize=7.5, color='#475569', zorder=3, multialignment='center')
    ax.text(11.95, 2.3, "Output: Top-1 Class + Medical Info", ha='center', fontsize=8, fontweight='bold', color='#166534', zorder=3)

    # Connections
    def arrow(x1, y1, x2, y2, color='#475569', label=""):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", color=color, lw=1.8, mutation_scale=14), zorder=4)
        if label:
            ax.text((x1+x2)/2, (y1+y2)/2+0.1, label, ha='center', fontsize=7.5, color='#0F172A', fontweight='bold', zorder=5)

    arrow(2.2, 3.8, 2.8, 5.6, color='#2563EB', label="ImageNet Norm")
    arrow(2.2, 3.2, 2.8, 1.6, color='#0D9488', label="Linear Scaling")
    arrow(4.9, 5.6, 5.4, 5.6)
    arrow(7.5, 5.6, 8.0, 5.6)
    arrow(4.9, 1.6, 5.4, 1.6)
    arrow(7.5, 1.6, 8.0, 1.6)
    arrow(9.8, 5.6, 10.3, 4.0, color='#2563EB', label="0.2 x P_cnn")
    arrow(9.8, 1.6, 10.3, 3.0, color='#0D9488', label="0.8 x P_vit")

    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, "diag_hybrid_architecture.png")
    plt.savefig(out_path, dpi=300, facecolor=fig.get_facecolor(), edgecolor='none')
    plt.close()
    print(f"Saved: {out_path}")


def create_ui_showcase_diagram():
    fig, axes = plt.subplots(2, 2, figsize=(14, 7.5), dpi=300)
    fig.patch.set_facecolor('#F8FAFC')

    # Panel 1: Login & Registration SPA
    ax1 = axes[0, 0]
    ax1.set_facecolor('#FFFFFF')
    ax1.set_title("1. Secure Authentication & User Registration Portal", fontsize=10, fontweight='bold', color='#1E3A8A', pad=8)
    ax1.text(0.5, 0.85, "SkinScan AI: Clinical Diagnostic Portal", ha='center', fontsize=9.5, fontweight='bold', color='#0F172A')
    ax1.text(0.5, 0.70, "[ Username / Email Address ]", ha='center', fontsize=8, color='#64748B', bbox=dict(boxstyle="round,pad=0.3", fc="#F1F5F9", ec="#CBD5E1"))
    ax1.text(0.5, 0.50, "[ Password (bcrypt encrypted) ]", ha='center', fontsize=8, color='#64748B', bbox=dict(boxstyle="round,pad=0.3", fc="#F1F5F9", ec="#CBD5E1"))
    ax1.text(0.5, 0.30, "[ Sign In Securely ]", ha='center', fontsize=8.5, fontweight='bold', color='#FFFFFF', bbox=dict(boxstyle="round,pad=0.4", fc="#2563EB", ec="#1D4ED8"))
    ax1.text(0.5, 0.12, "Features: Account lockout after 5 fails | PBKDF2 fallback | Token Session", ha='center', fontsize=7.5, color='#475569')
    ax1.axis('off')

    # Panel 2: Image Quality Check & Symptoms Intake
    ax2 = axes[0, 1]
    ax2.set_facecolor('#FFFFFF')
    ax2.set_title("2. Image Upload & Real-Time Quality Gate Pre-Check", fontsize=10, fontweight='bold', color='#0D9488', pad=8)
    ax2.text(0.5, 0.86, "Quality Score: 92/100 (Optimal for Clinical Analysis)", ha='center', fontsize=9, fontweight='bold', color='#166534',
             bbox=dict(boxstyle="round,pad=0.3", fc="#DCFCE7", ec="#86EFAC"))
    ax2.text(0.5, 0.65, "• Blur Score: 142.5 (Threshold: >= 12.0) [PASS]\n• Mean Luminance: 138.2 (Range: 18 - 240) [PASS]\n• Standard Deviation: 48.6 (Contrast: >= 12.0) [PASS]\n• Dimensions: 600 x 450 px (Minimum: >= 100 px) [PASS]",
             ha='center', fontsize=7.5, color='#1E293B')
    ax2.text(0.5, 0.28, "Symptom Checklist: Duration (Months) | Rapid Growth | Bleeding [YES]", ha='center', fontsize=8, fontweight='semibold', color='#0F172A',
             bbox=dict(boxstyle="round,pad=0.3", fc="#F8FAFC", ec="#E2E8F0"))
    ax2.text(0.5, 0.10, "Safety Halt Rule: Emergency symptoms divert immediately to triage", ha='center', fontsize=7.5, color='#DC2626')
    ax2.axis('off')

    # Panel 3: Prediction & Triage Dashboard
    ax3 = axes[1, 0]
    ax3.set_facecolor('#FFFFFF')
    ax3.set_title("3. Multi-Agent Prediction & Warning-Sign Triage", fontsize=10, fontweight='bold', color='#B45309', pad=8)
    ax3.text(0.5, 0.86, "TRIAGE: PROMPT DERMATOLOGICAL EVALUATION", ha='center', fontsize=9, fontweight='bold', color='#991B1B',
             bbox=dict(boxstyle="round,pad=0.3", fc="#FEE2E2", ec="#FCA5A5"))
    ax3.text(0.5, 0.65, "• Top Predicted Condition: Cutaneous Melanoma (mel)\n• Hybrid Model Confidence: 87.23% | Uncertainty: LOW\n• Shannon Entropy: 0.82 (Confident) | Margin: 0.68\n• Concordance: Bleeding and evolution concordant with malignancy",
             ha='center', fontsize=7.5, color='#1E293B')
    ax3.text(0.5, 0.28, "Deterministic Rule: Benign AI prediction NEVER overrides bleeding / ABCDE warning signs", ha='center', fontsize=7.5, fontweight='semibold', color='#B91C1C',
             bbox=dict(boxstyle="round,pad=0.25", fc="#FEF2F2", ec="#F87171"))
    ax3.text(0.5, 0.10, "Includes: Questions for Dermatologist & Trusted BAD/DermNet Citations", ha='center', fontsize=7.5, color='#475569')
    ax3.axis('off')

    # Panel 4: ReportLab Clinical PDF & MySQL History
    ax4 = axes[1, 1]
    ax4.set_facecolor('#FFFFFF')
    ax4.set_title("4. Downloadable Clinical PDF Report & MySQL History", fontsize=10, fontweight='bold', color='#6B21A8', pad=8)
    ax4.text(0.5, 0.86, "Instant Clinical PDF Generation via ReportLab Engine", ha='center', fontsize=9, fontweight='bold', color='#581C87',
             bbox=dict(boxstyle="round,pad=0.3", fc="#F3E8FF", ec="#D8B4FE"))
    ax4.text(0.5, 0.65, "• Publication-grade A4 PDF generated dynamically (/api/assessment/{id}/pdf)\n• Complete audit trail stored in MySQL table: agentic_assessments\n• Contains patient symptom intake, quality metrics, top-3 candidates\n• Evidence-grounded BAD guidelines and ICD-11 coding (e.g. 2C30)",
             ha='center', fontsize=7.5, color='#1E293B')
    ax4.text(0.5, 0.28, "[ Download Full Diagnostic PDF Report ]", ha='center', fontsize=8.5, fontweight='bold', color='#FFFFFF',
             bbox=dict(boxstyle="round,pad=0.4", fc="#7C3AED", ec="#6D28D9"))
    ax4.text(0.5, 0.10, "History: Search, filter by triage, date sorting, and CSV export", ha='center', fontsize=7.5, color='#475569')
    ax4.axis('off')

    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, "diag_ui_showcase.png")
    plt.savefig(out_path, dpi=300, facecolor=fig.get_facecolor(), edgecolor='none')
    plt.close()
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    create_system_architecture_diagram()
    create_methodology_workflow_diagram()
    create_cnn_architecture_diagram()
    create_hybrid_architecture_diagram()
    create_ui_showcase_diagram()

