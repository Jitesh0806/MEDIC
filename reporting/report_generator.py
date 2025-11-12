from __future__ import annotations
from pathlib import Path
from typing import Dict, List, Tuple, Any
from db.drug_db import DrugDB
from ocr.ocr_processor import OCRProcessor
from similarity.text_matcher import TextMatcher
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.pdfbase import pdfmetrics
from datetime import datetime
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image,
    KeepTogether,
)
from reportlab.pdfbase.ttfonts import TTFont
from ml.drug_classifier import DrugClassifier
class MEDICReport:
    def __init__(self, dal_csv_path: str, dc_csv_path: str, ocr_langs=None) -> None:
        self.matcher = TextMatcher(dal_csv_path)
        self.db = DrugDB(dc_csv_path)
        self.ocr = OCRProcessor(langs=ocr_langs or ["en"], gpu=False)
        self.classifier = DrugClassifier(str(Path(dal_csv_path).parent / "drug_classes.csv"))
    def analyze_images(self, img1_path: str, img2_path: str) -> Dict[str, Any]:
        words1 = self.ocr.extract_words(img1_path)
        words2 = self.ocr.extract_words(img2_path)
        drugs1 = self.matcher.match(words1)
        drugs2 = self.matcher.match(words2)
        drug_classes1 = self.classifier.predict(drugs1)
        drug_classes2 = self.classifier.predict(drugs2)
        contraindications = self.db.check_interactions(drugs1, drugs2)
        summary = self._build_summary(drugs1, drugs2, contraindications)
        return {
            "words1": words1,
            "words2": words2,
            "drugs1": drugs1,
            "drugs2": drugs2,
            "drug_classes1": drug_classes1,
            "drug_classes2": drug_classes2,
            "contraindications": contraindications,
            "summary": summary,
        }
    def _build_summary(drugs1: List[str], drugs2: List[str], contraindications: List[Tuple[str, str]]) -> str:
        lines = [
            "-" * 75,
            "MEDIC – Medication Extraction and Interaction Report",
            "-" * 75,
            "",
            f"Detected drugs in Prescription 1: {', '.join(drugs1) if drugs1 else 'None detected'}",
            "",
            f"Detected drugs in Prescription 2: {', '.join(drugs2) if drugs2 else 'None detected'}",
            "",
            "Potential drug–drug interactions :",
        ]
        if contraindications: lines += [f"  • {a} × {b}" for a, b in contraindications]
        else: lines.append("  None found.")
        lines += [
            "",
            "⚠ DISCLAIMER:",
            "This tool is a prototype and does NOT replace professional medical advice.",
        ]
        return "\n".join(lines)
    def generate_pdf(self, results: Dict[str, Any], output_path: str | Path) -> Path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        font_path = Path(__file__).resolve().parent / "DejaVuSans.ttf"
        if not font_path.exists(): default_font_name = "Helvetica"
        else:
            pdfmetrics.registerFont(TTFont("DejaVuSans", str(font_path)))
            default_font_name = "DejaVuSans"
        doc = SimpleDocTemplate(
            str(output_path),
            pagesize=A4,
            rightMargin=36,
            leftMargin=36,
            topMargin=54,
            bottomMargin=54,
        )
        base_styles = getSampleStyleSheet()
        styles = {}
        styles["title"] = ParagraphStyle(
            "title",
            parent=base_styles["Heading1"],
            fontName=default_font_name,
            fontSize=18,
            leading=22,
            alignment=1,
            textColor=colors.HexColor("#0b4f6c"),
            spaceAfter=6,
        )
        styles["subtitle"] = ParagraphStyle(
            "subtitle",
            parent=base_styles["Normal"],
            fontName=default_font_name,
            fontSize=11,
            leading=14,
            alignment=1,
            textColor=colors.HexColor("#2a6f97"),
            spaceAfter=12,
        )
        styles["h"] = ParagraphStyle(
            "h",
            parent=base_styles["Heading2"],
            fontName=default_font_name,
            fontSize=13,
            leading=16,
            textColor=colors.HexColor("#0b4f6c"),
            spaceBefore=8,
            spaceAfter=6,
        )
        styles["body"] = ParagraphStyle(
            "body",
            parent=base_styles["BodyText"],
            fontName=default_font_name,
            fontSize=10,
            leading=14,
            spaceAfter=6,
        )
        styles["warning"] = ParagraphStyle(
            "warning",
            parent=base_styles["BodyText"],
            fontName=default_font_name,
            fontSize=10,
            leading=14,
            textColor=colors.red,
            spaceAfter=6,
        )
        styles["footer"] = ParagraphStyle(
            "footer",
            parent=base_styles["Normal"],
            fontName=default_font_name,
            fontSize=8,
            leading=10,
            textColor=colors.grey,
            alignment=1,
        )
        story = []
        story.append(Paragraph("MEDIC REPORT", styles["title"]))
        story.append(Paragraph("Medication Extraction and Drug Interaction Analysis", styles["subtitle"]))
        img1_path = results.get("img1")
        img2_path = results.get("img2")
        images = []
        max_thumb_w = 2.6 * inch
        max_thumb_h = 2.0 * inch
        for p in (img1_path, img2_path):
            if p:
                pth = Path(p)
                if pth.exists():
                    try:
                        im = Image(str(pth))
                        im._restrictSize(max_thumb_w, max_thumb_h)
                        images.append(im)
                    except Exception:
                        pass
        if images:
            if len(images) == 2:
                img_table = Table([[images[0], images[1]]], colWidths=[max_thumb_w, max_thumb_w])
                img_table.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER")]))
                story.append(img_table)
            else:
                story.append(images[0])
            story.append(Spacer(1, 8))
        story.append(Paragraph("1. Detected Drugs", styles["h"]))
        drugs1 = ", ".join(results.get("drugs1", [])) or "None detected"
        drugs2 = ", ".join(results.get("drugs2", [])) or "None detected"
        cell_style = ParagraphStyle("cell", parent=styles["body"], fontName=default_font_name, fontSize=10, leading=13)
        drug_classes1 = results.get("drug_classes1", [])
        drug_classes2 = results.get("drug_classes2", [])
        drugs1_table = ", ".join(f"{d} ({c})" for d, c in zip(results["drugs1"], drug_classes1)) or "None detected"
        drugs2_table = ", ".join(f"{d} ({c})" for d, c in zip(results["drugs2"], drug_classes2)) or "None detected"
        table_data = [
            [Paragraph("<b>Prescription</b>", cell_style), Paragraph("<b>Detected Drugs (Class)</b>", cell_style)],
            [Paragraph("Prescription 1", cell_style), Paragraph(drugs1_table, cell_style)],
            [Paragraph("Prescription 2", cell_style), Paragraph(drugs2_table, cell_style)],
        ]
        tbl = Table(table_data, colWidths=[1.8 * inch, 4.4 * inch], repeatRows=1)
        tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0b4f6c")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("ALIGN", (0, 0), (-1, -1), "LEFT"),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("GRID", (0, 0), (-1, -1), 0.25, colors.lightgrey),
                    ("LEFTPADDING", (0, 0), (-1, -1), 6),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(tbl)
        story.append(Spacer(1, 10))
        story.append(Paragraph("2. Potential Drug Interactions", styles["h"]))
        contraindications = results.get("contraindications", [])
        if contraindications:
            for a, b in contraindications:
                story.append(Paragraph(f"Interaction detected between <b>{a}</b> and <b>{b}</b>.", styles["warning"]))
        else:
            story.append(Paragraph("No interactions found in the current DC dataset.", styles["body"]))
        story.append(Spacer(1, 10))
        story.append(Paragraph("3. Summary", styles["h"]))
        summary_text = results.get("summary", "No summary generated.")
        story.append(KeepTogether([Paragraph(summary_text.replace("\n", "<br/>"), styles["body"])]))
        disclaimer_text = (
            "This report is automatically generated by the MEDIC tool for educational "
            "and research purposes only. This is not medical advice. Always consult a licensed "
            "healthcare professional for clinical decisions."
        )
        story.append(Paragraph(disclaimer_text, styles["body"]))
        story.append(Spacer(1, 12))
        story.append(Paragraph(f"Report generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", styles["footer"]))
        doc.build(story)
        return output_path