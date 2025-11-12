import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from typing import List
class DrugClassifier:
    def __init__(self, csv_path: str):
        self.df = pd.read_csv(csv_path)
        if "drug_name" not in self.df.columns or "category" not in self.df.columns:
            raise ValueError("CSV must contain 'drug_name' and 'category' columns")
        X, y = self.df["drug_name"], self.df["category"]
        self.model = make_pipeline(TfidfVectorizer(), MultinomialNB()).fit(X, y)
        self.manual_map = {
            "tylenol": "Analgesic", "paracetamol": "Analgesic", "ibuprofen": "NSAID", "amoxicillin": "Antibiotic",
            "aspirin": "NSAID", "cetirizine": "Antihistamine", "prednisolone": "Corticosteroid",
            "metformin": "Antidiabetic", "omeprazole": "Antacid", "atorvastatin": "Lipid-Lowering Agent",
            "simvastatin": "Lipid-Lowering Agent", "losartan": "Antihypertensive", "amlodipine": "Antihypertensive",
            "hydrochlorothiazide": "Diuretic", "furosemide": "Diuretic", "gabapentin": "Anticonvulsant",
            "sertraline": "Antidepressant", "citalopram": "Antidepressant", "escitalopram": "Antidepressant",
            "clonazepam": "Anxiolytic", "diazepam": "Anxiolytic",
        }
    def predict(self, drugs: List[str]) -> List[str]:
        if not drugs: return []
        preds = []
        for d in drugs:
            if not isinstance(d, str):
                preds.append("Unknown")
                continue
            key = d.lower().split("_")[0].strip()
            if key in self.manual_map: preds.append(self.manual_map[key])
            else: preds.append(self.model.predict([d])[0])
        return preds