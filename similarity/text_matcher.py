import pandas as pd
from rapidfuzz import fuzz
from typing import Iterable, List
class TextMatcher:
    def __init__(self, dal_path: str, threshold: int = 70) -> None:
        self.dal_df = pd.read_csv(dal_path)
        if "drug_name" not in self.dal_df.columns:
            raise ValueError("DAL file must contain a 'drug_name' column")
        self.threshold = threshold
        self.dal_drugs: List[str] = [
            str(name).strip() for name in self.dal_df["drug_name"].dropna().tolist()
        ]
    def match(self, ocr_words: Iterable[str]) -> List[str]:
        matched: List[str] = []
        for word in ocr_words:
            if not isinstance(word, str):
                continue
            word_clean = word.strip()
            if not word_clean:
                continue
            best_match = None
            best_score = 0
            for drug in self.dal_drugs:
                score = fuzz.ratio(word_clean.lower(), drug.lower())
                if score > best_score:
                    best_score = score
                    best_match = drug
            if best_match and best_score >= self.threshold:
                matched.append(best_match)
        return sorted(set(matched))