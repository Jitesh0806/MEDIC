import pandas as pd
from typing import Iterable, List, Tuple, Set, FrozenSet
class DrugDB:
    def __init__(self, dc_path: str) -> None:
        self.dc_df = pd.read_csv(dc_path)
        if "drug_a" not in self.dc_df.columns or "drug_b" not in self.dc_df.columns:
            raise ValueError("DC file must contain 'drug_a' and 'drug_b' columns")
        self._pairs: Set[FrozenSet[str]] = set()
        for a, b in zip(self.dc_df["drug_a"], self.dc_df["drug_b"]):
            if not isinstance(a, str) or not isinstance(b, str): continue
            a_norm = a.lower().strip()
            b_norm = b.lower().strip()
            if a_norm and b_norm: self._pairs.add(frozenset({a_norm, b_norm}))
    def check_interactions(self, drugs_1: Iterable[str], drugs_2: Iterable[str],) -> List[Tuple[str, str]]:
        results: List[Tuple[str, str]] = []
        for d1 in drugs_1:
            for d2 in drugs_2:
                if not d1 or not d2: continue
                d1_norm = d1.lower().strip()
                d2_norm = d2.lower().strip()
                if d1_norm == d2_norm: continue
                if frozenset({d1_norm, d2_norm}) in self._pairs:
                    results.append((d1, d2))
        seen: Set[Tuple[str, str]] = set()
        unique_results: List[Tuple[str, str]] = []
        for pair in results:
            if pair not in seen:
                seen.add(pair)
                unique_results.append(pair)
        return unique_results