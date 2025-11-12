from typing import List, Iterable
import easyocr
class OCRProcessor:
    def __init__(self, langs: Iterable[str] | None = None, gpu: bool = False) -> None:
        if langs is None: langs = ["en"]
        self.reader = easyocr.Reader(lang_list=list(langs), gpu=gpu)
    def extract_words(self, image_path: str) -> List[str]:
        results = self.reader.readtext(image_path, detail=0)
        cleaned: List[str] = []
        for r in results:
            if not isinstance(r, str): continue
            text = r.strip()
            if len(text) > 1: cleaned.append(text)
        return cleaned
    def extract_text(self, image_path: str) -> str:
        return " ".join(self.extract_words(image_path))