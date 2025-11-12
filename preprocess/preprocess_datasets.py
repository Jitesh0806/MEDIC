import os, re
from pathlib import Path
import pandas as pd

def clean_text(text: str) -> str:
    if pd.isna(text): return ""
    text = str(text)
    text = re.sub(r"\(.*?\)", "", text)
    text = re.sub(r"[^a-zA-Z0-9가-힣\s]", "", text)
    return text.strip()

def preprocess_dal(input_path: str, output_path: str) -> None:
    print(f"Loading DAL dataset from: {input_path}")
    df = pd.read_excel(input_path)
    possible_cols = [col for col in df.columns if "product" in col.lower() or "품목" in col]
    if not possible_cols: raise ValueError("Could not find product name column in DAL file.")
    drug_col = possible_cols[0]
    print(f"Detected drug column: {drug_col}")
    df = df[[drug_col]].copy()
    df[drug_col] = df[drug_col].apply(clean_text)
    df = df[df[drug_col].str.len() > 0]
    df = df.drop_duplicates(subset=[drug_col])
    df.rename(columns={drug_col: "drug_name"}, inplace=True)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"✅ DAL cleaned and saved to {output_path} (Total: {len(df)} entries)")

def preprocess_dc(input_path: str, output_path: str) -> None:
    print(f"Loading DC dataset from: {input_path}")
    df = pd.read_excel(input_path)
    possible_cols = [col for col in df.columns if "product" in col.lower() or "제품" in col]
    if len(possible_cols) < 2: raise ValueError("Could not detect two drug columns in DC dataset.")
    col_a, col_b = possible_cols[:2]
    print(f"Detected columns: {col_a}, {col_b}")
    df = df[[col_a, col_b]].copy()
    df[col_a] = df[col_a].apply(clean_text)
    df[col_b] = df[col_b].apply(clean_text)
    df = df.dropna(subset=[col_a, col_b])
    df = df.drop_duplicates(subset=[col_a, col_b])
    df.rename(columns={col_a: "drug_a", col_b: "drug_b"}, inplace=True)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"✅ DC cleaned and saved to {output_path} (Total: {len(df)} pairs)")

if __name__ == "__main__":
    dal_input = r"C:\Users\Lenovo\OneDrive\Desktop\ML PACKAGE\medic_chatbot\raw_data\DAL_original.xlsx"
    dc_input = r"C:\Users\Lenovo\OneDrive\Desktop\ML PACKAGE\medic_chatbot\raw_data\DC_original.xlsx"
    dal_output = r"C:\Users\Lenovo\OneDrive\Desktop\ML PACKAGE\medic_chatbot\data\dal_cleaned.xlsx"
    dc_output = r"C:\Users\Lenovo\OneDrive\Desktop\ML PACKAGE\medic_chatbot\data\dc_cleaned.xlsx"
    os.makedirs("data", exist_ok=True)
    try:
        preprocess_dal(dal_input, dal_output)
        preprocess_dc(dc_input, dc_output)
    except Exception as e:
        print("❌ Error during preprocessing:", e)