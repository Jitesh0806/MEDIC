import warnings
warnings.filterwarnings("ignore")
from dotenv import load_dotenv
load_dotenv()
from pathlib import Path
import streamlit as st
from llm.langchain_agent import LangchainAgent
from reporting.report_generator import MEDICReport
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "DATA"
DAL_CSV = DATA_DIR / "dal_cleaned.csv"
DC_CSV = DATA_DIR / "dc_cleaned.csv"
TEMP_DIR = BASE_DIR / "temp_uploads"
TEMP_DIR.mkdir(exist_ok=True)
st.set_page_config(page_title="MEDIC Chatbot", layout="centered")
st.title("💊 MEDIC: Medication Extraction and Drug Interaction Chatbot")
st.write("Upload **two prescription bag images**.")
st.info(
    "⚠ This is a demo / educational tool only. It does **not** replace a doctor "
    "or pharmacist. Always consult a licensed professional before making any "
    "medication decisions."
)
col1, col2 = st.columns(2)
with col1:
    uploaded_img1 = st.file_uploader("Upload Image 1", type=["jpg", "jpeg", "png"], key="img1")
with col2:
    uploaded_img2 = st.file_uploader("Upload Image 2", type=["jpg", "jpeg", "png"], key="img2")
results = None
if uploaded_img1 and uploaded_img2:
    img1_path = TEMP_DIR / f"temp_1_{uploaded_img1.name}"
    img2_path = TEMP_DIR / f"temp_2_{uploaded_img2.name}"
    with img1_path.open("wb") as f: f.write(uploaded_img1.getbuffer())
    with img2_path.open("wb") as f: f.write(uploaded_img2.getbuffer())
    medic = MEDICReport(str(DAL_CSV), str(DC_CSV))
    with st.spinner("🔍 Running OCR and interaction analysis..."):
        results = medic.analyze_images(str(img1_path), str(img2_path))
    st.success("✅ Analysis complete! Scroll down to see the results.")
    st.subheader("🖼 Uploaded Images")
    c1, c2 = st.columns(2)
    with c1: st.image(str(img1_path), caption="Prescription Image 1", width="content")
    with c2: st.image(str(img2_path), caption="Prescription Image 2", width="content")
if results:
    st.subheader("💊 Detected Drugs")
    col_d1, col_d2 = st.columns(2)
    with col_d1:
        st.markdown("**Prescription 1**")
        if results["drugs1"]:
            for d, c in zip(results["drugs1"], results["drug_classes1"]):
                st.write(f"**{d}** → _{c}_")
        else: st.write("_No known drugs detected._")
    with col_d2:
        st.markdown("**Prescription 2**")
        if results["drugs2"]:
            for d, c in zip(results["drugs2"], results["drug_classes2"]):
                st.write(f"**{d}** → _{c}_")
        else: st.write("_No known drugs detected._")
    st.subheader("⚠ Potential Contraindications")
    contraindications = results.get("contraindications", [])
    if contraindications:
        for a, b in contraindications:
            st.warning(f"Interaction flagged between **{a}** and **{b}** (based on DC dataset).")
    else: st.success("No interactions from the current DC list were found between these prescriptions.")
    st.subheader("📄 Summary Report")
    st.text(results["summary"])
    st.markdown("---")
    st.subheader("📥 Export Report")
    if st.button("Generate PDF report"):
        from datetime import datetime
        pdf_name = f"MEDIC_Report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
        pdf_path = BASE_DIR / pdf_name
        pdf_file_path = medic.generate_pdf(results, pdf_path)
        with open(pdf_file_path, "rb") as f:
            st.download_button(
                label="⬇️ Download PDF",
                data=f,
                file_name=pdf_name,
                mime="application/pdf",
            )
    st.markdown("---")
    st.subheader("🤖 Ask the AI for a patient-friendly explanation")
    user_q = st.text_area(
        "Optional question (e.g. 'Is this safe for an elderly patient?')",
        value="Please summarise the risks, if any, in simple language.",
    )
    if st.button("Ask AI explanation"):
        try:
            agent = LangchainAgent()
            explanation = agent.explain(
                results["drugs1"],
                results["drugs2"],
                results.get("contraindications", []),
                user_question=user_q,
            )
            st.info(explanation)
        except Exception as e:
            st.error(
                "Could not contact the LLM. Make sure your OPENAI_API_KEY is set."
                f"Details: {e}"
            )
else: st.caption("Upload both images above to start the analysis.")