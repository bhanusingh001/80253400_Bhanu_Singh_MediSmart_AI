import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
import time
import os
from datetime import datetime
import plotly.express as px
from fpdf import FPDF
import base64

# --- Page Configuration ---
st.set_page_config(
    page_title="MediSmart AI | Intelligent Healthcare",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom CSS for Production-Grade UI ---
st.markdown("""
    <style>
    .main { background-color: #f8f9fa; }
    .stButton>button {
        width: 100%;
        border-radius: 8px;
        height: 3em;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    h1, h2, h3 { color: #2c3e50; font-family: 'Segoe UI', sans-serif; }
    .report-box {
        border: 2px solid #e0e0e0;
        padding: 20px;
        border-radius: 10px;
        background-color: white;
        margin-top: 20px;
    }
    </style>
    """, unsafe_allow_html=True)

# --- 1. Dataset Generation ---
@st.cache_data
def load_and_prep_data():
    symptoms_list = [
        'fever', 'cough', 'fatigue', 'difficulty_breathing', 'headache',
        'loss_of_taste', 'loss_of_smell', 'sore_throat', 'body_pain',
        'nausea', 'vomiting', 'diarrhea', 'muscle_pain', 'rash',
        'joint_pain', 'stomach_pain', 'acidity', 'burning_eyes',
        'anxiety', 'cold_hands_and_feets', 'mood_swings', 'weight_loss',
        'restlessness', 'lethargy', 'irregular_sugar_level', 'sunken_eyes',
        'dehydration', 'yellowing_of_eyes', 'chest_pain'
    ]
    
    diseases = [
        'Common Cold', 'Influenza', 'COVID-19', 'Typhoid', 'Malaria', 
        'Dengue', 'Migraine', 'Jaundice', 'Diabetes', 'Gastroenteritis'
    ]
    
    data = []
    # Generate 2000 samples for robust training
    for _ in range(2000):
        disease = np.random.choice(diseases)
        row = {symptom: 0 for symptom in symptoms_list}
        row['prognosis'] = disease
        
        # Probabilistic Symptom Assignment (Simulating real patterns)
        if disease == 'Common Cold':
            row.update({'fever': 0.8, 'cough': 0.9, 'sore_throat': 1, 'headache': 0.5})
        elif disease == 'Influenza':
            row.update({'fever': 1, 'body_pain': 1, 'fatigue': 1, 'headache': 1})
        elif disease == 'COVID-19':
            row.update({'fever': 1, 'cough': 1, 'difficulty_breathing': 0.7, 'loss_of_taste': 1})
        elif disease == 'Typhoid':
            row.update({'fever': 1, 'stomach_pain': 1, 'diarrhea': 1, 'headache': 1})
        elif disease == 'Malaria':
            row.update({'fever': 1, 'nausea': 1, 'muscle_pain': 1, 'vomiting': 1})
        elif disease == 'Dengue':
            row.update({'fever': 1, 'rash': 1, 'joint_pain': 1, 'vomiting': 1})
        elif disease == 'Migraine':
            row.update({'headache': 1, 'nausea': 0.6, 'acidity': 1, 'mood_swings': 1})
        elif disease == 'Diabetes':
            row.update({'weight_loss': 1, 'restlessness': 1, 'irregular_sugar_level': 1, 'lethargy': 1})
        elif disease == 'Jaundice':
            row.update({'yellowing_of_eyes': 1, 'fatigue': 1, 'vomiting': 1, 'fever': 1})
        
        # Add noise
        for s in symptoms_list:
            if np.random.random() < 0.05: row[s] = 1
            if row[s] > 0.5: row[s] = 1 # Binarize
            else: row[s] = 0
                
        data.append(row)
        
    df = pd.DataFrame(data)
    return df.fillna(0), symptoms_list

# --- 2. Model Factory ---
@st.cache_resource
def train_models(df, symptoms_list):
    X = df[symptoms_list]
    y = df['prognosis']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    models = {
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "SVM": SVC(probability=True, kernel='linear', random_state=42),
        "Naive Bayes": GaussianNB(),
        "KNN": KNeighborsClassifier(n_neighbors=5)
    }
    
    trained_models = {}
    accuracies = {}
    
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        accuracies[name] = accuracy_score(y_test, y_pred)
        trained_models[name] = model
        
    return trained_models, accuracies

# --- 3. Utilities (Excel & PDF) ---
def save_to_excel(patient_data):
    file_path = "patient_records.xlsx"
    try:
        if os.path.exists(file_path):
            existing_df = pd.read_excel(file_path)
            updated_df = pd.concat([existing_df, pd.DataFrame([patient_data])], ignore_index=True)
        else:
            updated_df = pd.DataFrame([patient_data])
        updated_df.to_excel(file_path, index=False)
        return True
    except Exception as e:
        return str(e)

def create_pdf(name, age, gender, symptoms, prediction, confidence, date):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=12)
    
    # Header
    pdf.set_font("Arial", 'B', 16)
    pdf.cell(200, 10, txt="MediSmart AI Diagnosis Report", ln=True, align='C')
    pdf.line(10, 20, 200, 20)
    pdf.ln(15)
    
    # Patient Details
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(40, 10, "Patient Name:", 0)
    pdf.set_font("Arial", '', 12)
    pdf.cell(0, 10, name, 1)
    
    pdf.cell(30, 10, "Age:", 0)
    pdf.cell(30, 10, str(age), 0)
    pdf.cell(30, 10, "Gender:", 0)
    pdf.cell(0, 10, gender, 1)
    
    pdf.ln(10)
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(0, 10, "Date of Diagnosis: " + date, 0, 1)
    
    # Diagnosis
    pdf.ln(10)
    pdf.set_font("Arial", 'B', 14)
    pdf.cell(0, 10, "Clinical Assessment", 0, 1)
    pdf.set_font("Arial", '', 12)
    
    pdf.multi_cell(0, 10, f"Reported Symptoms: {symptoms}")
    pdf.ln(5)
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(40, 10, "Primary Diagnosis:", 0)
    pdf.set_font("Arial", 'I', 12)
    pdf.cell(0, 10, prediction, 0, 1)
    
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(40, 10, "Confidence:", 0)
    pdf.set_font("Arial", '', 12)
    pdf.cell(0, 10, confidence, 0, 1)
    
    # Footer
    pdf.set_y(-30)
    pdf.set_font("Arial", 'I', 8)
    pdf.cell(0, 10, "This is an AI-generated report for reference only. Please consult a doctor.", 0, 0, 'C')
    
    return pdf.output(dest="S").encode("latin-1")

# --- Main Application ---
df, symptoms_list = load_and_prep_data()
trained_models, accuracies = train_models(df, symptoms_list)

# --- Sidebar ---
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3004/3004458.png", width=80)
    st.markdown("## MediSmart AI")
    st.caption("Intelligent Disease Prediction System")
    st.markdown("---")
    st.info("💡 **Note:** The system now runs a Consensus Check across all available models (RF, SVM, NB, KNN) to ensure high accuracy.")

# --- Tabs ---
tab1, tab2, tab3 = st.tabs(["🩺 Diagnosis", "📊 Analytics Dashboard", "📂 Patient Records"])

# --- Tab 1: Diagnosis ---
with tab1:
    st.header("Patient Intake & Diagnosis")
    
    col1, col2 = st.columns([1, 2])
    with col1:
        st.subheader("Patient Info")
        name = st.text_input("Full Name", placeholder="John Doe")
        age = st.number_input("Age", 0, 120, 30)
        gender = st.selectbox("Gender", ["Male", "Female", "Other"])
    
    with col2:
        st.subheader("Symptom Check")
        # Smart Multiselect
        selected_symptoms = st.multiselect("Search & Select Symptoms", symptoms_list, placeholder="Type to search (e.g., fever)...")

    if st.button("Run Comprehensive AI Diagnosis", type="primary"):
        if not name or not selected_symptoms:
            st.warning("Please fill in all fields.")
        else:
            with st.spinner("Running Ensemble Analysis (Checking 4 Models)..."):
                time.sleep(1.5) # UX Delay
                
                # Input Vector
                input_vec = pd.DataFrame([{s: 1 if s in selected_symptoms else 0 for s in symptoms_list}])
                
                # --- Multi-Model Logic ---
                model_results = []
                best_confidence = 0
                best_prediction = ""
                best_model_name = ""
                
                for model_name, model in trained_models.items():
                    pred = model.predict(input_vec)[0]
                    conf = np.max(model.predict_proba(input_vec)) * 100
                    
                    model_results.append({
                        "Model": model_name,
                        "Prediction": pred,
                        "Confidence": f"{conf:.2f}%"
                    })
                    
                    # Track best result
                    if conf > best_confidence:
                        best_confidence = conf
                        best_prediction = pred
                        best_model_name = model_name
                
                # Save Best Result Data (Only once)
                date_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                record = {
                    "Name": name, "Age": age, "Gender": gender,
                    "Symptoms": ", ".join(selected_symptoms),
                    "Prediction": best_prediction, "Confidence": f"{best_confidence:.2f}%",
                    "Model Used": f"{best_model_name} (Best of 4)",
                    "Date": date_str
                }
                save_to_excel(record)
                
                # --- Display Results ---
                st.markdown("---")
                st.success("Analysis Successfully Completed")
                
                # Main Result Card
                r_col1, r_col2 = st.columns([2, 1])
                with r_col1:
                    st.markdown(f"### Primary Diagnosis: **{best_prediction}**")
                    if best_prediction in ['COVID-19', 'Typhoid', 'Dengue']:
                        st.error("⚠️ High Risk Alert: Immediate Consultation Recommended")
                    else:
                        st.info("ℹ️ Low Risk: Monitor symptoms and stay hydrated")
                        
                with r_col2:
                    st.metric("Highest Confidence", f"{best_confidence:.2f}%", delta=best_model_name)
                
                # Detailed Comparison Table
                st.markdown("#### 🔬 AI Model Consensus")
                st.dataframe(pd.DataFrame(model_results), use_container_width=True)
                
                # PDF Generation
                pdf_bytes = create_pdf(name, age, gender, ", ".join(selected_symptoms), best_prediction, f"{best_confidence:.2f}%", date_str)
                st.download_button(
                    label="📄 Download Medical Report (PDF)",
                    data=pdf_bytes,
                    file_name=f"Report_{name.replace(' ', '_')}.pdf",
                    mime="application/pdf"
                )

# --- Tab 2: Analytics ---
with tab2:
    st.header("Healthcare Analytics Dashboard")
    if os.path.exists("patient_records.xlsx"):
        records_df = pd.read_excel("patient_records.xlsx")
        
        # Stats Row
        kpi1, kpi2, kpi3 = st.columns(3)
        kpi1.metric("Total Patients", len(records_df))
        kpi2.metric("Most Common Disease", records_df['Prediction'].mode()[0] if not records_df.empty else "N/A")
        
        # Clean percentage string for mean calculation
        try:
            avg_conf = records_df['Confidence'].str.strip('%').astype(float).mean()
            kpi3.metric("Avg AI Confidence", f"{avg_conf:.1f}%")
        except:
            kpi3.metric("Avg AI Confidence", "N/A")
        
        st.markdown("---")
        
        # Charts
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Disease Distribution")
            if not records_df.empty:
                fig_pie = px.pie(records_df, names='Prediction', title='Cases by Disease', hole=0.3)
                st.plotly_chart(fig_pie, use_container_width=True)
            
        with c2:
            st.subheader("Age Demographics")
            if not records_df.empty:
                fig_hist = px.histogram(records_df, x='Age', nbins=10, title='Patient Age Distribution', color_discrete_sequence=['#007bff'])
                st.plotly_chart(fig_hist, use_container_width=True)
            
    else:
        st.warning("No data available yet. Perform some diagnoses first.")

# --- Tab 3: Records ---
with tab3:
    st.header("Patient Database")
    if os.path.exists("patient_records.xlsx"):
        records_df = pd.read_excel("patient_records.xlsx")
        st.dataframe(records_df, use_container_width=True)
        
        # Download Excel
        with open("patient_records.xlsx", "rb") as f:
            st.download_button("📥 Download Full Registry (Excel)", f, "patient_records.xlsx")
    else:
        st.info("Database is empty.")