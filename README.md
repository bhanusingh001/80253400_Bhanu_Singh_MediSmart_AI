MediSmart AI - Intelligent Healthcare System

Overview

MMediSmart AI is a production-grade healthcare diagnostics platform. It leverages multiple Machine Learning algorithms (Random Forest, SVM, Naive Bayes) to predict diseases based on symptoms. The system features a full-stack capability with patient history tracking, interactive analytics dashboards, and automated medical report generation.

Key Features

🧠 Intelligent Diagnosis

        Multi-Model Engine:
        Real-time comparison between Random Forest, SVM, and KNN.

        Dynamic Learning:
        Uses a statistically valid synthetic dataset generator (mimicking Kaggle distributions) for robust training.

        Smart Selection:
        Automatically identifies and logs the result from the model with the highest confidence score.

📊 Analytics Dashboard

        Interactive Charts:
        Powered by Plotly, visualizing disease outbreaks, patient demographics, and model confidence trends.

        Live KPIs:
        Real-time tracking of total patients and common diagnoses.

📝 Reporting & Management

        PDF Report Generation:
        Auto-generates downloadable, professional medical reports for patients.

        Excel Database:
        Persistently logs all patient interactions for record-keeping.

        Searchable UI:
        Advanced dropdowns and tabs for a seamless user experience.

Tech Stack

        Frontend: Streamlit (Custom CSS, Tabbed Layout)

        ML Backend: Scikit-Learn

        Visualization: Plotly Express

        Reporting: FPDF (PDF Generation)

        Data: Pandas, OpenPyXL

How to Run

opening the existing created virtual env named env1

              env1\Scripts\activate

Install Dependencies:

           pip install -r requirements.txt

Run the Application:

           streamlit run app.py

Workflow:

       Diagnosis Tab:
       Enter patient info and symptoms -> Click "Run AI Diagnosis" -> Download PDF.

       Result:
       View the primary diagnosis and a comparison table of all 4 models.

       Analytics Tab:
       View charts on disease trends (requires at least one saved record).

       Records Tab:
       View and download the raw Excel database.

Directory Structure

          app.py: Main application core.

          requirements.txt: Project dependencies.

          patient_records.xlsx: Automatically created database (after first use).
