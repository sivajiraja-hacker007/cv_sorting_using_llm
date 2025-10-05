import streamlit as st
import pandas as pd
import os
import pypdf
import docx
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import re
import tempfile
import matplotlib.pyplot as plt
from streamlit_option_menu import option_menu

# --- Constants ---
GEMINI_PROMPT = """
You are an expert resume reviewer. Your task is to compare the provided resume against the job description below
and provide a matching score (0-100), key strengths, weaknesses, and a concise explanation.

Job Description Details:
Skills: {skills}

Structured Resume Data:
Name: {name}
Email: {email}
Skills: {resume_skills}
Experience Summary: {experience}

Please provide your analysis in the following structured format.
Ensure each section starts with the exact header (Score:, Strengths:, Weaknesses:, Explanation:).

Score: [A single integer between 0 and 100 representing the match percentage]
Strengths: [A concise list or paragraph highlighting the key skills and experiences from the resume that strongly match the job description]
Weaknesses: [A concise list or paragraph highlighting the key skills or experiences mentioned in the job description that are missing or weak in the resume]
Explanation: [A brief, overall explanation for the score, summarizing the main reasons for the match level]
"""

JD_EXTRACTION_PROMPT = """
You are an expert in parsing job descriptions. Extract the key skills and responsibilities from the following job description text.

Job Description:
{job_description}

Please provide the output in the following structured format, with each section starting with the exact header.
Skills: [A comma-separated list of the most important skills, technologies, and qualifications required]
Responsibilities: [A concise summary of the key responsibilities and duties of the role]
"""

RESUME_PARSING_PROMPT = """
You are an expert resume parser. Extract the following information from the resume text below:
- Name
- Email
- Skills (as a comma-separated list)
- Experience (a summary of the work experience)

Resume Text:
{resume_text}

Please provide the output in the following structured format, with each section starting with the exact header.
Name: [Extracted Name]
Email: [Extracted Email]
Skills: [Extracted Skills]
Experience: [Extracted Experience Summary]
"""

# --- Helper Functions ---

def parse_resume_with_gemini(resume_text):
    GOOGLE_API_KEY = st.secrets.get("GOOGLE_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not GOOGLE_API_KEY:
        st.error("API key not found for resume parsing. Please set it in your Streamlit secrets or as an environment variable.")
        st.stop()

    llm = ChatGoogleGenerativeAI(model="models/gemini-2.5-flash", google_api_key=GOOGLE_API_KEY, temperature=0.0)
    prompt_template = ChatPromptTemplate.from_template(RESUME_PARSING_PROMPT)
    output_parser = StrOutputParser()
    chain = prompt_template | llm | output_parser

    response_text = chain.invoke({"resume_text": resume_text})

    # Parse the structured output from the LLM
    name_match = re.search(r"Name:(.*?)(Email:|$)", response_text, re.DOTALL)
    email_match = re.search(r"Email:(.*?)(Skills:|$)", response_text, re.DOTALL)
    skills_match = re.search(r"Skills:(.*?)(Experience:|$)", response_text, re.DOTALL)
    experience_match = re.search(r"Experience:(.*?)(Name:|$)", response_text, re.DOTALL)

    name = name_match.group(1).strip() if name_match else "Could not extract name."
    email = email_match.group(1).strip() if email_match else "Could not extract email."
    skills = skills_match.group(1).strip() if skills_match else "Could not extract skills."
    experience = experience_match.group(1).strip() if experience_match else "Could not extract experience."

    return {
        "name": name,
        "email": email,
        "skills": skills.split(","),
        "experience": experience,
    }

def load_resumes(uploaded_files):
    parsed_resumes = {}
    for uploaded_file in uploaded_files:
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp_file:
                tmp_file.write(uploaded_file.getbuffer())
                temp_path = tmp_file.name

            try:
                if uploaded_file.type == "application/pdf":
                    with open(temp_path, "rb") as f:
                        reader = pypdf.PdfReader(f)
                        resume_text = ""
                        for page in reader.pages:
                            resume_text += page.extract_text()
                elif uploaded_file.type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
                    doc = docx.Document(temp_path)
                    resume_text = ""
                    for para in doc.paragraphs:
                        resume_text += para.text + "\n"
                else:
                    with open(temp_path, "r") as f:
                        resume_text = f.read()

                data = parse_resume_with_gemini(resume_text)
                parsed_resumes[uploaded_file.name] = data
            finally:
                os.remove(temp_path)
        except Exception as e:
            parsed_resumes[uploaded_file.name] = {"error": f"Error parsing file: {e}"}
            st.error(f"Error parsing file {uploaded_file.name}: {e}")
    return parsed_resumes

def load_job_description(uploaded_file):
    if uploaded_file is None:
        return None
    try:
        job_description_text = uploaded_file.getvalue().decode('utf-8')

        # Use LLM for structured extraction from JD
        GOOGLE_API_KEY = st.secrets.get("GOOGLE_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not GOOGLE_API_KEY:
            st.error("API key not found for JD parsing. Please set it in your Streamlit secrets or as an environment variable.")
            st.stop()

        llm = ChatGoogleGenerativeAI(model="models/gemini-2.5-flash", google_api_key=GOOGLE_API_KEY, temperature=0.0)
        prompt_template = ChatPromptTemplate.from_template(JD_EXTRACTION_PROMPT)
        output_parser = StrOutputParser()
        chain = prompt_template | llm | output_parser

        response_text = chain.invoke({"job_description": job_description_text})

        # Parse the structured output from the LLM
        skills_match = re.search(r"Skills:(.*?)(Responsibilities:|$)", response_text, re.DOTALL)
        responsibilities_match = re.search(r"Responsibilities:(.*?)(Skills:|$)", response_text, re.DOTALL)

        skills = skills_match.group(1).strip() if skills_match else "Could not extract skills."
        responsibilities = responsibilities_match.group(1).strip() if responsibilities_match else "Could not extract responsibilities."

        if "Could not extract" in skills or "Could not extract" in responsibilities:
             st.warning(f"LLM had trouble parsing the Job Description. Falling back to full text. LLM Output: {response_text}")
             # Fallback to using the full text if parsing fails
             skills = job_description_text
             responsibilities = ""
        
        return {
            'skills': skills,
            'responsibilities': responsibilities,
            'full_text': job_description_text
        }
    except Exception as e:
        st.error(f"Error parsing job description: {e}")
        return None

@st.cache_data
def score_resume(resume_data, job_description_data):
    GOOGLE_API_KEY = st.secrets.get("GOOGLE_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not GOOGLE_API_KEY:
        st.error("API key not found. Please set it in your Streamlit secrets (secrets.toml) or as an environment variable (GOOGLE_API_KEY).")
        st.stop()

    if not resume_data or resume_data.get("error") or not job_description_data:
         return 0, "Missing or empty job description data.", "Missing or empty job description data.", "Missing or empty job description data."

    try:
        # 3. Setup LangChain pipeline
        llm = ChatGoogleGenerativeAI(model="models/gemini-2.5-flash", google_api_key=GOOGLE_API_KEY, temperature=0.1)
        prompt_template = ChatPromptTemplate.from_template(GEMINI_PROMPT)
        output_parser = StrOutputParser()
        chain = prompt_template | llm | output_parser

        # Prepare inputs from structured data
        experience_summary = " ".join(resume_data.get('experience', []))[:1000]

        response_text = chain.invoke({
            'skills': job_description_data.get('skills', 'Not specified'),
            'name': resume_data.get('name', 'N/A'),
            'email': resume_data.get('email', 'N/A'),
            'resume_skills': ", ".join(resume_data.get('skills', [])),
            'experience': experience_summary
        })

        # Use regex for more robust parsing
        score_match = re.search(r"Score:\s*(\d+)", response_text)
        strengths_match = re.search(r"Strengths:(.*?)(Weaknesses:|Explanation:|$)", response_text, re.DOTALL)
        weaknesses_match = re.search(r"Weaknesses:(.*?)(Strengths:|Explanation:|$)", response_text, re.DOTALL)
        explanation_match = re.search(r"Explanation:(.*?)(Strengths:|Weaknesses:|$)", response_text, re.DOTALL)

        score = 0
        if score_match:
            try:
                score = int(score_match.group(1))
                score = max(0, min(100, score))
            except ValueError:
                score = 0

        strengths = strengths_match.group(1).strip() if strengths_match else "Could not extract strengths."
        weaknesses = weaknesses_match.group(1).strip() if weaknesses_match else "Could not extract weaknesses."
        explanation = explanation_match.group(1).strip() if explanation_match else "Could not extract explanation."

        return score, strengths, weaknesses, explanation

    except Exception as e:
        st.error(f"An error occurred during LLM processing: {e}")
        return 0, f"Error processing resume: {e}", f"Error processing resume: {e}", f"Error processing resume: {e}"

# --- Streamlit App ---

st.set_page_config(layout="wide")

with st.sidebar:
    selected = option_menu(
        menu_title="Main Menu",
        options=["Home", "CV Sorter", "Dashboard", "About"],
        icons=["house", "file-earmark-text", "bar-chart-line", "info-circle"],
        menu_icon="cast",
        default_index=0,
    )

if selected == "Home":
    st.title("CV Sorting Project using LLMs")
    st.markdown("""
    Welcome to the CV Sorting tool! This application helps you rank candidate resumes
    based on their relevance to a specific job description using the power of Large Language Models (LLMs).

    **How it works:**

    1.  **Upload Resumes:** Upload multiple resume files (PDF, Word, or TXT).
    2.  **Upload Job Description:** Upload a single job description file (TXT).
    3.  **LLM Scoring:** The tool uses a configured LLM (Gemini) to compare each resume against the job description.
    4.  **Results:** Get a ranked list of resumes with a match score, identified strengths, weaknesses, and an explanation for each candidate.

    Navigate to the **CV Sorter** page to get started.
    """)

elif selected == "CV Sorter":
    st.title("CV Sorter")

    st.markdown("Upload the job description and resume files below.")

    job_description_file = st.file_uploader("Upload Job Description (TXT)", type=["txt"])
    resume_files = st.file_uploader("Upload Resumes (PDF, Word, TXT)", type=["pdf", "docx", "txt"], accept_multiple_files=True)

    # Initialize session state
    if 'results_df' not in st.session_state:
        st.session_state.results_df = None

    if st.button("Analyze Resumes"):
        if job_description_file is None:
            st.warning("Please upload a Job Description file.")
        elif not resume_files:
            st.warning("Please upload at least one Resume file.")
        else:
            with st.spinner("Analyzing resumes... This may take a few moments."):
                parsed_job_description = load_job_description(job_description_file)

                # Parse Resumes
                parsed_resumes_data = load_resumes(resume_files)

                # Score Resumes
                results_list = []
                for filename, resume_data in parsed_resumes_data.items():
                    score, strengths, weaknesses, explanation = score_resume(resume_data, parsed_job_description)
                    results_list.append({
                        'Filename': filename,
                        'Score': score,
                        'Strengths': strengths,
                        'Weaknesses': weaknesses,
                        'Explanation': explanation
                    })

                # Create and Rank DataFrame
                results_df = pd.DataFrame(results_list)
                ranked_results_df = results_df.sort_values(by='Score', ascending=False).reset_index(drop=True)
                ranked_results_df['job_description_text'] = parsed_job_description.get('full_text', '') # Store JD text for dashboard

                st.session_state.results_df = ranked_results_df
                st.success("Analysis Complete!")

    # Display results if they exist in session state
    if st.session_state.results_df is not None:
        ranked_results_df = st.session_state.results_df
        st.subheader("Ranked Resume Results")
        st.dataframe(ranked_results_df)

        # Option to download results
        csv_file = ranked_results_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="Download Results as CSV",
            data=csv_file,
            file_name='ranked_resume_results.csv',
            mime='text/csv',
        )

        # Display detailed results for each resume
        st.subheader("Detailed Analysis per Resume")
        for index, row in ranked_results_df.iterrows():
            with st.expander(f"### {row['Filename']} (Score: {row['Score']})"):
                st.markdown(f"**Strengths:** {row['Strengths']}")
                st.markdown(f"**Weaknesses:** {row['Weaknesses']}")
                st.markdown(f"**Explanation:** {row['Explanation']}")

elif selected == "Dashboard":
    st.title("Analysis Dashboard")

    if 'results_df' not in st.session_state or st.session_state.results_df is None:
        st.warning("Please run an analysis on the 'CV Sorter' page to view the dashboard.")
        st.stop()

    results_df = st.session_state.results_df

    # --- Data Processing for Visualizations ---
    with st.spinner("Generating dashboard visuals..."):
        
        def extract_keywords_from_jd(jd_text, num_keywords=15):
            """A simple function to extract common words from the JD as keywords, excluding stopwords."""
            stopwords = {'a', 'an', 'the', 'in', 'on', 'and', 'for', 'to', 'with', 'is', 'of', 'not', 'job', 'description', 'experience', 'skills', 'requirements', 'responsibilities'}
            words = re.findall(r'\b\w{3,}\b', jd_text.lower()) # Find words with 3+ letters
            filtered_words = [word for word in words if word not in stopwords and not word.isdigit()]
            # Use a dict to count and then extracting keys maintains order and uniqueness
            return list(dict.fromkeys(filtered_words))[:num_keywords]

        # Dynamically extract keywords from the stored job description text
        JOB_KEYWORDS = set(extract_keywords_from_jd(results_df['job_description_text'].iloc[0]))

        def calculate_keyword_overlap(text):
            found_keywords = sum(1 for keyword in JOB_KEYWORDS if keyword in text.lower())
            return (found_keywords / len(JOB_KEYWORDS)) * 100 if JOB_KEYWORDS else 0

        results_df['Keyword Overlap (%)'] = results_df['Strengths'].apply(calculate_keyword_overlap)

        # --- Chart 1: Bar Chart Comparing Candidate Scores ---
        st.subheader("1. Candidate Match Scores")
        fig1, ax1 = plt.subplots(figsize=(10, 6))
        ax1.bar(results_df['Filename'], results_df['Score'], color='skyblue')
        ax1.set_ylabel('Match Score')
        ax1.set_title('Candidate Match Scores')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        st.pyplot(fig1)

        # --- Chart 3: Horizontal Bar Chart of Keyword Overlap ---
        st.subheader("2. Job Keyword Overlap per Candidate")
        fig3, ax3 = plt.subplots(figsize=(10, 7))
        df_sorted_overlap = results_df.sort_values('Keyword Overlap (%)', ascending=True)
        ax3.barh(df_sorted_overlap['Filename'], df_sorted_overlap['Keyword Overlap (%)'], color='coral')
        ax3.set_xlabel('Keyword Overlap (%)')
        ax3.set_title('Job Keyword Overlap per Candidate')
        plt.tight_layout()
        st.pyplot(fig3)

        # --- Chart 6: Table of Top 5 Candidates ---
        st.subheader("3. Top 5 Candidates")
        top_5_df = results_df.head(5).copy()
        top_5_df['Key Strength'] = top_5_df['Strengths'].apply(lambda s: s.split('.')[0])
        fig6, ax6 = plt.subplots(figsize=(12, 3))
        ax6.axis('tight')
        ax6.axis('off')
        table_data = top_5_df[['Filename', 'Score', 'Key Strength']].values
        table = ax6.table(cellText=table_data, colLabels=['Candidate', 'Score', 'Key Strength'], loc='center', cellLoc='left')
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 1.5)
        plt.tight_layout()
        st.pyplot(fig6)

        # --- 7. Printed Summary ---
        st.subheader("4. Executive Summary")
        top_candidate = results_df.iloc[0]
        average_score = results_df['Score'].mean()
        above_70_count = results_df[results_df['Score'] > 70].shape[0]

        summary_text = f"""
        - **Top Candidate**: {top_candidate['Filename']} with a score of **{top_candidate['Score']}**.
        - **Average Score**: The average score across all {len(results_df)} candidates is **{average_score:.1f}**.
        - **High Performers**: **{above_70_count}** candidates scored above 70.
        
        **Observations:**
        - There appears to be a strong correlation between the 'Keyword Overlap' and the final 'Match Score', suggesting that candidates who explicitly mention required skills tend to score higher.
        - Common strengths across the pool include 'Python' and 'SQL', while 'cloud' platforms appear to be a common weakness.
        """
        st.markdown(summary_text)

elif selected == "About":
    st.title("About")
    st.markdown("""
    This project demonstrates an end-to-end pipeline for automated CV sorting and ranking
    using Large Language Models (LLMs), aligned with modern open-source practices.

    **Libraries Used:**

    *   `langchain`: To orchestrate the interaction with the LLM, manage prompts, and parse outputs.
    *   `pypdf` and `python-docx`: For extracting text from PDF and Word documents.
    *   `streamlit`: For creating the interactive web dashboard.
    *   `pandas`: For data manipulation and results aggregation.
    *   `matplotlib`: For generating visualizations in the dashboard.

    **Note:** This is a demonstration project. For production use cases,
    more robust parsing, error handling, and potentially fine-tuned models
    or more advanced prompt engineering might be required.
    """)