# CV Sorting and Ranking using Large Language Models

This project is a capstone project for the HAAI___Cohort_1, demonstrating an end-to-end pipeline for automated CV sorting and ranking using the Google Gemini Large Language Model.

## Features

- **Interactive Web Interface:** Built with Streamlit to provide a user-friendly experience for uploading resumes and job descriptions.
- **LLM-Powered Parsing:** Uses the Gemini API to parse resumes (PDF, DOCX, TXT) and job descriptions, extracting structured data like skills, experience, and responsibilities.
- **Intelligent Scoring:** Leverages the Gemini API to perform a semantic comparison between the parsed resume and job description, generating a match score, strengths, weaknesses, and a qualitative explanation.
- **Interactive Dashboard:** Displays the ranked list of candidates and provides visualizations for easy analysis.

## Pipeline Architecture

The application follows a simple, yet powerful, pipeline:

1.  **File Upload:** The user uploads a job description and multiple resumes through the Streamlit UI.
2.  **Text Extraction:** The application extracts raw text from the uploaded files using `pypdf` for PDFs and `python-docx` for Word documents.
3.  **LLM-Powered Parsing:** The extracted text is sent to the Gemini API with a specific prompt to parse the content into a structured format.
4.  **LLM-Powered Scoring:** The structured data from the resume and job description are then sent to the Gemini API with another prompt to generate a score and qualitative feedback.
5.  **Ranking and Display:** The results are ranked by score and displayed in an interactive dashboard.

## Installation

1.  **Clone the repository:**
    ```bash
    git clone <your-repo-url>
    cd <your-repo-name>
    ```

2.  **Install the required Python packages:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Set up your API keys:**
    - Create a file named `.streamlit/secrets.toml`.
    - Add your Google API key to this file as follows:
      ```toml
      GOOGLE_API_KEY = "your-google-api-key"
      ```

## Usage

1.  **Run the Streamlit application:**
    ```bash
    streamlit run app.py
    ```

2.  **Open your web browser** to the URL provided by Streamlit.

3.  **Upload a job description** and one or more resumes.

4.  **Click "Analyze Resumes"** to start the process.

## Deployment with Docker

This project includes a `Dockerfile` to make it easily reproducible and deployable.

1.  **Build the Docker image:**
    ```bash
    docker build -t cv-sorter .
    ```

2.  **Run the Docker container:**
    ```bash
    docker run -p 8501:8501 -e GOOGLE_API_KEY="your-google-api-key" cv-sorter
    ```
    - Replace `"your-google-api-key"` with your actual Google API key.

3.  **Open your web browser** to `http://localhost:8501`.

## Custom Prompts

This project uses custom prompts to interact with the Gemini API. The prompts are defined in `app.py` and are used for three main tasks:

- **Job Description Parsing (`JD_EXTRACTION_PROMPT`):** Extracts key skills and responsibilities from the job description.
- **Resume Parsing (`RESUME_PARSING_PROMPT`):** Extracts the candidate's name, email, skills, and experience from the resume text.
- **Scoring and Analysis (`GEMINI_PROMPT`):** Compares the structured resume and job description data to generate a score and qualitative feedback.

## Troubleshooting

- **Dependency Issues with `pyresparser`:** The initial version of this project used `pyresparser`, but it was replaced due to significant compatibility issues with modern Python versions. The current implementation uses a custom Gemini-based parser, which is more robust and consistent.