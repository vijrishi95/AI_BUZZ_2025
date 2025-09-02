from imagine import ImagineClient, ChatMessage
import plotly.express as px
import pandas as pd

# Initialize Imagine SDK client
client = ImagineClient(
    api_key="0c544258-472a-4fe8-855a-4c64d2d61970",  # Replace with your actual API key
    endpoint="https://cloudai.cirrascale.com/apis/v2"  # Replace with your actual endpoint
)

# Define resume and job description
resume_text = """Medha Kalra holds a Master's degree in Computer Science from IIIT Bangalore.
Relevant coursework includes Machine Learning, Software Engineering, and Systems Design.
She has 5 years of experience working on scalable backend systems and leading machine learning projects at a tech company."""

job_description = """We are hiring a Lead Engineer with a Bachelor's or higher degree in Computer Science or Software Engineering.
The role involves designing scalable systems and leading ML-based projects."""

# Education Match Prompt
education_prompt = f"""
You are an expert evaluator. Based on the resume and job description below, rate how well the candidate's education matches the job requirements.

Resume:
{resume_text}

Job Description:
{job_description}

Evaluation Steps:
1. Check if the degree level meets or exceeds the job requirement.
2. Check if the field of study is relevant to the job tasks.
3. Consider any additional certifications or coursework mentioned.

Rate the education match on a scale from 0 to 100.
Respond with only the score as a number.
"""

education_response = client.chat(
    messages=[ChatMessage(role="user", content=education_prompt)],
    model="Llama-3.1-8B"
)
education_score = education_response.first_content.strip()
print(f"\n")
print(f"Resume summary: {resume_text}")
print(f"\n")
print(f"Job Description summary: {job_description}")
print(f"\n")
print(f"Education Match Score: {education_score}")

# Work Experience Match Prompt
experience_prompt = f"""
You are an expert evaluator. Based on the resume and job description below, rate how well the candidate's work experience matches the job requirements.

Resume:
{resume_text}

Job Description:
{job_description}

Evaluation Steps:
1. Check if the candidate has experience in designing scalable systems.
2. Check if the candidate has led machine learning projects.
3. Consider the relevance and duration of the experience.

Rate the work experience match on a scale from 0 to 100.
Respond with only the score as a number.
"""

experience_response = client.chat(
    messages=[ChatMessage(role="user", content=experience_prompt)],
    model="Llama-3.1-8B"
)
experience_score = experience_response.first_content.strip()
print(f"Work Experience Match Score: {experience_score}")

# Plagiarism Detection Prompt
plagiarism_prompt = f"""
You are an expert evaluator. Based on the resume and job description below, evaluate whether the resume appears to copy or closely mimic the job description.

Resume:
{resume_text}

Job Description:
{job_description}

Evaluation Steps:
1. Check for identical or nearly identical phrases and sentences.
2. Assess whether the resume content is overly similar to the job description.
3. Consider whether the resume seems to be tailored or copied from the job description.

Rate the plagiarism likelihood on a scale from 0 to 100.
Respond with only the score as a number.
"""

plagiarism_response = client.chat(
    messages=[ChatMessage(role="user", content=plagiarism_prompt)],
    model="Llama-3.1-8B"
)
plagiarism_score = plagiarism_response.first_content.strip()
print(f"Plagiarism Likelihood Score: {plagiarism_score}")

# Normalize scores to a 0–1 scale
normalized_education = float(education_score) / 100
normalized_experience = float(experience_score) / 100

# Combine scores with equal weighting
overall_score = (normalized_education + normalized_experience) / 2
overall_score = overall_score * 100
print(f"Overall Match Score: {overall_score:.2f}")

# Prepare data for visualization
scores_df = pd.DataFrame({
    'Category': ['Education', 'Work Experience', 'Plagiarism Likelihood', 'Overall Match'],
    'Score': [float(education_score), float(experience_score), float(plagiarism_score), overall_score]
})

# Create bar chart
fig = px.bar(scores_df, x='Category', y='Score', title='Candidate Evaluation Scores',
             labels={'Score': 'Score (0-100)'}, text='Score', range_y=[0, 100])

# Reduce bar thickness
fig.update_traces(width=0.3)

# Show the chart
fig.show()
