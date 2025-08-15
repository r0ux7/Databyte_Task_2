import streamlit as st
import joblib
import numpy as np
import pandas as pd
import gensim
import xgboost as xgb
from text import preprocessed_text, avg_vector

def preprocess(jobs_df ,age, gender, race, ethnicity, resume_text, job_role):
    job_description = jobs_df[jobs_df["Job Roles"] == job_role]["Job Description"].iloc[0]
    input_df = pd.DataFrame([{
    "Age": age,
    "Gender": gender,
    "Race": race,
    "Ethnicity": ethnicity,
    "Resume": resume_text,
    "Job Roles": job_role,
    "Job Description": job_description
    }])
    input_df['Resume Processed']=input_df.Resume.apply(preprocessed_text)
    input_df['Role Processed']=input_df['Job Roles'].apply(preprocessed_text)
    input_df['Description Processed']=input_df['Job Description'].apply(preprocessed_text)
    word2vec_model = gensim.models.Word2Vec.load("/Users/kevinkomban/Documents/Databyte Inductions/preprocess_model")
    input_df['Resume Vector']=input_df['Resume Processed'].apply(lambda x: avg_vector(x, word2vec_model))
    input_df['Role Vector']=input_df['Role Processed'].apply(lambda x: avg_vector(x, word2vec_model))
    input_df['Description Vector']=input_df['Description Processed'].apply(lambda x: avg_vector(x, word2vec_model))
    data=pd.get_dummies(data=input_df, columns=['Gender','Race','Ethnicity'])
    X = data.drop(['Resume', 'Job Roles', 'Job Description', 'Resume Processed', 'Role Processed', 'Description Processed'], axis=1)
    vector_columns=['Resume Vector','Role Vector','Description Vector']
    flattened_vector_dfs = []
    for col in vector_columns:
        vec_df = pd.DataFrame(X[col].tolist())
        vec_df.columns = [f'{col}_{i}' for i in range(vec_df.shape[1])]
        flattened_vector_dfs.append(vec_df)
    X = X.drop(columns=vector_columns)
    X = pd.concat([X] + flattened_vector_dfs, axis=1)
    train_df=pd.read_csv('/Users/kevinkomban/Documents/Databyte Inductions/processed_features.csv')
    feature_columns = train_df.columns
    X = X.reindex(columns=feature_columns, fill_value=0)
    return X

jobs_df=pd.read_csv('/Users/kevinkomban/Documents/Databyte Inductions/job_applicant_dataset.csv')
role_options=jobs_df['Job Roles'].drop_duplicates().values.tolist()
race_options=jobs_df['Race'].drop_duplicates().values.tolist()
gender_options=jobs_df.Gender.drop_duplicates().values.tolist()
ethnicity_options=jobs_df.Ethnicity.drop_duplicates().values.tolist()
age = st.number_input("Age", min_value=18, max_value=100)
gender = st.selectbox("Gender",gender_options)
race = st.selectbox("Race",race_options)
ethnicity = st.selectbox("Ethnicity",ethnicity_options)
resume_text = st.text_area("Enter Your Resume Here")
xgb_model = xgb.Booster()
xgb_model.load_model("/Users/kevinkomban/Documents/Databyte Inductions/xgb_model.json")
if st.button("Predict"):
    recommendations = []
    all_job_roles = jobs_df['Job Roles'].drop_duplicates().tolist()
    for job_role in all_job_roles:
        features = preprocess(jobs_df, age, gender, race, ethnicity, resume_text, job_role)
        prediction = xgb_model.predict(xgb.DMatrix(features))[0]
        recommendations.append({"Job Role": job_role, "Match Score": prediction})
    recommendations.sort(key=lambda x: x["Match Score"], reverse=True)
    if recommendations:
        top_n=5
        for item in recommendations[:top_n]:
            score_percentage = f"{item['Match Score'] * 100}%"
            st.write(f"**{item['Job Role']}** (Match Score: {score_percentage})")
    else:
        st.info("No job recommendations could be generated. Please try again with a different resume.")