import streamlit as st
import pandas as pd 
from train import FraudDetector

#loading html 
def load_css(file_name):
    with open(file_name) as f:
        st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)

load_css("style.css")

f = st.file_uploader(
    "Upload file", 
    type =['csv'], 
    accept_multiple_files = False,
)

if f is not None: 
    #reading file 
    df =pd.read_csv(f)

    st.subheader("Input File")
    st.dataframe(df.head(5))

    detector = FraudDetector("best_pipe.joblib", "metadata.json")
    df_result = detector.predict(df)
    
    st.subheader("Output DataFrame")

    st.dataframe(df_result)
    
    

    st.success("Output Got Successfully")
else: 
    st.info("Upload csv file to view result")