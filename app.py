import pandas as pd
import streamlit as st
import joblib


model=joblib.load('knn_model.pkl')
                  



df=pd.read_csv(r'heart csv.csv')
st.title('Heart Disease Prediction')
st.subheader("A Machine learning model for prediction Heart disease")


# Taking all inputs from users
# ['Age', 'Sex', 'ChestPainType', 'RestingBP', 'Cholesterol', 'FastingBS',
#'RestingECG', 'MaxHR', 'ExerciseAngina', 'Oldpeak', 'ST_Slope'


age=st.number_input(label='Enter Age',min_value=20,max_value=90)
gender=st.selectbox(label="Gender",options=[0,1])
cpt=st.selectbox(label="Chest Pain Type",options=[0,1,2,3])
rb=st.number_input(label='Resting BP',max_value=200,min_value=50)
ch=st.number_input(label='Cholestral',max_value=200,min_value=50)
fbs=st.selectbox(label='Fasting Blood sugar',options=[0,1])
recg=st.selectbox(label='Resting ECG',options=[0,1,2])
mhr=st.number_input(label='Maximum Heart Rate',max_value=200,min_value=50)
ea=st.selectbox(label='Excersise Angina',options=[0,1,2])
op=st.number_input(label='Old Peak',max_value=5.0,min_value=0.0)
sl=st.selectbox(label='Slope',options=[0,1])


if st.button(label='Predict'):
    response=model.predict([[age,gender,cpt,rb,ch,fbs,recg,mhr,ea,op,sl]])
    if response[0]==0:
        st.success("No Chanses For Diseases")
    else:
        st.error("Risk Of Getting Diseases")

