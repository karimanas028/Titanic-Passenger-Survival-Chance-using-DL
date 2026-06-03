import streamlit as st
import pandas as pd
from tensorflow.keras.models import load_model
import pickle

st.title("Paassenger Survival Chance in Titanic Journey")

pclass=st.slider('Enter the class of the passenger', 1, 3)
sex= st.selectbox('Enter the Passenger Gender', ['male', 'female'])
sibsp= st.slider('Enter the number of siblings/spouses aboard', 0, 8)
parch= st.slider('Enter the number of parents/children aboard', 0, 6)
fare = st.number_input('Enter the fare paid by the passenger')
embarked= st.selectbox('Enter the port of embarkation', ['Cherbourg', 'Queenstown', 'Southampton'])

data=pd.DataFrame([{'Pclass': pclass,'Sex': sex,'SibSp': sibsp,'Parch': parch,'Fare': fare,'Embarked': embarked}])

if st.button('Data'):
    st.write(data)

model= load_model('model.h5')

with open('label_encoder.pkl', 'rb') as f:
    label_encoder= pickle.load(f)

with open('scaler.pkl', 'rb') as f:
    scaler= pickle.load(f)

with open('onehot_encoder.pkl', 'rb') as f:
    onehot_encoder= pickle.load(f)

data['Sex']= label_encoder.transform(data['Sex'])
embarked= onehot_encoder.transform(data[['Embarked']])

embarked=pd.DataFrame(embarked, columns=onehot_encoder.get_feature_names_out(['Embarked']))

data=pd.concat([data.drop(columns=['Embarked']), embarked], axis=1)

data[['Pclass', 'SibSp', 'Parch', 'Fare']]= scaler.transform(data[['Pclass', 'SibSp', 'Parch', 'Fare']])

y=model.predict(data)

y=y[0][0]

def chance(y):
    if y> 0.5:
        return "The passenger will survive the journey."
    else:
        return "The passenger won't survive the journey."

if st.button('Predict'):
    st.write(f"The survival chance of the passenger is: {y}")
    st.write(chance(y))