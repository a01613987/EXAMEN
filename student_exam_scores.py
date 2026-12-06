import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

st.title('Predicción de la calificación del examen')
st.image('imagenexam.jpg')
st.write('Esta aplicación predice la calificación de un alumno según sus horas de estudio, horas de sueño, asistencia y calificación del examen previo.')

st.header('Datos de entrada')


def user_input_features():
  # Entrada
  Estudio = st.number_input('Horas de estudio:', min_value=0.0, max_value=24.0, value=0.0, step=0.5)
  Sueno = st.number_input('Horas de sueño:', min_value=0.0, max_value=24.0, value=0.0, step=0.5)
  Asistencia = st.number_input('Porcentaje de asistencia:', min_value=50.0, max_value=100.0, value=90.0, step=1.0)
  Previo = st.number_input('Calificación del examen previo:', min_value=40, max_value=100, value=75, step=1)

  user_input_data = {'hours_studied': Estudio,
                     'sleep_hours': Sueno,
                     'attendance_percent': Asistencia,
                     'previous_scores': Previo,
                     }

  features = pd.DataFrame(user_input_data, index=[0])

  return features

df = user_input_features()

# Cargar datos y entrenar el modelo
datos = pd.read_csv('student_exam_scores.csv')
X = datos.drop(columns=['student_id', 'exam_score'])
y = datos['exam_score']

LR = LinearRegression()
LR.fit(X, y)

b1 = LR.coef_
b0 = LR.intercept_
prediccion = b0 + b1[0]*df['hours_studied'] + b1[1]*df['sleep_hours'] + b1[2]*df['attendance_percent'] + b1[3]*df['previous_scores']

st.subheader('Cálculo de la calificación')
st.write('La calificación del alumno es ', round(prediccion[0], 1))
