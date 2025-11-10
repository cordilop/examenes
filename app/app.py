import streamlit as st
import joblib
import numpy as np

# ==============================
# CARGAR MODELO Y PREPROCESADORES
# ==============================
model = joblib.load("modelo_diabetes.pkl")
scaler = joblib.load("scaler.pkl")
imputer = joblib.load("imputer.pkl")

st.set_page_config(page_title="Predicción de Diabetes", page_icon="🩺")

st.title("🩺 Predicción de Diabetes")
st.write("Introduce los valores del paciente para predecir si es probable que tenga diabetes.")

# ==============================
# ENTRADAS DEL USUARIO
# ==============================
pregnancies = st.number_input("Embarazos", min_value=0, max_value=20, value=0)
glucose = st.number_input("Glucosa (mg/dL)", min_value=0, max_value=300, value=120)
bp = st.number_input("Presión sanguínea (mm Hg)", min_value=0, max_value=200, value=70)
skin = st.number_input("Grosor de piel (mm)", min_value=0, max_value=100, value=20)
insulin = st.number_input("Insulina (µU/mL)", min_value=0, max_value=900, value=80)
bmi = st.number_input("Índice de masa corporal (BMI)", min_value=0.0, max_value=70.0, value=25.0)
dpf = st.number_input("Función del Pedigrí de Diabetes (DPF)", min_value=0.0, max_value=3.0, value=0.5)
age = st.number_input("Edad", min_value=1, max_value=120, value=30)

# Convertir en array 2D
user_data = np.array([[pregnancies, glucose, bp, skin, insulin, bmi, dpf, age]])

# ==============================
# PREPROCESAMIENTO
# ==============================
user_data = imputer.transform(user_data)  # llenar NaN si hay
user_data = scaler.transform(user_data)   # escalar

# ==============================
# BOTÓN PARA PREDECIR
# ==============================
if st.button("🔍 Realizar Predicción"):
    probability = model.predict_proba(user_data)[0][1]  # probabilidad de diabetes
    prediction = model.predict(user_data)[0]

    st.subheader("📊 Resultado del modelo:")
    st.write(f"🔢 Probabilidad de diabetes: **{probability * 100:.2f}%**")

    # 📌 GRÁFICA
    st.progress(probability)  # barra nativa de progreso

    # crear gráfica de barras
    chart_data = {
        "Resultado": ["Riesgo Diabetes", "Sin Riesgo"],
        "Probabilidad": [probability * 100, (1 - probability) * 100]
    }

    st.bar_chart(chart_data, x="Resultado", y="Probabilidad")

    # Menú de resultados
    if probability >= 0.70:
        st.error("🔴 *Alto riesgo de diabetes. Recomendación: realizar estudios clínicos.*")
    elif probability >= 0.40:
        st.warning("🟠 *Riesgo moderado. Sería útil un chequeo preventivo.*")
    else:
        st.success("🟢 *Bajo riesgo. Mantén un estilo de vida saludable.*")

# ==============================
st.markdown("---")
st.markdown("Desarrollado por Jonathan Armando Molinero Perez")

