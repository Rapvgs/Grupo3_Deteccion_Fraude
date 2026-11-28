"""
Frontend Streamlit para consultar la API de detección de fraude.
Ejecutar con: streamlit run app.py
"""
import requests
import streamlit as st


API_URL = "http://127.0.0.1:8000/predict"

st.set_page_config(
    page_title="Detector de transacciones sospechosas",
    page_icon="🔎",
    layout="centered"
)

st.title("🔎 Detección de transacciones financieras sospechosas")
st.write(
    "Ingresa las características de una transacción. "
    "El sistema enviará los datos a la API para clasificarlos."
)

with st.form("formulario_transaccion"):
    st.subheader("Datos numéricos")

    col1, col2 = st.columns(2)
    with col1:
        monto_usd = st.number_input(
            "Monto (USD)", min_value=0.0, value=100.0, step=1.0
        )
        hora_transaccion = st.slider(
            "Hora de transacción", min_value=0, max_value=23, value=12
        )
        antiguedad_cuenta_dias = st.number_input(
            "Antigüedad de cuenta (días)", min_value=0, value=365, step=1
        )

    with col2:
        transacciones_ultimas_24h = st.number_input(
            "Transacciones en las últimas 24 horas",
            min_value=0, value=2, step=1
        )
        distancia_ultima_tx_km = st.number_input(
            "Distancia desde la última transacción (km)",
            min_value=0.0, value=5.0, step=0.5
        )

    st.subheader("Datos categóricos")

    # Opciones obtenidas de los valores presentes en DataSet3.xlsx.
    col3, col4 = st.columns(2)
    with col3:
        canal = st.selectbox("Canal", ["ATM", "App", "POS", "Web"])
        ubicacion = st.selectbox(
            "Ubicación", ["Nacional", "Regional", "Internacional"]
        )
        dispositivo = st.selectbox("Dispositivo", ["Habitual", "Nuevo"])

    with col4:
        categoria_comercio = st.selectbox(
            "Categoría del comercio", ["Confiable", "Nuevo", "Alto_Riesgo"]
        )
        intento_fallido_previo = st.selectbox(
            "¿Hubo intento fallido previo?", ["No", "Si"]
        )

    enviar = st.form_submit_button(
        "Analizar Transacción",
        type="primary",
        use_container_width=True
    )


if enviar:
    datos = {
        "monto_usd": monto_usd,
        "hora_transaccion": hora_transaccion,
        "canal": canal,
        "ubicacion": ubicacion,
        "antiguedad_cuenta_dias": antiguedad_cuenta_dias,
        "transacciones_ultimas_24h": transacciones_ultimas_24h,
        "distancia_ultima_tx_km": distancia_ultima_tx_km,
        "dispositivo": dispositivo,
        "categoria_comercio": categoria_comercio,
        "intento_fallido_previo": intento_fallido_previo
    }

    try:
        with st.spinner("Analizando transacción..."):
            respuesta = requests.post(API_URL, json=datos, timeout=30)

        if respuesta.status_code == 200:
            resultado = respuesta.json()
            probabilidad = resultado["probabilidad_sospechosa"] * 100

            st.divider()
            st.subheader("Resultado del análisis")

            if resultado["prediccion"] == "SOSPECHOSA":
                st.error("⚠️ ALERTA: TRANSACCIÓN SOSPECHOSA")
            else:
                st.success("✅ TRANSACCIÓN CLASIFICADA COMO NORMAL")

            st.metric(
                "Probabilidad estimada de ser sospechosa",
                f"{probabilidad:.2f}%"
            )
            st.caption(
                "La probabilidad corresponde a la clase sospechosa (clase 1). "
                "Es una estimación del modelo, no una confirmación definitiva de fraude."
            )
        else:
            st.error(f"La API respondió con error {respuesta.status_code}: {respuesta.text}")

    except requests.exceptions.ConnectionError:
        st.error(
            "No se pudo conectar con FastAPI. Verifica que api.py esté ejecutándose "
            "en http://127.0.0.1:8000."
        )
    except requests.exceptions.Timeout:
        st.error("La API tardó demasiado en responder. Intenta nuevamente.")
    except requests.exceptions.RequestException as error:
        st.error(f"Error de comunicación con la API: {error}")
