# Grupo 3 - Detección de Transacciones Financieras Sospechosas

## Descripción del proyecto

Sistema de detección de transacciones financieras sospechosas mediante técnicas de Machine Learning.

El proyecto utiliza algoritmos de clasificación supervisada para identificar transacciones normales y potencialmente sospechosas.

## Objetivo

Desarrollar un sistema inteligente que permita analizar transacciones financieras y estimar la probabilidad de que una transacción sea sospechosa.

## Tecnologías utilizadas

- Python
- Pandas
- Scikit-learn
- Imbalanced-learn
- SMOTENC
- FastAPI
- Streamlit
- Joblib

## Algoritmos implementados

1. Logistic Regression
2. Random Forest
3. Support Vector Machine (SVM)

## Tratamiento del desbalance

Se comparan dos escenarios:

- Baseline: entrenamiento sin sobremuestreo.
- SMOTENC: sobremuestreo de la clase minoritaria respetando las variables categóricas.

## Métricas de evaluación

- Accuracy
- Precision
- Recall
- F1-Score
- PR-AUC

## Arquitectura del sistema

El proyecto está dividido en tres componentes:

1. `train_model.py`: análisis exploratorio, preprocesamiento, entrenamiento y evaluación.
2. `api.py`: backend desarrollado con FastAPI para realizar predicciones.
3. `app.py`: interfaz gráfica desarrollada con Streamlit.

## Instalación

Clonar el repositorio:

```bash
git clone https://github.com/TU_USUARIO/Grupo3_Deteccion_Fraude.git
```

Entrar al directorio:

```bash
cd Grupo3_Deteccion_Fraude
```

Crear entorno virtual:

```bash
python -m venv venv
```

Activar en Windows:

```powershell
.\venv\Scripts\activate
```

Instalar dependencias:

```bash
pip install -r requirements.txt
```

## Ejecución

### 1. Entrenar los modelos

```bash
python train_model.py
```

### 2. Iniciar la API

```bash
uvicorn api:app --reload
```

Documentación de la API:

```text
http://127.0.0.1:8000/docs
```

### 3. Iniciar la interfaz gráfica

```bash
streamlit run app.py
```

## Variable objetivo

`transaccion_sospechosa`

- 0: Transacción normal.
- 1: Transacción sospechosa.

## Integrantes

Grupo 3

## Proyecto académico

Detección de transacciones financieras sospechosas mediante Machine Learning.