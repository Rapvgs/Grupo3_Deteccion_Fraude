"""
GRUPO 3 - Detección de transacciones financieras sospechosas
Entrenamiento y comparación de modelos:
- Logistic Regression
- Random Forest
- SVM
Escenarios:
A) Baseline: sin remuestreo.
B) SMOTENC: sobremuestreo de la clase minoritaria respetando las variables categóricas.

IMPORTANTE:
SMOTENC se aplica exclusivamente al conjunto de entrenamiento. El conjunto de prueba
permanece con su distribución original para medir el rendimiento realista.
"""

from pathlib import Path
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OrdinalEncoder, OneHotEncoder
from sklearn.pipeline import Pipeline as SklearnPipeline
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    average_precision_score, confusion_matrix, classification_report
)
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTENC


# ------------------------- CONFIGURACIÓN -------------------------

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "DataSet3.xlsx"
SHEET_NAME = "Finanzas_Fraude"
TARGET = "transaccion_sospechosa"

NUMERICAS = [
    "monto_usd",
    "hora_transaccion",
    "antiguedad_cuenta_dias",
    "transacciones_ultimas_24h",
    "distancia_ultima_tx_km",
]

CATEGORICAS = [
    "canal",
    "ubicacion",
    "dispositivo",
    "categoria_comercio",
    "intento_fallido_previo",
]

RANDOM_STATE = 42


def cargar_datos():
    """Carga la hoja solicitada y comprueba que existan las columnas esperadas."""
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"No se encontró {DATA_FILE.name}. Coloca el Excel junto a train_model.py."
        )

    df = pd.read_excel(DATA_FILE, sheet_name=SHEET_NAME)

    columnas_requeridas = NUMERICAS + CATEGORICAS + [TARGET]
    faltantes = [col for col in columnas_requeridas if col not in df.columns]
    if faltantes:
        raise ValueError(f"Faltan columnas en el Excel: {faltantes}")

    # En este dataset se verificó que hay 10,000 filas y no hay valores nulos.
    # La comprobación evita entrenar silenciosamente si el archivo fue modificado.
    if df[columnas_requeridas].isnull().any().any():
        raise ValueError("Hay valores nulos. Deben tratarse antes de entrenar.")

    return df


def realizar_eda(df):
    """Muestra un EDA básico en consola."""
    print("\n========== ANÁLISIS EXPLORATORIO ==========")
    print(f"Dimensiones: {df.shape[0]} filas x {df.shape[1]} columnas")
    print("\nTipos de datos:")
    print(df.dtypes)
    print("\nEstadísticas descriptivas:")
    print(df[NUMERICAS].describe().round(2))

    print("\nDistribución de la variable objetivo:")
    conteos = df[TARGET].value_counts().sort_index()
    porcentajes = df[TARGET].value_counts(normalize=True).sort_index() * 100
    resumen = pd.DataFrame({
        "Cantidad": conteos,
        "Porcentaje": porcentajes.round(2)
    })
    print(resumen.rename(index={0: "Normal", 1: "Sospechosa"}))

    print("\nValores únicos de las variables categóricas:")
    for columna in CATEGORICAS:
        print(f"- {columna}: {sorted(df[columna].astype(str).unique().tolist())}")


def crear_preprocesadores():
    """
    Primera transformación:
      - Escala las variables numéricas.
      - Convierte temporalmente las categorías a códigos enteros para SMOTENC.

    Segunda transformación:
      - Conserva las columnas numéricas ya escaladas.
      - Aplica One-Hot Encoding a las categorías.
    """
    preprocesador_inicial = ColumnTransformer(
        transformers=[
            ("numericas", StandardScaler(), NUMERICAS),
            ("categoricas", OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=-1
            ), CATEGORICAS),
        ],
        remainder="drop",
        verbose_feature_names_out=False
    )

    n_num = len(NUMERICAS)
    indices_numericos = list(range(n_num))
    indices_categoricos = list(range(n_num, n_num + len(CATEGORICAS)))

    preprocesador_onehot = ColumnTransformer(
        transformers=[
            ("numericas", "passthrough", indices_numericos),
            ("categoricas", OneHotEncoder(handle_unknown="ignore"), indices_categoricos),
        ],
        remainder="drop"
    )

    # Como las columnas numéricas se colocan primero en el preprocesador inicial,
    # SMOTENC sabe exactamente qué posiciones son categóricas.
    indices_smote_categoricos = indices_categoricos

    return preprocesador_inicial, preprocesador_onehot, indices_smote_categoricos


def construir_modelos():
    """Devuelve los tres algoritmos solicitados."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=2000, random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            class_weight=None
        ),
        "SVM": SVC(
            kernel="rbf",
            probability=True,
            random_state=RANDOM_STATE,
            class_weight=None
        ),
    }


def construir_pipeline(modelo, tratamiento, prep_inicial, prep_onehot, indices_cat):
    """
    Construye una tubería completa para evitar diferencias entre entrenamiento
    e inferencia. En SMOTENC, el remuestreo ocurre después de escalar/codificar
    temporalmente y antes del One-Hot Encoding final.
    """
    pasos = [("preprocesamiento_inicial", prep_inicial)]

    if tratamiento == "SMOTENC":
        pasos.append((
            "smotenc",
            SMOTENC(
                categorical_features=indices_cat,
                random_state=RANDOM_STATE,
                sampling_strategy="auto",
                k_neighbors=5
            )
        ))

    pasos.extend([
        ("onehot", prep_onehot),
        ("modelo", modelo)
    ])
    return ImbPipeline(steps=pasos)


def evaluar_modelos(X_train, X_test, y_train, y_test):
    """Entrena y evalúa cada modelo con Baseline y SMOTENC."""
    resultados = []
    modelos = construir_modelos()

    for nombre_modelo, estimador in modelos.items():
        for tratamiento in ["Baseline", "SMOTENC"]:
            print(f"\nEntrenando: {nombre_modelo} | {tratamiento}")

            prep_inicial, prep_onehot, indices_cat = crear_preprocesadores()
            pipeline = construir_pipeline(
                estimador, tratamiento, prep_inicial, prep_onehot, indices_cat
            )

            # fit() de ImbPipeline aplica SMOTENC únicamente a X_train/y_train.
            # En predict() y predict_proba() el remuestreador se omite; X_test
            # nunca se balancea ni participa en la creación de datos sintéticos.
            pipeline.fit(X_train, y_train)

            predicciones = pipeline.predict(X_test)
            probabilidades = pipeline.predict_proba(X_test)[:, 1]

            metricas = {
                "Modelo": nombre_modelo,
                "Tratamiento": tratamiento,
                "Accuracy": accuracy_score(y_test, predicciones),
                "Precision": precision_score(y_test, predicciones, zero_division=0),
                "Recall": recall_score(y_test, predicciones, zero_division=0),
                "F1-Score": f1_score(y_test, predicciones, zero_division=0),
                # average_precision_score resume la curva Precision-Recall.
                # Es la métrica PR-AUC/ Average Precision usada aquí.
                "PR-AUC": average_precision_score(y_test, probabilidades),
            }
            resultados.append(metricas)

            print("Matriz de confusión:")
            print(confusion_matrix(y_test, predicciones))
            print(classification_report(
                y_test, predicciones,
                target_names=["Normal", "Sospechosa"],
                zero_division=0
            ))

            # Guardamos temporalmente el pipeline para poder seleccionar el mejor.
            metricas["_pipeline"] = pipeline

    return resultados


def main():
    df = cargar_datos()
    realizar_eda(df)

    X = df[NUMERICAS + CATEGORICAS].copy()
    y = df[TARGET].astype(int)

    # La estratificación conserva aproximadamente el 88%/12% de clases
    # tanto en entrenamiento como en prueba.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print("\nDistribución de entrenamiento:")
    print(y_train.value_counts(normalize=True).mul(100).round(2))
    print("\nDistribución de prueba:")
    print(y_test.value_counts(normalize=True).mul(100).round(2))

    resultados = evaluar_modelos(X_train, X_test, y_train, y_test)

    # Selección priorizando F1-Score; en caso de empate, gana mayor Recall
    # de la clase 1, para reducir fraudes que el sistema deja pasar.
    mejor = max(
        resultados,
        key=lambda r: (r["F1-Score"], r["Recall"])
    )
    mejor_pipeline = mejor["_pipeline"]

    tabla = pd.DataFrame([
        {k: v for k, v in r.items() if k != "_pipeline"}
        for r in resultados
    ])
    print("\n========== COMPARACIÓN FINAL ==========")
    print(tabla.round(4).to_string(index=False))
    tabla.to_csv(BASE_DIR / "comparacion_modelos.csv", index=False)

    print("\n========== MEJOR MODELO ==========")
    print(f"Modelo: {mejor['Modelo']}")
    print(f"Tratamiento: {mejor['Tratamiento']}")
    print(f"F1-Score: {mejor['F1-Score']:.4f}")
    print(f"Recall clase sospechosa: {mejor['Recall']:.4f}")
    print(f"PR-AUC: {mejor['PR-AUC']:.4f}")

    # El pipeline contiene todo el preprocesamiento (StandardScaler,
    # codificación temporal, SMOTENC si corresponde, OneHotEncoder y clasificador).
    # Por eso la API recibe las columnas originales y no debe codificarlas manualmente.
    joblib.dump(mejor_pipeline, BASE_DIR / "best_model.joblib")

    # Se exporta además el StandardScaler ajustado con el conjunto de entrenamiento.
    # Es una copia para consulta/reutilización; la API no vuelve a aplicarlo,
    # porque el escalado ya está integrado dentro de best_model.joblib.
    scaler = mejor_pipeline.named_steps[
        "preprocesamiento_inicial"
    ].named_transformers_["numericas"]
    joblib.dump(scaler, BASE_DIR / "scaler.joblib")

    print("\nArchivos generados:")
    print("- best_model.joblib")
    print("- scaler.joblib")
    print("- comparacion_modelos.csv")


if __name__ == "__main__":
    main()
