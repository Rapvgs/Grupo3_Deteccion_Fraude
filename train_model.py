"""
GRUPO 3 - Detección de transacciones financieras sospechosas.
Modelos: Logistic Regression, Random Forest y SVM.
Escenarios: Baseline y SMOTENC.

SMOTENC se aplica únicamente al conjunto de entrenamiento mediante
imblearn.pipeline.Pipeline. El conjunto de prueba conserva su distribución.
El pipeline guardado contiene preprocesamiento y clasificador; la API debe
enviar las columnas originales, sin volver a escalar ni codificar.
"""

from pathlib import Path
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OrdinalEncoder, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    average_precision_score, roc_auc_score, confusion_matrix,
    classification_report, roc_curve, precision_recall_curve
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


# ------------------------- CARGA Y EDA -------------------------

def cargar_datos():
    """Carga Excel y valida las columnas utilizadas."""
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"No se encontró {DATA_FILE.name}. "
            "Coloca el Excel junto a train_model.py."
        )

    df = pd.read_excel(DATA_FILE, sheet_name=SHEET_NAME)
    requeridas = NUMERICAS + CATEGORICAS + [TARGET]
    faltantes = [col for col in requeridas if col not in df.columns]

    if faltantes:
        raise ValueError(f"Faltan columnas en el Excel: {faltantes}")
    if df[requeridas].isnull().any().any():
        raise ValueError("Hay valores nulos en las columnas utilizadas.")
    if not set(df[TARGET].unique()).issubset({0, 1}):
        raise ValueError(f"{TARGET} debe contener únicamente 0 y 1.")

    return df


def realizar_eda(df):
    """Muestra estadísticas descriptivas y distribución de clases."""
    print("\\n========== ANÁLISIS EXPLORATORIO ==========")
    print(f"Dimensiones: {df.shape[0]} filas x {df.shape[1]} columnas")
    print("\\nTipos de datos:")
    print(df.dtypes)
    print("\\nEstadísticas descriptivas:")
    print(df[NUMERICAS].describe().round(2))

    conteos = df[TARGET].value_counts().sort_index()
    porcentajes = df[TARGET].value_counts(normalize=True).sort_index() * 100
    resumen = pd.DataFrame({
        "Cantidad": conteos,
        "Porcentaje": porcentajes.round(2)
    })
    print("\\nDistribución de la variable objetivo:")
    print(resumen.rename(index={0: "Normal", 1: "Sospechosa"}))

    print("\\nValores únicos de variables categóricas:")
    for columna in CATEGORICAS:
        print(f"- {columna}: {sorted(df[columna].astype(str).unique())}")

    plt.figure(figsize=(7, 5))
    sns.countplot(data=df, x=TARGET, hue=TARGET, palette="Set2", legend=False)
    plt.title("Distribución de transacciones")
    plt.xlabel("0 = Normal | 1 = Sospechosa")
    plt.ylabel("Cantidad")
    plt.tight_layout()
    plt.savefig(BASE_DIR / "distribucion_clases.png", dpi=300)
    plt.close()


# ------------------------- CORRELACIÓN -------------------------

def analizar_correlacion(X_train, y_train):
    """
    Correlación de Pearson de las variables numéricas y el objetivo.
    Se calcula sobre entrenamiento para no utilizar el test en el análisis.
    Las variables categóricas se estudian en la selección por información mutua.
    """
    print("\\n========== MATRIZ DE CORRELACIÓN ==========")
    datos = X_train[NUMERICAS].copy()
    datos[TARGET] = y_train.values
    correlacion = datos.corr(method="pearson")

    print(correlacion.round(3))
    correlacion.to_csv(BASE_DIR / "matriz_correlacion.csv")

    plt.figure(figsize=(10, 7))
    sns.heatmap(
        correlacion, annot=True, cmap="coolwarm",
        fmt=".2f", linewidths=0.5, center=0
    )
    plt.title("Matriz de correlación de Pearson")
    plt.tight_layout()
    plt.savefig(BASE_DIR / "matriz_correlacion.png", dpi=300)
    plt.close()

    return correlacion


# ------------------------- SELECCIÓN DE CARACTERÍSTICAS -------------------------

def seleccionar_caracteristicas(X_train, y_train):
    """
    Calcula Mutual Information para columnas numéricas y categóricas
    convertidas con One-Hot Encoding. Es un ranking exploratorio:
    no elimina automáticamente características del modelo.
    """
    print("\\n========== SELECCIÓN DE CARACTERÍSTICAS ==========")
    X_encoded = pd.get_dummies(
        X_train[NUMERICAS + CATEGORICAS],
        columns=CATEGORICAS,
        drop_first=False,
        dtype=int
    )

    mascara_discreta = [
        columna not in NUMERICAS for columna in X_encoded.columns
    ]

    puntuaciones = mutual_info_classif(
        X_encoded,
        y_train,
        discrete_features=mascara_discreta,
        random_state=RANDOM_STATE
    )

    ranking = pd.DataFrame({
        "Caracteristica": X_encoded.columns,
        "Informacion_Mutua": puntuaciones
    }).sort_values("Informacion_Mutua", ascending=False)

    print(ranking.round(4).to_string(index=False))
    ranking.to_csv(BASE_DIR / "seleccion_caracteristicas.csv", index=False)

    top = ranking.head(15).sort_values("Informacion_Mutua")
    plt.figure(figsize=(10, 7))
    plt.barh(top["Caracteristica"], top["Informacion_Mutua"])
    plt.title("Top 15 características - Información mutua")
    plt.xlabel("Puntuación de información mutua")
    plt.ylabel("Característica")
    plt.tight_layout()
    plt.savefig(BASE_DIR / "importancia_caracteristicas.png", dpi=300)
    plt.close()

    return ranking


# ------------------------- PREPROCESAMIENTO -------------------------

def crear_preprocesadores():
    """
    Escala numéricas y codifica temporalmente categorías para SMOTENC.
    Después de SMOTENC, aplica One-Hot Encoding a las categorías.
    """
    prep_inicial = ColumnTransformer(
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
    indices_cat = list(range(n_num, n_num + len(CATEGORICAS)))

    prep_onehot = ColumnTransformer(
        transformers=[
            ("numericas", "passthrough", list(range(n_num))),
            ("categoricas", OneHotEncoder(handle_unknown="ignore"), indices_cat),
        ],
        remainder="drop"
    )

    return prep_inicial, prep_onehot, indices_cat


# ------------------------- MODELOS Y PIPELINE -------------------------

def construir_modelos():
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=2000, random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, random_state=RANDOM_STATE,
            n_jobs=-1, class_weight=None
        ),
        "SVM": SVC(
            kernel="rbf", probability=True, random_state=RANDOM_STATE,
            class_weight=None
        ),
    }


def construir_pipeline(modelo, tratamiento, prep_inicial, prep_onehot, indices_cat):
    """SMOTENC queda dentro del pipeline y solo actúa durante fit()."""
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


# ------------------------- EVALUACIÓN -------------------------

def evaluar_modelos(X_train, X_test, y_train, y_test):
    """Ejecuta los seis experimentos y calcula todas las métricas solicitadas."""
    resultados = []

    for nombre, estimador in construir_modelos().items():
        for tratamiento in ["Baseline", "SMOTENC"]:
            print(f"\\nEntrenando: {nombre} | {tratamiento}")

            prep_inicial, prep_onehot, indices_cat = crear_preprocesadores()
            pipeline = construir_pipeline(
                estimador, tratamiento, prep_inicial, prep_onehot, indices_cat
            )

            # SMOTENC se aplica solo a X_train/y_train.
            # X_test mantiene la distribución real y no se remuestrea.
            pipeline.fit(X_train, y_train)

            pred = pipeline.predict(X_test)
            prob = pipeline.predict_proba(X_test)[:, 1]

            metricas = {
                "Modelo": nombre,
                "Tratamiento": tratamiento,
                "Accuracy": accuracy_score(y_test, pred),
                "Precision": precision_score(y_test, pred, zero_division=0),
                "Recall": recall_score(y_test, pred, zero_division=0),
                "F1-Score": f1_score(y_test, pred, zero_division=0),
                "ROC-AUC": roc_auc_score(y_test, prob),
                # Average Precision resume la curva Precision-Recall.
                "PR-AUC": average_precision_score(y_test, prob),
            }

            resultados.append({
                **metricas,
                "_pipeline": pipeline,
                "_predicciones": pred,
                "_probabilidades": prob
            })

            print("Matriz de confusión:")
            print(confusion_matrix(y_test, pred, labels=[0, 1]))
            print(classification_report(
                y_test, pred, labels=[0, 1],
                target_names=["Normal", "Sospechosa"],
                zero_division=0
            ))

    return resultados


# ------------------------- GRÁFICOS DE EVALUACIÓN -------------------------

def generar_matrices_confusion(resultados, y_test):
    carpeta = BASE_DIR / "matrices_confusion"
    carpeta.mkdir(exist_ok=True)

    for r in resultados:
        matriz = confusion_matrix(y_test, r["_predicciones"], labels=[0, 1])
        nombre = f"{r['Modelo']}_{r['Tratamiento']}".replace(" ", "_")

        plt.figure(figsize=(6, 5))
        sns.heatmap(
            matriz, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Normal", "Sospechosa"],
            yticklabels=["Normal", "Sospechosa"]
        )
        plt.title(f"Matriz de confusión\\n{r['Modelo']} - {r['Tratamiento']}")
        plt.xlabel("Predicción")
        plt.ylabel("Valor real")
        plt.tight_layout()
        plt.savefig(carpeta / f"{nombre}.png", dpi=300)
        plt.close()


def generar_curvas_roc(resultados, y_test):
    plt.figure(figsize=(9, 7))
    for r in resultados:
        fpr, tpr, _ = roc_curve(y_test, r["_probabilidades"])
        label = f"{r['Modelo']} - {r['Tratamiento']} (AUC={r['ROC-AUC']:.3f})"
        plt.plot(fpr, tpr, label=label)

    plt.plot([0, 1], [0, 1], "k--", label="Clasificador aleatorio")
    plt.title("Curvas ROC - Comparación de modelos")
    plt.xlabel("Tasa de falsos positivos")
    plt.ylabel("Tasa de verdaderos positivos")
    plt.legend(loc="lower right", fontsize=8)
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(BASE_DIR / "curvas_roc.png", dpi=300)
    plt.close()


def generar_curvas_precision_recall(resultados, y_test):
    plt.figure(figsize=(9, 7))
    for r in resultados:
        precision, recall, _ = precision_recall_curve(
            y_test, r["_probabilidades"]
        )
        label = f"{r['Modelo']} - {r['Tratamiento']} (AP={r['PR-AUC']:.3f})"
        plt.plot(recall, precision, label=label)

    # Línea base: proporción de transacciones sospechosas en el test.
    plt.axhline(
        y_test.mean(), linestyle="--", color="black",
        label=f"Prevalencia clase positiva ({y_test.mean():.3f})"
    )
    plt.title("Curvas Precision-Recall - Comparación de modelos")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.legend(loc="best", fontsize=8)
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(BASE_DIR / "curvas_precision_recall.png", dpi=300)
    plt.close()


def generar_grafico_comparacion(tabla):
    metricas = ["F1-Score", "Recall", "ROC-AUC", "PR-AUC"]
    datos = tabla.melt(
        id_vars=["Modelo", "Tratamiento"],
        value_vars=metricas,
        var_name="Métrica",
        value_name="Valor"
    )
    datos["Experimento"] = datos["Modelo"] + " - " + datos["Tratamiento"]

    plt.figure(figsize=(13, 7))
    sns.barplot(
        data=datos, x="Experimento", y="Valor", hue="Métrica"
    )
    plt.title("Comparación de métricas de los modelos")
    plt.xlabel("Modelo y tratamiento")
    plt.ylabel("Valor")
    plt.xticks(rotation=25, ha="right")
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig(BASE_DIR / "comparacion_metricas.png", dpi=300)
    plt.close()


# ------------------------- PROGRAMA PRINCIPAL -------------------------

def main():
    df = cargar_datos()
    realizar_eda(df)

    X = df[NUMERICAS + CATEGORICAS].copy()
    y = df[TARGET].astype(int)

    # División estratificada 80/20 para mantener la proporción de clases.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20,
        random_state=RANDOM_STATE, stratify=y
    )

    print("\\nDistribución de entrenamiento (%):")
    print(y_train.value_counts(normalize=True).mul(100).round(2))
    print("\\nDistribución de prueba (%):")
    print(y_test.value_counts(normalize=True).mul(100).round(2))

    # Análisis calculados con entrenamiento para evitar usar el test.
    analizar_correlacion(X_train, y_train)
    seleccionar_caracteristicas(X_train, y_train)

    resultados = evaluar_modelos(X_train, X_test, y_train, y_test)

    columnas = [
        "Modelo", "Tratamiento", "Accuracy", "Precision",
        "Recall", "F1-Score", "ROC-AUC", "PR-AUC"
    ]
    tabla = pd.DataFrame([
        {col: r[col] for col in columnas} for r in resultados
    ])

    print("\\n========== COMPARACIÓN FINAL ==========")
    print(tabla.round(4).to_string(index=False))
    tabla.to_csv(BASE_DIR / "comparacion_modelos.csv", index=False)

    generar_matrices_confusion(resultados, y_test)
    generar_curvas_roc(resultados, y_test)
    generar_curvas_precision_recall(resultados, y_test)
    generar_grafico_comparacion(tabla)

    # Selección solicitada: primero mayor F1-Score, luego mayor Recall.
    mejor = max(resultados, key=lambda r: (r["F1-Score"], r["Recall"]))
    mejor_pipeline = mejor["_pipeline"]

    print("\\n========== MEJOR MODELO ==========")
    for metrica in [
        "Modelo", "Tratamiento", "Accuracy", "Precision",
        "Recall", "F1-Score", "ROC-AUC", "PR-AUC"
    ]:
        valor = mejor[metrica]
        print(f"{metrica}: {valor:.4f}" if isinstance(valor, float)
              else f"{metrica}: {valor}")

    # Guardar el pipeline completo para que FastAPI reciba columnas originales.
    joblib.dump(mejor_pipeline, BASE_DIR / "best_model.joblib")

    # Archivo auxiliar: la API no debe volver a aplicar este scaler,
    # porque ya está incluido en best_model.joblib.
    scaler = mejor_pipeline.named_steps[
        "preprocesamiento_inicial"
    ].named_transformers_["numericas"]
    joblib.dump(scaler, BASE_DIR / "scaler.joblib")

    print("\\n========== ARCHIVOS GENERADOS ==========")
    for archivo in [
        "best_model.joblib",
        "scaler.joblib",
        "comparacion_modelos.csv",
        "matriz_correlacion.csv",
        "matriz_correlacion.png",
        "seleccion_caracteristicas.csv",
        "importancia_caracteristicas.png",
        "distribucion_clases.png",
        "curvas_roc.png",
        "curvas_precision_recall.png",
        "comparacion_metricas.png",
        "matrices_confusion/"
    ]:
        print(f"- {archivo}")


if __name__ == "__main__":
    main()
