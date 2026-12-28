# TabPFN vs Baselines Clásicos en Datos Tabulares

Benchmark reproducible que compara **TabPFN** (*Tabular Prior-Data Fitted Network*, `tabpfn 8.0.3`) frente a **Random Forest** y **Gradient Boosting** sobre dos problemas tabulares contrastantes: riesgo crediticio binario (**German Credit**, 1,000 filas, 9 features mixtas) y clasificación agronómica multiclase (**Crop Recommendation**, 2,200 filas, 7 features numéricas, 22 clases). **Resultado principal:** TabPFN domina en German Credit (**+0.1058 ROC-AUC** y **+6.33 pp Accuracy** frente al mejor baseline, ajustando en **1.31 s** y duplicando la detección de morosos) y empata técnicamente arriba del **99%** en Crop Recommendation (**1.44 s** de ajuste vs **59.92 s** en RF y **851.13 s** en GB), a cambio de una inferencia más lenta (**3.82 s** vs **~0.04 s**).

## Resultados principales

Todos los valores coinciden con los artefactos exportados en [`resultados/metrics_notebook1.json`](resultados/metrics_notebook1.json), [`resultados/metrics_notebook2.json`](resultados/metrics_notebook2.json) y [`figuras/resultados_metricas.csv`](figuras/resultados_metricas.csv).

### German Credit (binario, 300 muestras de test: 90 `bad` / 210 `good`)

| Modelo | Accuracy | F1-Score (`good`)* | ROC-AUC | Recall `bad` | Fit (s)† | Predict (s) |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest | 0.7033 | 0.8195 | 0.6479 | 0.100 (9/90) | 45.29 | 0.048 |
| Gradient Boosting | 0.6800 | 0.7957 | 0.6638 | 0.189 (17/90) | 82.07 | **0.008** |
| **TabPFN** | **0.7667** | **0.8472** | **0.7696** | **0.400 (36/90)** | **1.31** | 1.607 |

### Crop Recommendation (22 clases, 660 muestras de test: 30 por cultivo)

| Modelo | Accuracy (Top-1) | Top-2 | Top-3 | F1-Score (Macro)* | ROC-AUC (OvR Macro) | Errores | Fit (s)† | Predict (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Random Forest** | **0.9939** | **1.0000** | **1.0000** | **0.9939** | **1.0000** | **4 / 660** | 59.92 | 0.046 |
| Gradient Boosting | 0.9909 | 0.9985 | **1.0000** | 0.9909 | **1.0000** | 6 / 660 | 851.13 | **0.039** |
| TabPFN | 0.9924 | **1.0000** | **1.0000** | 0.9924 | **1.0000** | 5 / 660 | **1.44** | 3.816 |

\* *German Credit reporta F1 binario sobre la clase positiva `good` (70% del dataset); Crop Recommendation reporta F1 Macro.*
† *`Fit (s)` en Random Forest y Gradient Boosting incluye `RandomizedSearchCV` (5-fold CV en CPU); TabPFN ejecuta ajuste in-context sin búsqueda de hiperparámetros en Google Colab con GPU T4.*

## Visualizaciones clave

| Comparación de métricas | Curvas ROC (German Credit) |
| :---: | :---: |
| ![Comparación de métricas](figuras/02_metrics_comparison.png) | ![Curvas ROC en German Credit](figuras/01_roc_german.png) |

| Matrices de confusión (German Credit) | Comparación de tiempos (escala log) |
| :---: | :---: |
| ![Matrices de confusión en German Credit](figuras/04_confusion_german.png) | ![Comparación de tiempos de ejecución](figuras/03_timing_comparison.png) |

### Balance precisión vs tiempo total

![Accuracy vs tiempo total de ejecución](figuras/14_accuracy_vs_time.png)

<details>
<summary>Ver índice completo de las 14 figuras generadas en <code>figuras/</code></summary>

| Archivo | Contenido |
|---|---|
| `01_roc_german.png` | Curvas ROC de los tres modelos en German Credit |
| `02_metrics_comparison.png` | Barras comparativas de Accuracy, F1-Score y ROC-AUC |
| `03_timing_comparison.png` | Tiempos de *Fit* y *Predict* en escala logarítmica |
| `04_confusion_german.png` | Matrices de confusión de German Credit (`bad` / `good`) |
| `05_topk_crop.png` | Top-1, Top-2 y Top-3 Accuracy + tabla resumen de Crop |
| `06_summary_table.png` | Tabla comparativa global de ambos datasets y tres modelos |
| `07_radar.png` | Gráfico radial de métricas por modelo y dataset |
| `08_auc_per_class_crop.png` | AUC-ROC One-vs-Rest para los 22 cultivos |
| `09_prob_distribution_german.png` | Distribución de probabilidades predichas por clase real |
| `10_model_ranking.png` | Ranking descendente de modelos por métrica (`#1` = mejor) |
| `11_crop_confusion_all.png` | Matrices de confusión 22×22 para Crop Recommendation |
| `12_german_detail.png` | Panel combinado de métricas y matrices para German Credit |
| `13_crop_detail.png` | Panel combinado de métricas y Top-k para Crop Recommendation |
| `14_accuracy_vs_time.png` | Dispersión Accuracy vs tiempo total (*Fit + Predict*) |

</details>

## Conclusiones y hallazgos técnicos

- **Cuándo brilla TabPFN:** en conjuntos tabulares pequeños, ruidosos y con variables mixtas como German Credit, TabPFN logra una ventaja clara sin ajuste de hiperparámetros (**+0.1058 ROC-AUC** sobre GB y **40.0%** de *recall* sobre la clase `bad`, frente a **18.9%** en GB y **10.0%** en RF).
- **Cuándo preferir Random Forest:** en problemas con alta separabilidad geométrica como Crop Recommendation, Random Forest lidera en Accuracy (**0.9939**) y mantiene una inferencia **82× más rápida** que TabPFN (**0.046 s** vs **3.816 s**), clave para despliegues con baja latencia.
- **Por qué Gradient Boosting penaliza en 22 clases:** `GradientBoostingClassifier` entrena un ensamble binario secuencial por cada clase. Con `n_estimators=300` y 22 cultivos, construye **6,600 árboles secuenciales** (además del costo de `RandomizedSearchCV` 5-fold), llevando el ajuste a **851.13 s** (**14.2×** más lento que RF y **593×** más lento que TabPFN).

## Metodología y notas de rigor

- **Splits idénticos verificados:** ambos notebooks aplican `train_test_split(..., test_size=0.3, random_state=42, stratify=y)`. Se verificó que `y_test_g`, `y_test_c` y `classes_c` coinciden exactamente entre `preds_notebook1.npz` y `preds_notebook2.npz`.
- **Hardware y presupuesto de ajuste:** los tiempos de *Fit* de Random Forest y Gradient Boosting incluyen `RandomizedSearchCV` (`cv=5`; `n_iter=15` para RF, `n_iter=20` para GB en German Credit y `n_iter=10` en Crop) sobre CPU; TabPFN corre *in-context* sin HPO en Google Colab GPU T4 (`tabpfn 8.0.3`). La comparación refleja el flujo real de trabajo de cada enfoque (con HPO vs *zero-HPO*), no tiempos de una sola pasada sobre el mismo hardware.
- **Tratamiento de nulos de negocio:** en German Credit, los valores faltantes de `Saving accounts` (183) y `Checking account` (394) se codifican como categoría explícita (ausencia del producto bancario) en lugar de imputarse por moda.
- **Prevención de *data leakage*:** `notebook1_baseline.ipynb` encapsula imputación, escalamiento (`RobustScaler`/`StandardScaler`) y `OneHotEncoder` dentro de `ColumnTransformer` + `Pipeline`. `notebook2_tabPFN.ipynb` ejecuta `train_test_split` antes de calcular medianas y ajustar `OrdinalEncoder`.

## Cómo reproducir

### Ruta rápida — regenerar las 14 figuras desde `resultados/`

No requiere GPU ni re-entrenar los modelos:

```bash
pip install -r requirements.txt
python comparativa.py
```

O con `uv` sin instalar un entorno permanente:

```bash
uv run --with numpy --with matplotlib --with scikit-learn python comparativa.py
```

La ejecución regenera `figuras/01_*.png` … `figuras/14_*.png` y `figuras/resultados_metricas.csv`, verificando automáticamente que el Top-1 calculado en Crop coincida con las métricas exportadas.

### Re-ejecutar los notebooks desde cero

1. **`notebook1_baseline.ipynb`:** funciona en local o Google Colab. Descarga los datasets con `kagglehub` o usa los CSV locales (`german_credit_data.csv`, `Crop_recommendation.csv`) como respaldo. Exporta en Google Drive si corre en Colab o en `resultados/` en local.
2. **`notebook2_tabPFN.ipynb`:** recomendado en Google Colab con GPU T4 (`pip install tabpfn torch`). Si su entorno requiere autenticación, configure la variable de entorno `TABPFN_TOKEN` (no incluya el token en el código).

## Estructura del repositorio

```text
tabpfn-ml-benchmark/
├── notebook1_baseline.ipynb      # EDA, pipelines y tuning de RF y GB
├── notebook2_tabPFN.ipynb        # Evaluación de TabPFN en GPU T4
├── comparativa.py                # Generación de 14 figuras y CSV resumen
├── german_credit_data.csv        # Dataset German Credit (1,000 × 10)
├── Crop_recommendation.csv       # Dataset Crop Recommendation (2,200 × 8)
├── requirements.txt              # Dependencias locales (+ nota GPU opcional)
├── resultados/                   # Métricas (.json) y predicciones (.npz)
│   ├── metrics_notebook1.json
│   ├── metrics_notebook2.json
│   ├── preds_notebook1.npz
│   └── preds_notebook2.npz
└── figuras/                      # 14 gráficos PNG y resultados_metricas.csv
```

## Referencia

Hollmann, N., Müller, S., Purucker, L., Krishnakumar, A., Körfer, M., Hoo, S. B., Schirrmeister, R. T., & Hutter, F. (2025). *Accurate predictions on small data with a tabular foundation model.* Nature. https://doi.org/10.1038/s41586-024-08328-6
