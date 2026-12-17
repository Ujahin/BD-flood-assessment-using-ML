# Flood Vulnerability Assessment – Bangladesh

A data science and machine learning project that assesses relative flood vulnerability across districts in Bangladesh using environmental, geographical, demographic and infrastructure indicators.

The project integrates a composite vulnerability index, supervised classification, Principal Component Analysis (PCA), K-Means clustering and geospatial analysis to identify patterns associated with higher flood vulnerability.

> **Scope:** This is an exploratory assessment of the supplied dataset, not an operational flood forecasting system or a validated national flood-risk ranking.

**Notebook:** [View the full analysis](flood_vulnerability_assessment_updated.ipynb)

## Objectives

- Develop a composite flood vulnerability index using multiple contributing factors.
- Predict and compare the dataset's four flood-risk labels using machine learning.
- Identify the most important predictive features.
- Discover groups of records with similar vulnerability characteristics.
- Rank the represented districts and divisions by mean vulnerability.
- Visualize spatial patterns and identify potential hotspots and coldspots.

## Dataset

The project uses the [Bangladesh Flood Risk Prediction Dataset (20,000 records)](https://huggingface.co/datasets/Priyo-05/bangladesh_flood_risk_prediction_dataset_20000), available on Hugging Face.

| Property | Description |
| --- | --- |
| Records | 20,000 |
| Original attributes | 24 |
| Districts represented | 34 |
| Divisions represented | 8 |
| Classification target | `flood_risk_label` |
| Risk labels | Low, Moderate, High, Severe |

The dataset contains rainfall, forecast rainfall, river water levels, soil saturation, elevation, distance to major rivers, population density, drainage quality, embankment conditions, land cover, cyclone warnings, flood history, geographic coordinates and flood-related labels.

District boundary geometries are obtained from [GADM 4.1](https://gadm.org/) for the choropleth map.

## Methodology

```mermaid
flowchart TD
    A[Load dataset] --> B[Data cleaning and feature engineering]
    B --> C[Composite vulnerability index]
    C --> D[Exploratory data analysis]
    D --> E[Logistic Regression and Random Forest]
    D --> F[PCA and K-Means clustering]
    C --> G[District and division rankings]
    E --> H[Model evaluation and spatial cross-validation]
    F --> I[Cluster profiling]
    G --> J[Interactive map and choropleth]
    G --> K[Moran's I and LISA]
    K --> L[Hotspot and coldspot comparison]
```

### 1. Data Preprocessing

- Convert dates to datetime format.
- Handle missing values and apply ordinal encoding to drainage and embankment conditions.
- Standardize numerical features and one-hot encode categorical features within classification pipelines.
- Exclude direct target-related fields and engineered vulnerability scores from the classification input.

### 2. Composite Flood Vulnerability Index

The index combines four weighted pillars using percentile-rank scaling for the continuous and ordinal indicators and the binary cyclone-warning indicator directly.

| Pillar | Weight | Main indicators |
| --- | ---: | --- |
| Population | 20% | Population density |
| Infrastructure | 25% | Drainage quality, embankment condition |
| Geographical exposure | 20% | Elevation, distance to a major river |
| Environmental pressure | 35% | 72-hour rainfall, soil saturation, water level above danger level, flood history, cyclone warning |

**Vulnerability Index = 100 × (0.20P + 0.25I + 0.20E + 0.35H)**

The resulting index is measured on a relative 0–100 scale. Quartiles divide the records into Low, Moderate, High and Very High vulnerability classes.

### 3. Machine Learning Classification

Two models are compared:

- Logistic Regression
- Random Forest Classifier

The models use an 80:20 stratified train–test split, balanced class weights and five-fold training cross-validation. Accuracy, precision, recall, macro-F1, weighted F1 and a confusion matrix are used for evaluation.

### 4. PCA and K-Means Clustering

PCA reduces 13 standardized indicators to seven principal components. K-Means then groups records in the retained component space. Candidate cluster counts are evaluated using inertia and silhouette scores, and clusters are ranked using their mean vulnerability index.

### 5. Spatial Analysis

- Folium interactive heatmap and district markers.
- GeoPandas district-level choropleth.
- Global Moran's I to assess spatial autocorrelation.
- Local Moran's I (LISA) to identify potential hotspots and coldspots.
- District-held-out cross-validation to assess model performance across unseen districts within the dataset.
- Descriptive comparison of hotspot and coldspot characteristics.

## Key Results

The following results are from the saved notebook execution.

### Classification Performance

| Model | Test accuracy (reported) | Test macro-F1 | 5-fold training CV macro-F1 |
| --- | ---: | ---: | ---: |
| Logistic Regression | 79% | 0.70 | 0.704 |
| **Random Forest** | **81%** | **0.72** | **0.725** |

Random Forest achieved the better overall results. Its five most important predictive features were 72-hour rainfall, 24-hour rainfall, distance to a major river, soil saturation and elevation.

### PCA and Clustering

| Metric | Result |
| --- | ---: |
| Original PCA input features | 13 |
| Retained principal components | 7 |
| Explained variance | 83.0% |
| Selected K-Means clusters | 3 |
| Silhouette score | 0.298 |

| Vulnerability group | Records | Mean index | Recorded flood occurrence |
| --- | ---: | ---: | ---: |
| Zone 1 | 12,911 | 43.07 | 62.6% |
| Zone 2 | 6,651 | 52.91 | 99.2% |
| Zone 3 | 438 | 57.40 | 96.8% |

Zone 2 is characterized by high rainfall and soil saturation, while Zone 3 is associated with low elevation, greater river proximity and cyclone warnings. The silhouette score indicates modest rather than strong cluster separation.

### Highest-Ranked Districts

| Rank | District | Mean vulnerability index |
| ---: | --- | ---: |
| 1 | Bhola | 53.96 |
| 2 | Satkhira | 53.76 |
| 3 | Noakhali | 53.44 |
| 4 | Patuakhali | 53.26 |
| 5 | Bagerhat | 52.87 |

These rankings are relative to the districts represented in the dataset and the chosen index weights.

### Spatial Analysis Results

| Statistic | Result |
| --- | ---: |
| Global Moran's I | 0.537 |
| Permutation pseudo p-value | 0.001 |
| High–High hotspots | 10 |
| Low–Low coldspots | 5 |
| Low–High spatial outliers | 1 |
| Districts without significant local clustering | 18 |
| Random CV macro-F1 | 0.723 |
| District-held-out CV macro-F1 | 0.712 |

The saved results show positive spatial autocorrelation under the selected spatial weighting scheme. Hotspot records are generally associated with lower elevation, shorter river distances, poorer drainage and more historical flood events. Local significance tests are exploratory and are not corrected for multiple comparisons.

## Technology Stack

| Category | Tools and libraries |
| --- | --- |
| Language and environment | Python, Jupyter Notebook |
| Data loading and processing | Hugging Face Datasets, Pandas, NumPy, PyArrow |
| Data visualization | Matplotlib, Seaborn |
| Machine learning | Scikit-learn |
| Geospatial visualization | Folium, GeoPandas, MapClassify |
| Statistics and spatial analysis | SciPy, libpysal, esda |

## Installation and Usage

### Prerequisites

- Python and pip
- Internet access to download the dataset, district boundaries and interactive map resources

### 1. Open the project directory

Place this README and the notebook in the same directory. Open a terminal in that directory.

### 2. Install dependencies

```bash
python -m pip install notebook numpy pandas matplotlib seaborn scikit-learn scipy datasets pyarrow fsspec folium geopandas libpysal esda mapclassify
```

### 3. Launch the notebook

```bash
python -m notebook flood_vulnerability_assessment_updated.ipynb
```

Alternatively, open the notebook in VS Code (with the Python and Jupyter extensions) or upload it to Google Colab.

### 4. Execute the analysis

Select the appropriate Python kernel, restart it, and run all cells from top to bottom. The notebook downloads the dataset and GADM boundary file automatically if needed. An `outputs/` directory is created for generated figures, tables and the interactive map.

Restarting the kernel before a complete run is recommended, because later cells add columns to the working DataFrame. Dependency versions are not pinned, and numerical results may differ slightly between environments.

## Project Structure

```text
project/
├── README.md
├── flood_vulnerability_assessment_updated.ipynb
├── gadm41_BGD_2.json           # Downloaded at runtime
└── outputs/                   # Generated when the notebook is executed
    ├── 01_distributions.png
    ├── 02_correlation.png
    ├── 03_confusion_matrix.png
    ├── 04_feature_importance.png
    ├── 05_pca.png
    ├── 06_pca_scatter.png
    ├── 07_cluster_selection.png
    ├── 08_clusters_map.png
    ├── 09_top_districts.png
    ├── 10_choropleth.png
    ├── 11_lisa_clusters.png
    ├── 12_hotspot_vs_coldspot.png
    ├── vulnerability_map.html
    ├── pca_loadings.csv
    ├── cluster_profiles.csv
    ├── district_vulnerability_ranking.csv
    ├── flood_dataset_with_vulnerability.csv
    └── hotspot_vs_coldspot_profile.csv
```

Open `outputs/vulnerability_map.html` in a web browser to explore the interactive map. The notebook also contains saved plots and results from the previous run.

## Limitations and Future Work

- Vulnerability index weights are assigned subjectively and should be evaluated through sensitivity analysis.
- Missing embankment conditions (3,955 records) are treated as indicating no recorded embankment; this assumption may affect the index.
- The dataset's provenance and possible synthetic or rule-generated patterns have not been independently validated.
- Classification evaluates agreement with existing risk labels, not the ability to forecast independently observed real-world floods.
- The dataset covers 34 districts, so results cannot be generalized to every district in Bangladesh.
- Spatial dependence, approximate spatial weights, unadjusted local significance tests and overlapping index inputs limit statistical interpretation.

Future improvements could include validation using real-world flood observations, sensitivity analysis of the index weights, improved missing-value handling, geodesic spatial weights, more rigorous temporal and spatial validation, and uncertainty estimation.

## Data Sources

- [Hugging Face – Bangladesh Flood Risk Prediction Dataset](https://huggingface.co/datasets/Priyo-05/bangladesh_flood_risk_prediction_dataset_20000)
- [GADM – Administrative Boundary Data](https://gadm.org/)

Consult the original sources for their data usage and redistribution terms.
