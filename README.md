# Machine Learning for Identifying Lupus Nephritis Patients Who Safely Avoid Re-biopsy

This repository contains the machine learning pipelines, evaluation scripts, and manuscript compilers developed to optimize the identification of Lupus Nephritis (LN) patients who can safely avoid an invasive repeat renal biopsy (re-biopsy), utilizing baseline clinical and histological markers.

## Repository Contents

* **`model_pipeline.py`**: A clean, leak-free Stratified 5-Fold Cross-Validation pipeline that cleans baseline clinical data (normalizing histology classes, converting immunological dilution titers, and ordinally encoding CKD stages), executes inside-fold feature selection, and compares 8 classifier types (SVM RBF/Linear, Logistic Regression L1/L2, Random Forest, KNN, etc.).
* **`generate_q1_figures.py`**: Headless matplotlib execution script that generates 4 publication-ready figures:
  1. Patient Trajectory / Target Class counts.
  2. Pearson correlation heatmap of key variables.
  3. Stratified 5-fold cross-validated ROC curves for the top Support Vector Machine (RBF) model.
  4. SHAP summary beeswarm plot detailing feature impacts on the model's decision function.
* **`build_article.py`**: Automates manuscript compiling, dynamically computing cross-validation metrics and writing a publication-ready Word document (`Lupus_Nephritis_Manuscript.docx`) in the **Frontiers in Medicine** numeric citation style (Vancouver) with 32 real citations.

## Setup and Installation

### Dependencies

Install the required packages via pip:

```bash
pip install pandas numpy scikit-learn matplotlib shap python-docx openpyxl
```

### Usage

1. **Run Pipeline**: Run cross-validation to print the comparison table of all model types:
   ```bash
   python model_pipeline.py
   ```
2. **Generate Figures**: Run to output the 4 manuscript figures to the current folder:
   ```bash
   python generate_q1_figures.py
   ```
3. **Compile Word Manuscript**: Execute to dynamically build the Word article with the results table:
   ```bash
   python build_article.py
   ```
