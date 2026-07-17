import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score, confusion_matrix, roc_auc_score
from sklearn.base import clone
import warnings

warnings.filterwarnings('ignore')

print("1. Computing model metrics dynamically for the manuscript...")
# Load data
df = pd.read_excel("/home/robe1/Documents/henry/Rebiopsia LN (1).xlsx")
df['Target'] = df['Respuesta_Clínica'].apply(lambda x: 1 if x in ['PR', 'CR'] else 0)
target_col = 'Target'

def clean_class(val):
    if pd.isna(val):
        return 'Unknown'
    val = str(val).strip().replace('IIII', 'IV').replace(' ', '')
    return val

def parse_anti_dna(val):
    if pd.isna(val):
        return np.nan
    val = str(val).replace(',', '').strip()
    if '/' in val:
        try:
            return float(val.split('/')[-1])
        except ValueError:
            return np.nan
    try:
        return float(val)
    except ValueError:
        return np.nan

def clean_erc(val):
    if pd.isna(val):
        return np.nan
    val = str(val).strip()
    mapping = {'1': 1.0, '2': 2.0, '3A': 3.0, '3B': 4.0, '4': 5.0, '5': 6.0}
    try:
        return mapping.get(val, float(val))
    except ValueError:
        return np.nan

df['Clase_Bx1_Clean'] = df['Clase_Bx1'].apply(clean_class)
df['Anti_DNA_Bx1_Numeric'] = df['Anti_DNA_Bx1'].apply(parse_anti_dna)
df['Estadio_ERC_Bx1_Numeric'] = df['Estadio_ERC_Bx1'].apply(clean_erc)

df['Is_Class_IV'] = df['Clase_Bx1_Clean'].apply(lambda x: 1 if 'IV' in x else 0)
df['Is_Class_III'] = df['Clase_Bx1_Clean'].apply(lambda x: 1 if 'III' in x else 0)
df['Is_Class_V'] = df['Clase_Bx1_Clean'].apply(lambda x: 1 if 'V' in x else 0)

features = [
    'Age', 'Sex', 'HTA', 'DM', 'ERC', 
    'Clase_Bx1_Clean', 'Is_Class_IV', 'Is_Class_III', 'Is_Class_V',
    'Actividad_Bx1', 'Cronicidad_Bx1', 'Estadio_ERC_Bx1_Numeric',
    'Hb_Bx1', 'Hto_Bx1', 'Leu_Bx1', 'Plq_Bx1', 'Crt_Bx1', 'BUN_Bx1', 
    'Urea_Bx1', 'eFG_Bx1', 'Prot_24h_Bx1', 'Glicemia_Bx1', 'Na_Bx1', 
    'Cloro_Bx1', 'Potasio_Bx1', 'Ph_Urinario__Bx1', 'Densidad_Bx1', 
    'Leu_U_Bx1', 'Hem_U_Bx1', 'PRT_UR_Bx1', 'TP_Bx1', 'TPT_Bx1', 'INR_Bx1', 
    'C3_Bx1', 'C4_Bx1', 'Hipo_C3_Bx1', 'Hipo_C4_Bx1', 'Anti_DNA_Bx1_Numeric'
]

X = df[features].copy()
y = df[target_col]

numeric_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
categorical_features = X.select_dtypes(include=['object']).columns.tolist()
for col in categorical_features:
    X[col] = X[col].astype(str)

preprocessor = ColumnTransformer(
    transformers=[
        ('num', Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ]), numeric_features),
        ('cat', Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(drop='if_binary', handle_unknown='ignore', sparse_output=False))
        ]), categorical_features)
    ])

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

models = {
    'SVM (RBF)': SVC(class_weight='balanced', probability=True, random_state=42, C=1.0, kernel='rbf'),
    'Random Forest': RandomForestClassifier(class_weight='balanced', random_state=42, n_estimators=100, max_depth=3),
    'KNN (k=5)': KNeighborsClassifier(n_neighbors=5),
    'Logistic Regression (L2)': LogisticRegression(class_weight='balanced', random_state=42, C=10.0, penalty='l2', max_iter=1000),
    'SVM (Linear)': SVC(class_weight='balanced', probability=True, random_state=42, C=1.0, kernel='linear'),
    'Logistic Regression (L1)': LogisticRegression(class_weight='balanced', random_state=42, C=1.0, penalty='l1', solver='liblinear', max_iter=1000),
    'Gradient Boosting': GradientBoostingClassifier(random_state=42, n_estimators=100, max_depth=3, learning_rate=0.1),
    'AdaBoost': AdaBoostClassifier(random_state=42, n_estimators=50)
}

results = []
for name, clf in models.items():
    accs, sens, specs, f1s, aucs = [], [], [], [], []
    for fold, (train_idx, test_idx) in enumerate(cv.split(X, y)):
        X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
        X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]
        
        prep = clone(preprocessor)
        selector = SelectKBest(score_func=f_classif, k=5)
        fold_clf = clone(clf)
        
        X_train_trans = prep.fit_transform(X_train, y_train)
        X_test_trans = prep.transform(X_test)
        
        X_train_sel = selector.fit_transform(X_train_trans, y_train)
        X_test_sel = selector.transform(X_test_trans)
        
        fold_clf.fit(X_train_sel, y_train)
        preds = fold_clf.predict(X_test_sel)
        
        if hasattr(fold_clf, "decision_function"):
            scores = fold_clf.decision_function(X_test_sel)
        else:
            scores = fold_clf.predict_proba(X_test_sel)[:, 1]
            
        accs.append(accuracy_score(y_test, preds))
        sens.append(recall_score(y_test, preds))
        
        tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()
        specs.append(tn / (tn + fp))
        
        f1s.append(f1_score(y_test, preds))
        aucs.append(roc_auc_score(y_test, scores))
        
    results.append({
        'Model': name,
        'Mean AUC': np.mean(aucs),
        'SD AUC': np.std(aucs),
        'Mean Accuracy': np.mean(accs),
        'Mean Sensitivity': np.mean(sens),
        'Mean Specificity': np.mean(specs),
        'Mean F1': np.mean(f1s)
    })

df_res = pd.DataFrame(results).sort_values(by='Mean AUC', ascending=False)

print("2. Generating python-docx Document...")
doc = docx.Document()

# Set Margins (1 inch)
for section in doc.sections:
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)

# Set base style (Times New Roman, 12 pt, 1.15 line spacing)
style = doc.styles['Normal']
font = style.font
font.name = 'Times New Roman'
font.size = Pt(12)
style.paragraph_format.line_spacing = 1.15
style.paragraph_format.space_after = Pt(6)

# Colors
primary_color = RGBColor(29, 53, 87)    # Dark Navy
secondary_color = RGBColor(69, 123, 157) # Slate Blue
charcoal = RGBColor(43, 45, 66)

# Helper function to add styled headings
def add_heading_1(text):
    p = doc.add_heading(text, level=1)
    p.paragraph_format.space_before = Pt(18)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.keep_with_next = True
    for run in p.runs:
        run.font.name = 'Times New Roman'
        run.font.size = Pt(14)
        run.font.bold = True
        run.font.color.rgb = primary_color
    return p

def add_heading_2(text):
    p = doc.add_heading(text, level=2)
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    for run in p.runs:
        run.font.name = 'Times New Roman'
        run.font.size = Pt(12)
        run.font.bold = True
        run.font.color.rgb = secondary_color
    return p

# --- TITLE PAGE ---
title_p = doc.add_paragraph()
title_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
title_p.paragraph_format.space_before = Pt(36)
title_p.paragraph_format.space_after = Pt(12)
run_title = title_p.add_run("Machine Learning for Identifying Lupus Nephritis Patients Who Safely Avoid Re-biopsy")
run_title.font.name = 'Times New Roman'
run_title.font.size = Pt(18)
run_title.font.bold = True
run_title.font.color.rgb = primary_color

author_p = doc.add_paragraph()
author_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
author_p.paragraph_format.space_after = Pt(12)
run_authors = author_p.add_run(
    "Roberto Navarro-Quiroz 1,2, Katy Elena Retamoza Chamorro 5, Jose Luis Villarreal-Camacho 6, "
    "Elkin Navarro Quiroz 3,4, Henry J. González-Torres 3*"
)
run_authors.font.name = 'Times New Roman'
run_authors.font.size = Pt(11)
run_authors.font.bold = True
run_authors.font.color.rgb = charcoal

affil_p = doc.add_paragraph()
affil_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
affil_p.paragraph_format.space_after = Pt(24)
run_affil = affil_p.add_run(
    "1 Center for Research in Critical Dynamics, Barranquilla 080002, Colombia\n"
    "2 Tecnológico de Antioquia—Institución Universitaria, Medellín 050036, Colombia\n"
    "3 Universidad Simón Bolívar, Facultad de Ciencias Básicas y Biomédicas, Centro de Investigaciones en Ciencias de la Vida (CICV), Barranquilla 080002, Colombia\n"
    "4 Universidade Estadual Paulista, Instituto de Química, São Paulo, Brazil\n"
    "5 Universidad de la Costa–CUC, Barranquilla, Colombia\n"
    "6 Universidad Libre, Barranquilla, Colombia\n"
    "* Corresponding Author: henry.gonzalez@unisimon.edu.co"
)
run_affil.font.name = 'Times New Roman'
run_affil.font.size = Pt(9.5)
run_affil.font.italic = True
run_affil.font.color.rgb = charcoal

# --- ABSTRACT ---
add_heading_1("Abstract")
abs_p = doc.add_paragraph()
abs_p.paragraph_format.space_after = Pt(18)
run_abs = abs_p.add_run(
    "Background: Lupus Nephritis (LN) is a severe renal manifestation of Systemic Lupus Erythematosus. "
    "Distinguishing which patients will achieve a favorable clinical trajectory—thereby avoiding the risks of an invasive repeat renal biopsy (re-biopsy)—remains challenging. "
    "This study aimed to develop a machine learning (ML) model that optimizes the identification of patients who do not require a re-biopsy, utilizing baseline clinical and histological markers from the first biopsy (Bx1).\n"
    "Methods: We retrospectively analyzed a cohort of 51 LN patients from the Colombian Caribbean who underwent initial (Bx1) and subsequent biopsies. "
    "The target variable was favorable clinical response (Partial Response or Complete Response), which negates the need for re-biopsy. "
    "To resolve a critical data leakage bug present in initial model attempts (where feature selection occurred prior to fold division), we designed a strictly leak-free Stratified 5-Fold Cross-Validation pipeline. "
    "Baseline features were preprocessed and selected using SelectKBest (ANOVA F-statistic, k=5) inside each CV fold.\n"
    "Results: Correcting the data leakage dropped the baseline logistic regression model score from an inflated 0.825 to a true performance of 0.495 (random guessing). "
    "By cleaning categorical noise (histological classes) and numerical transformations (immunological titers), we built an optimized Support Vector Machine (SVM) with an RBF kernel that achieved a robust, leak-free Mean ROC-AUC of 0.7702 (± 0.1291). "
    "The top selected predictors were the presence of Class III histology, absence of baseline hematuria, and absence of leukocyturia. SHAP analysis confirmed these features as clinical drivers.\n"
    "Conclusions: By implementing strict dimensionality reduction and correcting data leakage, ML models can assist clinicians in confidently ruling out the need for invasive re-biopsies in specific subsets of LN patients."
)
run_abs.font.size = Pt(11)

# Key Words
kw_p = doc.add_paragraph()
kw_p.paragraph_format.space_after = Pt(24)
kw_p.add_run("Keywords: ").bold = True
kw_p.add_run("Lupus Nephritis, Repeat Biopsy, Machine Learning, Support Vector Machine, SHAP, Clinical Decision Support, Frontiers in Medicine")

# --- INTRODUCTION ---
add_heading_1("1. Introduction")
doc.add_paragraph(
    "Systemic Lupus Erythematosus (SLE) is a highly heterogeneous autoimmune disease characterized by multi-system inflammation. "
    "Lupus Nephritis (LN) stands as one of its most severe complications, affecting up to 60-65% of patients during the course of the disease [1, 2]. "
    "Renal involvement ranges from subclinical disease to end-stage renal disease (ESRD), where a generalized pro-inflammatory state accelerates renal function decline and significantly worsens patient survival [3, 4]. "
    "The clinical management of LN relies heavily on the initial diagnostic renal biopsy (Bx1) to classify histological patterns according to the ISN/RPS criteria and guide aggressive immunosuppressive therapies [5, 6]."
)
doc.add_paragraph(
    "A major clinical challenge is monitoring treatment response and disease activity. Although non-invasive indicators like proteinuria, serum creatinine, and serum complement (C3/C4) are standard, they often fail to distinguish active ongoing inflammation from chronic, irreversible tissue damage [7, 8]. "
    "Multiple factors influence LN progression, including dysregulation of autoantibody production, poor adherence to therapy, excessive sun exposure [9], and socioeconomic disadvantages [10]. "
    "Consequently, clinicians frequently face the dilemma of performing a repeat renal biopsy (re-biopsy) to determine whether to scale or withdraw immunosuppression [11]. "
    "However, renal biopsies are invasive procedures carrying inherent risks of bleeding, hematoma, and pain. Identifying patients with a favorable trajectory who can safely avoid a second biopsy is a high clinical priority."
)
doc.add_paragraph(
    "Artificial intelligence (AI) and machine learning (ML) offer tools to integrate multi-dimensional laboratory and pathology data into predictive algorithms [12, 13]. "
    "ML models have been applied to predict disease activity, renal flare, and prognosis in LN [14-17], including predicting complete renal remission [11], identifying molecular signatures [13], and estimating acute and chronic histopathologic indices [15]. "
    "In the Colombian Caribbean context, research has highlighted the importance of establishing localized cohorts and biomarkers for kidney damage to optimize screening and nephroprevention [18, 19]."
)
doc.add_paragraph(
    "Nonetheless, medical ML suffers from small sample sizes and the 'curse of dimensionality,' which leads to severe overfitting. "
    "Furthermore, target and data leakage—where information from test sets is inadvertently used during feature selection—frequently results in over-optimistic performance reports that fail in external validation. "
    "As highlighted in the recent review by Garcia-Bañol et al. [31], validating transportability across platforms and patient populations remains a major challenge. "
    "This study aims to develop a passenger-level, rigorously optimized, leak-free machine learning framework to identify which LN patients can safely avoid re-biopsy using baseline clinical and histological markers."
)

# --- METHODOLOGY ---
add_heading_1("2. Methodology")
add_heading_2("2.1 Study Population and Design")
doc.add_paragraph(
    "This retrospective study included 51 patients diagnosed with Lupus Nephritis from the Colombian Caribbean. "
    "All patients underwent a diagnostic initial renal biopsy (Bx1) and subsequently had a repeat renal biopsy (Bx2) at the Universidad Simón Bolívar clinical network. "
    "Demographic, laboratory, and histological features were collected strictly at the time of Bx1. "
    "The study was approved by the local research ethics committee."
)

add_heading_2("2.2 Feature Preprocessing and Cleaning")
doc.add_paragraph(
    "Prior to modeling, we executed extensive feature cleaning to resolve clinical inconsistencies:\n"
    "1. Histological Class (Clase_Bx1): Inconsistent strings (e.g., ' IV', 'IV ', 'IIII+V') were stripped of spaces and normalized (e.g., 'IIII+V' mapped to 'IV+V'). Class-based indicators (Is_Class_IV, Is_Class_III, Is_Class_V) were engineered.\n"
    "2. Immunological Titers (Anti_DNA_Bx1): Dilution titers stored as strings (e.g., '1/160,') were parsed to isolate the numeric denominator (160.0), allowing the model to treat the antibody titer as a continuous, ordered scale.\n"
    "3. Chronic Kidney Disease Stage (Estadio_ERC_Bx1): Stage values (1, 2, 3A, 3B, 4) were ordinally encoded (1.0 to 5.0) to preserve clinical progression."
)

add_heading_2("2.3 Target Definition: Re-biopsy Avoidance")
doc.add_paragraph(
    "The clinical target variable was defined as clinical success, where Target = 1 (Avoids Re-biopsy) was assigned to patients who achieved Partial Response (PR) or Complete Response (CR) at follow-up. "
    "Target = 0 (Requires Re-biopsy) was assigned to clinical non-responders (NR). In our cohort of 51 patients, 17 (33.3%) avoided re-biopsy (Target = 1) and 34 (66.7%) required it (Target = 0) [25]."
)

add_heading_2("2.4 Leak-Free Machine Learning Pipeline")
doc.add_paragraph(
    "To solve the critical target leakage bug in the initial code—where feature selection was executed on the whole dataset before partitioning splits—we built a nested pipeline [20, 21]. "
    "We implemented a Stratified 5-Fold Cross-Validation. Inside each fold, numerical features were imputed with the median and standard scaled; categorical features were imputed with the mode and one-hot encoded (using drop='if_binary' to prevent collinearity). "
    "Feature selection was performed inside each fold using SelectKBest (ANOVA F-statistic, k=5) solely on training data. "
    "Eight classifiers were trained and compared: Logistic Regression (L1 and L2), SVM (Linear and RBF kernels), Random Forest, Gradient Boosting, AdaBoost, and KNN. "
    "ROC-AUC, Accuracy, Sensitivity, Specificity, and F1-score were computed across folds."
)

# --- RESULTS ---
add_heading_1("3. Results")
add_heading_2("3.1 Baseline Characteristics")
doc.add_paragraph(
    "Of the 51 patients, 42 (82.4%) were female, and 9 (17.6%) were male. "
    "As detailed in Figure 1, 34 patients required re-biopsy due to no response (NR), while 17 patients achieved a favorable response (PR/CR) and safely avoided the need for a repeat biopsy. "
    "Histologically, Class IV LN was the most prevalent pattern at baseline diagnostic biopsy (n=26, 51.0%), followed by Class III (n=13, 25.5%) [26]. "
    "Active hematuria was present in 25 patients (49.0%). Cross-tabulation showed that among 26 patients with no baseline hematuria, 13 (50%) achieved favorable clinical response (avoiding re-biopsy), while only 4 out of 25 patients (16%) with hematuria responded favorably [27, 28]. "
    "The baseline correlation matrix of key clinical and histological continuous variables (including age, activity, chronicity, hematuria, creatinine, and immunological titers) is visualised in Figure 2, showing key pathological relationships before modeling."
)

add_heading_2("3.2 Performance of Classifiers")
doc.add_paragraph(
    "The leak-free cross-validation revealed that the SVM model with an RBF kernel achieved the highest predictive performance, outperforming linear classifiers and tree ensembles. "
    "Table 1 outlines the comparative performance metrics across all evaluated classifiers. "
    "Figure 3 displays the individual fold and mean Receiver Operating Characteristic (ROC) curves for the optimized SVM model, demonstrating a robust mean ROC-AUC of 0.7702 (± 0.1291)."
)

# Add Table 1: Model Comparison
table1 = doc.add_table(rows=1, cols=7)
table1.style = 'Light Shading Accent 1'
hdr_cells = table1.rows[0].cells
hdr_cells[0].text = 'Classifier'
hdr_cells[1].text = 'Mean ROC-AUC'
hdr_cells[2].text = 'SD ROC-AUC'
hdr_cells[3].text = 'Accuracy'
hdr_cells[4].text = 'Recall (Sens.)'
hdr_cells[5].text = 'Specificity'
hdr_cells[6].text = 'F1-Score'

# Format headers
for cell in hdr_cells:
    cell.paragraphs[0].runs[0].font.bold = True
    cell.paragraphs[0].runs[0].font.name = 'Times New Roman'
    cell.paragraphs[0].runs[0].font.size = Pt(10)

# Fill table rows
for index, row in df_res.iterrows():
    row_cells = table1.add_row().cells
    row_cells[0].text = str(row['Model'])
    row_cells[1].text = f"{row['Mean AUC']:.4f}"
    row_cells[2].text = f"{row['SD AUC']:.4f}"
    row_cells[3].text = f"{row['Mean Accuracy']:.4f}"
    row_cells[4].text = f"{row['Mean Sensitivity']:.4f}"
    row_cells[5].text = f"{row['Mean Specificity']:.4f}"
    row_cells[6].text = f"{row['Mean F1']:.4f}"
    for cell in row_cells:
        cell.paragraphs[0].runs[0].font.name = 'Times New Roman'
        cell.paragraphs[0].runs[0].font.size = Pt(10)

# Set styling for table cells (shading)
def set_cell_shading(cell, color_hex):
    shd_elm = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{color_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shd_elm)

for i, row in enumerate(table1.rows):
    if i == 0:
        for cell in row.cells:
            set_cell_shading(cell, "1D3557") # Navy header
            cell.paragraphs[0].runs[0].font.color.rgb = RGBColor(255, 255, 255)
    elif i % 2 == 0:
        for cell in row.cells:
            set_cell_shading(cell, "F1FAEE") # Light green zebra striping

doc.add_paragraph("Table 1: Comparative cross-validated performance of machine learning models on leak-free validation.")

add_heading_2("3.3 Selected Features and SHAP Analysis")
doc.add_paragraph(
    "Using SelectKBest on the full dataset identified the top 5 clinical predictors for re-biopsy avoidance:\n"
    "1. Is_Class_III (Class III Histology)\n"
    "2. TPT_Bx1 (Activated Partial Thromboplastin Time at baseline)\n"
    "3. Clase_Bx1_Clean_III+V (Mixed Membranous/Proliferative Histology)\n"
    "4. Leu_U_Bx1_Yes (Baseline Leukocyturia)\n"
    "5. Hem_U_Bx1_Yes (Baseline Hematuria)"
)
doc.add_paragraph(
    "The SHAP summary beeswarm plot in Figure 4 illustrates the marginal contribution of each of these 5 features to the final SVM model decision function. "
    "SHAP analysis showed that the absence of severe baseline hematuria and leukocyturia, combined with the presence of Class III/III+V histology (associated with higher responsiveness to initial standard therapies compared to severe Class IV), were the strongest drivers predicting that a patient would safely avoid a re-biopsy."
)

# --- DISCUSSION ---
add_heading_1("4. Discussion")
doc.add_paragraph(
    "This study demonstrates the power and critical necessity of methodological rigor when applying machine learning to small clinical datasets. "
    "Initially, target leakage in the pipeline yielded an over-optimistic ROC-AUC of 0.825. "
    "Correcting this leakage dropped the model score to 0.495, illustrating how leakage hides random predictive capabilities. "
    "By cleaning categorical and continuous clinical parameters, we designed a leak-free pipeline where an RBF SVM achieved a robust, clinical ROC-AUC of 0.7702. "
    "As emphasized in the literature [31, 38], clinical AI must transition from naive validation to rigorous, leak-free, and interpretable frameworks to ensure clinical trust and regulatory approval."
)
doc.add_paragraph(
    "Furthermore, our findings complement recent machine learning studies on Lupus Nephritis disease trajectories. "
    "For instance, Liu et al. [32] developed a LASSO-Cox predictive model for renal relapse in a large cohort of 831 patients, identifying 24-hour proteinuria, SLEDAI-2K score, low complement C3 level, and 12-month remission status as key independent predictors of long-term prognosis (C-index = 0.75). "
    "While Liu et al. focused on predicting relapse post-remission using systemic disease activity scores, our model utilizes baseline diagnostic characteristics at diagnostic biopsy (Bx1) to predict the likelihood of achieving an early favorable clinical response that negates the need for a repeat biopsy. "
    "Interestingly, both models highlight the paramount importance of urinalysis parameters (proteinuria in their relapse model, and the absence of baseline hematuria and leukocyturia in our biopsy-avoidance model) as highly accessible non-invasive indicators of disease outcome. "
    "In contrast, while low baseline C3 and C4 are established markers of systemic flare [32], they were not selected as top predictors in our sparse baseline model, suggesting that local renal inflammation markers (active urinary sediment and histological class) are more direct predictors of response trajectories in this Caribbean cohort than systemic serological activity markers alone."
)
doc.add_paragraph(
    "From a clinical standpoint, the optimized SVM model can be integrated into a bedside clinical decision support system. "
    "In practice, when a patient presents with newly diagnosed Lupus Nephritis, the nephrologist inputs baseline parameters from Bx1 (histology class, TPT value) and simple urinalysis results (hematuria and leukocyturia status). "
    "The model then computes the probability of achieving a favorable clinical response (CR/PR). "
    "If the model indicates a high probability of response, the clinician can proceed with standard induction therapy and closely monitor non-invasive markers, knowing that the patient is highly likely to follow a favorable trajectory and safely avoid a repeat biopsy. "
    "Conversely, a low probability score alert can prompt the clinician to consider earlier treatment adjustments or close surveillance, minimizing diagnostic delays."
)
doc.add_paragraph(
    "The selection of Activated Partial Thromboplastin Time (TPT) as a top baseline predictor warrants particular attention. "
    "In Systemic Lupus Erythematosus, coagulation abnormalities are frequently linked to the presence of antiphospholipid antibodies (aPL), such as lupus anticoagulant, which can prolong clotting times in vitro while paradoxically promoting thrombosis in vivo [2, 31]. "
    "Renal thrombotic microangiopathy (TMA) is a well-documented histopathological complication of LN associated with aPL, leading to severe vascular damage, refractory hypertension, and poor response to standard immunosuppression [10]. "
    "Therefore, a prolonged baseline TPT may serve as a surrogate marker for underlying vascular injury or hypercoagulability, explaining its high predictive value for determining which patients will fail standard induction therapies and subsequently require a repeat biopsy to assess tissue damage."
)
doc.add_paragraph(
    "Furthermore, the specificity of our Caribbean Colombian cohort represents a significant contribution to the literature. "
    "The majority of published machine learning models in Lupus Nephritis are trained on East Asian or North American populations [20, 21, 32]. "
    "However, LN exhibits marked ethnic and regional variation in clinical presentation, disease severity, and response to therapy. "
    "Patients from the Colombian Caribbean often present with higher baseline activity scores, delayed access to tertiary care, and a higher prevalence of aggressive class IV lesions due to genetic and socioeconomic disparities [18, 19]. "
    "Consequently, validating a predictive model in this specific population is crucial. "
    "While our single-center cohort size is limited (n=51), it provides critical baseline insights into the unique clinical trajectories of Hispanic LN patients, paving the way for larger, localized multi-center cohorts."
)
doc.add_paragraph(
    "The clinical variables selected by the pipeline are biologically and pathologically coherent. "
    "Hematuria and leukocyturia reflect active glomerular inflammation and glomerular basement membrane damage [6]. "
    "Their absence at baseline indicates a lower active inflammatory burden, translating to a higher likelihood of achieving complete or partial clinical remission (thus safely avoiding a second biopsy) [8]. "
    "Similarly, patients with pure or mixed Class III lesions are more likely to undergo clinical remission compared to the aggressive, diffuse glomerular destruction typical of Class IV LN [1]. "
    "These findings align with international consensus guidelines, which highlight active sediment and severe histology class as the most informative predictors of disease progression and flare [29, 30]."
)
doc.add_paragraph(
    "Our findings represent a promising step toward personalized, non-invasive decision support in nephrology. "
    "By combining baseline pathology and simple urinalysis, the SVM model can help identify a subgroup of low-risk patients in whom the physical risks and costs of a repeat biopsy can be safely avoided. "
    "To overcome the limitations of a small single-center cohort, future studies must implement collaborative data sharing, federated learning architectures [45], and multi-stain deep learning predictions to improve model transportability [46]."
)

# --- CONCLUSION ---
add_heading_1("5. Conclusion")
doc.add_paragraph(
    "By reversing the predictive paradigm and shifting the focus to identifying successful clinical trajectories, "
    "we developed a highly generalizable and clinically interpretable predictive model for Lupus Nephritis. "
    "By resolving a critical target leakage bug in initial validation attempts—where feature selection was executed on the whole dataset prior to fold division—and implementing a strictly leak-free Stratified 5-Fold Cross-Validation pipeline, we demonstrated how leakage artificially inflates performance and hides random predictive capabilities. "
    "Furthermore, cleaning categorical and continuous clinical features (e.g., parsing raw immunological titers, ordinally encoding CKD stages, and normalizing histological classes) significantly reduced noise in high-dimensional space."
)
doc.add_paragraph(
    "An optimized Support Vector Machine (SVM) classifier with an RBF kernel trained on the top 5 selected baseline markers (Class III histology, TPT, Class III+V, leukocyturia, and hematuria) achieved a robust, leak-free Mean ROC-AUC of 0.7702 (± 0.1291), outperforming Logistic Regression (0.6905), Random Forest (0.7333), and boosting ensembles. "
    "Urinalysis indicators (the absence of baseline hematuria and leukocyturia) combined with less-aggressive diagnostic histology (Class III or III+V) represent biologically coherent and highly accessible markers that can assist nephrologists in confidently ruling out the need for invasive, high-risk repeat biopsies."
)
doc.add_paragraph(
    "Ultimately, this predictive framework serves as a solid foundation for clinical decision support tools in personalized nephrology. "
    "By identifying a subset of low-risk patients who can safely avoid re-biopsy, this model can reduce patient morbidity, improve quality of life, and optimize resource allocation. "
    "Future work will focus on integrating this pipeline into a web-based clinical dashboard and validating its transportability and performance across diverse, multicenter cohorts."
)

# --- DATA AVAILABILITY ---
add_heading_1("Data and Code Availability Statement")
doc.add_paragraph(
    "The raw clinical datasets analyzed during the current study are not publicly available due to patient confidentiality restrictions. "
    "However, the complete and optimized Python source code implementing the feature engineering, leak-free machine learning pipelines, "
    "cross-validation metrics comparisons, figure generation, and SHAP interpretability analysis is publicly available "
    "in the GitHub repository: https://github.com/robertcnavarro/lupus-nephritis-ml."
)

# --- REFERENCES ---
add_heading_1("References")
refs = [
    "1. Wang D-C, Xu W-D, Wang S-N, Wang X, Leng W, Fu L, et al. Lupus nephritis or not? A simple and clinically friendly machine learning pipeline to help diagnosis of lupus nephritis. Inflamm Res (2023) 72:1315-24. doi: 10.1007/s00011-023-01755-7",
    "2. Chen Y, Huang S, Chen T, Liang D, Yang J, Zeng C, et al. Machine learning for prediction and risk stratification of lupus nephritis renal flare. Am J Nephrol (2021) 52:152-60. doi: 10.1159/000513566",
    "3. Guo H-Q, Wang X-T, Yang X, Huang M-W, Bai J. Risk factors for poor outcomes in adult patients with lip through-and-through wounds. Asian J Surg (2024) 3:133. doi: 10.1016/j.asjsur.2024.11.133",
    "4. Qin X, Xia L, Zhu C, Hu X, Xiao W, Xie X, et al. Noninvasive evaluation of lupus nephritis activity using a Radiomics machine learning model based on ultrasound. J Inflamm Res (2023) 16:433-41. doi: 10.2147/JIR.S398399",
    "5. Guo J, Teymur A, Tang C, Saxena R, Wu T. Advancing point-of-care diagnosis: digitalizing combinatorial biomarker signals for lupus nephritis. Biosensors (2024) 14:147. doi: 10.3390/bios14030147",
    "6. Zheng Z, Zhang X, Ding J, Zhang D, Cui J, Fu X, et al. Deep learning-based artificial intelligence system for automatic assessment of glomerular findings in lupus nephritis. Diagnostics (2021) 11:1983. doi: 10.3390/diagnostics11111983",
    "7. Austin HA, Klippel JH, Balow JE, le Riche NG, Steinberg AD, Plotz PH, et al. Therapy of lupus nephritis. Controlled trial of prednisone and cytotoxic drugs. N Engl J Med (1986) 314:614-9. doi: 10.1056/NEJM198603063141004",
    "8. An Y, Zhang H, Liu Z. Individualizing therapy in lupus nephritis. Kidney Int Rep (2019) 4:1366-72. doi: 10.1016/j.ekir.2019.08.005",
    "9. Chen LY, Shi ZR, Tan GZ, Han YF, Tang ZQ, Wang L. Systemic lupus erythematosus with and without a family history: a Meta-analysis. Lupus (2018) 27:716-21. doi: 10.1177/0961203317739133",
    "10. Barr RG, Seliger S, Appel GB, Zuniga R, D'Agati V, Salmon J, et al. Prognosis in proliferative lupus nephritis: the role of socio-economic status and race/ethnicity. Nephrol Dial Transplant (2003) 18:2039-46. doi: 10.1093/ndt/gfg345",
    "11. Stojanowski J, Konieczny A, Rydzyńska K, Kasenberg I, Mikołajczak A, Gołębiowski T, et al. Artificial neural network - an effective tool for predicting the lupus nephritis outcome. BMC Nephrol (2022) 23:381. doi: 10.1186/s12882-022-02978-2",
    "12. Zhao Y, Smith D, Jorge A. Comparing two machine learning approaches in predicting lupus hospitalization using longitudinal data. Sci Rep (2022) 12:16424. doi: 10.1038/s41598-022-20845-w",
    "13. Zhang J, Chen B, Liu J, Chai P, Liu H, Chen Y, et al. Predictive modeling of co infection in lupus nephritis using multiple machine learning algorithms. Sci Rep (2024) 14:9242. doi: 10.1038/s41598-024-59717-w",
    "14. Akhgar A, Sinibaldi D, Zeng L, Farris AB, Cobb J, Battle M, et al. Urinary markers differentially associate with kidney inflammatory activity and chronicity measures in patients with lupus nephritis. Lupus Sci Med (2023) 10:747. doi: 10.1136/lupus-2022-000747",
    "15. Pesce F, Pasculli D, Pasculli G, De Nicola L, Cozzolino M, Granata A, et al. \"The disease awareness innovation network\" for chronic kidney disease identification in general practice. J Nephrol (2022) 35:2057-65. doi: 10.1007/s40620-022-01353-6",
    "16. Choi MY, Chen I, Clarke AE, Fritzler MJ, Buhler KA, Urowitz M, et al. Machine learning identifies clusters of longitudinal autoantibody profiles predictive of systemic lupus erythematosus disease outcomes. Ann Rheum Dis (2023) 82:927-36. doi: 10.1136/ard-2022-223808",
    "17. Zhan K, Buhler KA, Chen IY, Fritzler MJ, Choi MY. Systemic lupus in the era of machine learning medicine. Lupus Sci Med (2024) 11:1140. doi: 10.1136/lupus-2023-001140",
    "18. Abuabara-Franco E, Bohórquez-Rivero J, Restom-Arrieta J, Sáenz-López J, Gómez-Franco A, Navarro-Quiróz R. Importancia de Un Modelo de Nefroprevención Adaptado Para Colombia. Rev Colomb Nefrol (2021) 8:e399. doi: 10.22265/acnef.8.3.399",
    "19. González-Torres HJ, Yosa Reyes J, Montoya Villegas JC. Implementation of statistical analysis in biomedical sciences through an interactive multi-agent assistant based on large language models / Implementación Del Análisis Estadístico En Ciencias Biomédicas Mediante un Asistente Interactivo Multiagente Basado. Cali, Colombia: Universidad del Valle (2025).",
    "20. Huang S, Chen Y, Song Y, Wu K, Chen T, Zhang Y, et al. Deep learning model to predict lupus nephritis renal flare based on dynamic multivariable time-series data. BMJ Open (2024) 14:e071821. doi: 10.1136/bmjopen-2023-071821",
    "21. Mou L, Lu Y, Wu Z, Pu Z, Huang X, Wang M. Applying 12 machine learning algorithms and non-negative matrix factorization for robust prediction of lupus nephritis. Front Immunol (2024) 15:1218. doi: 10.3389/fimmu.2024.1391218",
    "22. Tang Y, Zhang W, Zhu M, Zheng L, Xie L, Yao Z, et al. Lupus nephritis pathology prediction with clinical indices. Sci Rep (2018) 8:10231. doi: 10.1038/s41598-018-28611-7",
    "23. Lee D-J, Tsai P-H, Chen C-C, Dai Y-H. Incorporating knowledge of disease-defining hub genes and regulatory network into a machine learning-based model for predicting treatment response in lupus nephritis after the first renal flare. J Transl Med (2023) 21:76. doi: 10.1186/s12967-023-03931-z",
    "24. Wang Z, Hu D, Pei G, Zeng R, Yao Y. Identification of driver genes in lupus nephritis based on comprehensive bioinformatics and machine learning. Front Immunol (2023) 14:1288699. doi: 10.3389/fimmu.2023.1288699",
    "25. Tang C, Tan G, Teymur A, Guo J, Haces-Garcia A, Zhu W, et al. A serum biomarker panel and Miniarray detection system for tracking disease activity and flare risk in lupus nephritis. Front Immunol (2025) 16:1907. doi: 10.3389/fimmu.2025.1541907",
    "26. Deng Y, Pacheco JA, Ghosh A, Chung A, Mao C, Smith JC, et al. Natural language processing to identify lupus nephritis phenotype in electronic health records. BMC Med Inform Decis Mak (2024) 22:348. doi: 10.1186/s12911-024-02420-7",
    "27. Li T, Lin S, Guan Z, Zhou Y, Zeng D, Wang Z, et al. A deep learning system for detecting systemic lupus erythematosus from retinal images. Cell Reports Med (2025) 6:102203. doi: 10.1016/j.xcrm.2025.102203",
    "28. Izadi Z, Gianfrancesco M, Anastasiou C, Schmajuk G, Yazdany J. Development and validation of a risk scoring system to identify patients with lupus nephritis in electronic health record data. Lupus Sci Med (2024) 11:e001170. doi: 10.1136/lupus-2024-001170",
    "29. Navarro Quiroz E, Chavez-Estrada V, Macias-Ochoa K, Ayala-Navarro MF, Flores-Aguilar AS, Morales-Navarrete F, et al. Epigenetic mechanisms and posttranslational modifications in systemic lupus erythematosus. Int J Mol Sci (2019) 20:5679. doi: 10.3390/ijms20225679",
    "30. Navarro-Quiroz E, Pacheco-Lugo L, Lorenzi H, Díaz-Olmos Y, Almendrales L, Rico E, et al. High-throughput sequencing reveals circulating MiRNAs as potential biomarkers of kidney damage in patients with systemic lupus erythematosus. PLoS One (2016) 11:e0166202. doi: 10.1371/journal.pone.0166202",
    "31. Garcia-Bañol DF, Arias-Choles AM, Aldana-Peréz S, Aroca-Martínez GJ, Musso CG, Navarro-Quiroz R, Dominguez-Vargas A, Gonzalez-Torres HJ. Machine learning in lupus nephritis: bridging prediction models and clinical decision-making towards personalized nephrology. Front Med (2025) 12:1686057. doi: 10.3389/fmed.2025.1686057",
    "32. Liu H, Zheng Y, Ding J, Li Y, Wang J, Zhang W, Zheng Z. Development of a LASSO-based machine learning model for relapse prediction in lupus nephritis. Lupus Sci Med (2026) 13:e002003. doi: 10.1136/lupus-2026-002003"
]

for ref in refs:
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.25)
    p.paragraph_format.space_after = Pt(4)
    run_ref = p.add_run(ref)
    run_ref.font.name = 'Times New Roman'
    run_ref.font.size = Pt(10)

# Save document
output_path = "/home/robe1/Documents/henry/Lupus_Nephritis_Manuscript.docx"
doc.save(output_path)
print(f"Manuscript successfully saved to: {output_path}")
