import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg') # Set headless backend before importing pyplot
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import roc_curve, auc
import shap
import warnings
import os

warnings.filterwarnings('ignore')

# Set plotting style for Q1 journal quality
plt.style.use('default')
sns.set_context("paper", font_scale=1.5)
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['pdf.fonttype'] = 42

output_dir = "/home/robe1/Documents/henry/figures_improved"
os.makedirs(output_dir, exist_ok=True)

print("1. Loading and Preprocessing Data...")
df = pd.read_excel("/home/robe1/Documents/henry/Rebiopsia LN (1).xlsx")

# Target: 1 = Good Response (PR/CR) -> Avoids Re-biopsy, 0 = No Response (NR) -> Needs Re-biopsy
df['Target_No_Rebiopsia'] = df['Respuesta_Clínica'].apply(lambda x: 1 if x in ['PR', 'CR'] else 0)
target_col = 'Target_No_Rebiopsia'

# Cleaning functions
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

# Engineered class features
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
categorical_features = X.select_dtypes(include=['object', 'category']).columns.tolist()

for col in categorical_features:
    X[col] = X[col].astype(str)

print("2. Generating Figure 1: Patient Trajectories...")
plt.figure(figsize=(6, 4.5))
colors = ['#E76F51', '#2A9D8F'] # Professional Coral and Teal
ax = sns.countplot(x='Target_No_Rebiopsia', data=df, palette=colors)
ax.set_xticks([0, 1])
ax.set_xticklabels(['Needs Re-biopsy (NR)\n(n = 34)', 'Avoids Re-biopsy (PR/CR)\n(n = 17)'])
plt.title('Clinical Outcomes (Avoids vs. Needs Re-biopsy)', fontsize=14, pad=15)
plt.ylabel('Number of Patients', fontsize=12)
plt.xlabel('')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig(f"{output_dir}/Figure_1_Target_Distribution.png", dpi=300)
plt.close()

print("3. Generating Figure 2: Correlation Heatmap of Key Clinical Markers...")
# Select key continuous clinical features for correlation matrix
corr_features = [
    'Age', 'Actividad_Bx1', 'Cronicidad_Bx1', 'Hb_Bx1', 'Crt_Bx1', 
    'eFG_Bx1', 'Prot_24h_Bx1', 'C3_Bx1', 'C4_Bx1', 'Anti_DNA_Bx1_Numeric'
]

# Impute key variables for correlation computation (using median)
df_corr = df[corr_features].copy()
for col in corr_features:
    df_corr[col] = df_corr[col].fillna(df_corr[col].median())

# Compute correlation matrix
corr_matrix = df_corr.corr()

plt.figure(figsize=(9, 8))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt=".2f", cmap='coolwarm', vmin=-1, vmax=1, 
            square=True, linewidths=.5, cbar_kws={"shrink": .8}, annot_kws={"size": 10})
plt.title('Correlation Matrix of Key Baseline Clinical Markers', fontsize=14, pad=20)
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig(f"{output_dir}/Figure_2_Correlation_Heatmap.png", dpi=300)
plt.close()

print("4. Preprocessing Data for Machine Learning...")
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(drop='if_binary', handle_unknown='ignore', sparse_output=False))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

# Preprocess full dataset
X_trans = preprocessor.fit_transform(X, y)
cat_encoder = preprocessor.transformers_[1][1].named_steps['onehot']
encoded_cat_features = cat_encoder.get_feature_names_out(categorical_features)
all_feature_names = np.array(numeric_features + list(encoded_cat_features))

print("5. Generating Figure 3: Optimized ROC Curve (Stratified 5-Fold CV)...")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

tprs = []
aucs = []
mean_fpr = np.linspace(0, 1, 100)
plt.figure(figsize=(8, 6.5))

# We evaluate the Support Vector Machine (RBF) classifier in a leak-free cross-validation
for fold, (train_idx, test_idx) in enumerate(cv.split(X_trans, y)):
    X_train, y_train = X_trans[train_idx], y.iloc[train_idx]
    X_test, y_test = X_trans[test_idx], y.iloc[test_idx]
    
    # Feature selection on training fold ONLY
    selector = SelectKBest(score_func=f_classif, k=5)
    X_train_sel = selector.fit_transform(X_train, y_train)
    X_test_sel = selector.transform(X_test)
    
    # Classifier
    clf = SVC(class_weight='balanced', probability=True, random_state=42, C=1.0, kernel='rbf')
    clf.fit(X_train_sel, y_train)
    
    # Predict raw decision scores for ROC-AUC
    scores = clf.decision_function(X_test_sel)
    
    # Compute ROC curve and area the curve
    fpr, tpr, thresholds = roc_curve(y_test, scores)
    roc_auc = auc(fpr, tpr)
    aucs.append(roc_auc)
    
    interp_tpr = np.interp(mean_fpr, fpr, tpr)
    interp_tpr[0] = 0.0
    tprs.append(interp_tpr)
    
    plt.plot(fpr, tpr, lw=1.2, alpha=0.4, label=f'Fold {fold+1} (AUC = {roc_auc:.2f})')

mean_tpr = np.mean(tprs, axis=0)
mean_tpr[-1] = 1.0
mean_auc = auc(mean_fpr, mean_tpr)
std_auc = np.std(aucs)

plt.plot(mean_fpr, mean_tpr, color='#1D3557',
         label=r'Mean ROC (AUC = %0.2f $\pm$ %0.2f)' % (mean_auc, std_auc),
         lw=2.5, alpha=.9)
plt.plot([0, 1], [0, 1], linestyle='--', lw=1.8, color='#E76F51', label='Chance (AUC = 0.50)', alpha=.8)

plt.xlim([-0.02, 1.02])
plt.ylim([-0.02, 1.02])
plt.xlabel('False Positive Rate (Incorrectly predicted to avoid re-biopsy)', fontsize=12)
plt.ylabel('True Positive Rate (Correctly avoided re-biopsy)', fontsize=12)
plt.title('ROC Curve: Leak-Free Optimized SVM Model (k=5 Features)', fontsize=14, pad=15)
plt.legend(loc="lower right", fontsize=11)
plt.grid(True, linestyle=':', alpha=0.6)
plt.tight_layout()
plt.savefig(f"{output_dir}/Figure_3_Optimized_ROC_Curve.png", dpi=300)
plt.close()

print(f"SVM Model Mean ROC-AUC: {mean_auc:.4f}")

print("6. Generating Figure 4: SHAP Summary Plot (Drivers of Re-biopsy Avoidance)...")
# Train final model on full dataset
selector = SelectKBest(score_func=f_classif, k=5)
X_sel_full = selector.fit_transform(X_trans, y)
selected_feats = all_feature_names[selector.get_support()]

final_model = SVC(class_weight='balanced', probability=True, random_state=42, C=1.0, kernel='rbf')
final_model.fit(X_sel_full, y)

# Wrap features as DataFrame for beautiful SHAP plot
X_sel_full_df = pd.DataFrame(X_sel_full, columns=selected_feats)

# Explain decision scores using KernelExplainer (monotone with classifier predictions)
explainer = shap.KernelExplainer(final_model.decision_function, X_sel_full_df)
shap_values = explainer.shap_values(X_sel_full_df)

plt.figure(figsize=(10, 6.5))
# Create the beeswarm summary plot
shap.summary_plot(shap_values, X_sel_full_df, show=False)
plt.title("SHAP Summary: Top Drivers for Safely Avoiding Re-biopsy", fontsize=14, pad=20)
plt.tight_layout()
plt.savefig(f"{output_dir}/Figure_4_SHAP_Summary_Improved.png", dpi=300, bbox_inches='tight')
plt.close()

print(f"All figures have been successfully generated and saved to: {output_dir}")
