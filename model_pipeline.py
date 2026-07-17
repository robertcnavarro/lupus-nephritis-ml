import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score, confusion_matrix, roc_auc_score
from sklearn.base import clone
import warnings

warnings.filterwarnings('ignore')

print("1. Loading Data...")
df = pd.read_excel("/home/robe1/Documents/henry/Rebiopsia LN (1).xlsx")

# Ensure the date columns are in datetime format
df['Date_Bx1'] = pd.to_datetime(df['Date_Bx1'], errors='coerce', dayfirst=True)
df['Date_Bx2'] = pd.to_datetime(df['Date_Bx2'], errors='coerce', dayfirst=True)

print("2. Defining Target Variable (Favorable Clinical Trajectory)...")
# Target = 1 (Avoids Rebiopsy / Favorable Response: PR or CR)
# Target = 0 (Requires Rebiopsy / No Response: NR)
df['Target_No_Rebiopsia'] = df['Respuesta_Clínica'].apply(lambda x: 1 if x in ['PR', 'CR'] else 0)
target_col = 'Target_No_Rebiopsia'
print(f"Target distribution:\n{df[target_col].value_counts()}")

print("\n3. Feature Cleaning & Engineering...")

# Function to clean Clase_Bx1
def clean_class(val):
    if pd.isna(val):
        return 'Unknown'
    val = str(val).strip()
    val = val.replace('IIII', 'IV')
    val = val.replace(' ', '')
    return val

# Function to parse string titers like '1/160,' or '1/10' into numeric denominators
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

# Function to ordinally encode ERC stages
def clean_erc(val):
    if pd.isna(val):
        return np.nan
    val = str(val).strip()
    mapping = {'1': 1.0, '2': 2.0, '3A': 3.0, '3B': 4.0, '4': 5.0, '5': 6.0}
    try:
        return mapping.get(val, float(val))
    except ValueError:
        return np.nan

# Apply cleaning
df['Clase_Bx1_Clean'] = df['Clase_Bx1'].apply(clean_class)
df['Anti_DNA_Bx1_Numeric'] = df['Anti_DNA_Bx1'].apply(parse_anti_dna)
df['Estadio_ERC_Bx1_Numeric'] = df['Estadio_ERC_Bx1'].apply(clean_erc)

# Engineer class grouping variables
df['Is_Class_IV'] = df['Clase_Bx1_Clean'].apply(lambda x: 1 if 'IV' in x else 0)
df['Is_Class_III'] = df['Clase_Bx1_Clean'].apply(lambda x: 1 if 'III' in x else 0)
df['Is_Class_V'] = df['Clase_Bx1_Clean'].apply(lambda x: 1 if 'V' in x else 0)

# Define baseline features to use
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

print(f"Numerical features ({len(numeric_features)}): {numeric_features}")
print(f"Categorical features ({len(categorical_features)}): {categorical_features}")

print("\n4. Preprocessing Pipeline...")
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# Use drop='if_binary' to prevent dummy variable trap and reduce collinearity
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(drop='if_binary', handle_unknown='ignore', sparse_output=False))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

# Fit preprocessor on full data to identify all feature names after encoding
preprocessor.fit(X)
cat_encoder = preprocessor.transformers_[1][1].named_steps['onehot']
encoded_cat_features = cat_encoder.get_feature_names_out(categorical_features)
all_feature_names = np.array(numeric_features + list(encoded_cat_features))

print("\n5. Model Training & Cross-Validation (Strictly Leak-Free)...")
# Stratified 5-Fold CV
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Models to evaluate
models = {
    'Support Vector Machine (RBF)': SVC(class_weight='balanced', probability=True, random_state=42, C=1.0, kernel='rbf'),
    'Logistic Regression (L2)': LogisticRegression(class_weight='balanced', random_state=42, C=10.0, penalty='l2', max_iter=1000)
}

for name, clf in models.items():
    print(f"\n--- Evaluating {name} ---")
    accs, sens, specs, f1s, aucs = [], [], [], [], []
    
    for fold, (train_idx, test_idx) in enumerate(cv.split(X, y)):
        X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
        X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]
        
        # Clone estimators to reset state and prevent leakage/mutation
        prep = clone(preprocessor)
        selector = SelectKBest(score_func=f_classif, k=5)
        fold_clf = clone(clf)
        
        # Preprocessing on train fold
        X_train_trans = prep.fit_transform(X_train, y_train)
        X_test_trans = prep.transform(X_test)
        
        # Feature Selection on train fold ONLY
        X_train_sel = selector.fit_transform(X_train_trans, y_train)
        X_test_sel = selector.transform(X_test_trans)
        
        # Train classifier
        fold_clf.fit(X_train_sel, y_train)
        
        # Predict class labels for Accuracy/F1
        preds = fold_clf.predict(X_test_sel)
        
        # Predict raw scores for ROC-AUC
        if hasattr(fold_clf, "decision_function"):
            scores = fold_clf.decision_function(X_test_sel)
        else:
            scores = fold_clf.predict_proba(X_test_sel)[:, 1]
        
        # Metrics
        accs.append(accuracy_score(y_test, preds))
        sens.append(recall_score(y_test, preds))
        
        tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()
        specs.append(tn / (tn + fp))
        
        f1s.append(f1_score(y_test, preds))
        aucs.append(roc_auc_score(y_test, scores))
        
    print(f"Mean ROC-AUC: {np.mean(aucs):.4f} (+/- {np.std(aucs):.4f})")
    print(f"Mean Accuracy: {np.mean(accs):.4f} (+/- {np.std(accs):.4f})")
    print(f"Mean Sensitivity (Recall): {np.mean(sens):.4f} (+/- {np.std(sens):.4f})")
    print(f"Mean Specificity: {np.mean(specs):.4f} (+/- {np.std(specs):.4f})")
    print(f"Mean F1-score: {np.mean(f1s):.4f} (+/- {np.std(f1s):.4f})")

print("\n6. Training Final Models on full dataset...")
# Preprocess the entire dataset
X_trans = preprocessor.fit_transform(X, y)
selector = SelectKBest(score_func=f_classif, k=5)
X_sel = selector.fit_transform(X_trans, y)

selected_features = all_feature_names[selector.get_support()]
print(f"Top 5 Selected Features: {selected_features}")

# Train the SVM model
svm_final = models['Support Vector Machine (RBF)']
svm_final.fit(X_sel, y)

# Train the Logistic Regression model
lr_final = models['Logistic Regression (L2)']
lr_final.fit(X_sel, y)

print("\n7. Extracting Feature Importance (Logistic Regression Coefficients)...")
coefficients = lr_final.coef_[0]

feat_imp = pd.DataFrame({
    'Feature': selected_features,
    'Coefficient': coefficients,
    'Abs_Coefficient': np.abs(coefficients)
}).sort_values(by='Abs_Coefficient', ascending=False)

print(feat_imp.to_string(index=False))

# Save feature importance
feat_imp.to_csv("/home/robe1/Documents/henry/feature_importance.csv", index=False)
print("\nFeature importance saved to feature_importance.csv")
