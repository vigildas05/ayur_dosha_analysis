import os, json, joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

# 1) Load dataset
CSV_PATH = 'Updated_Prakriti_With_Features.csv'   # adjust if needed
df = pd.read_csv(CSV_PATH)

print("Dataset shape:", df.shape)
print("Dosha distribution:\n", df['Dosha'].value_counts())

# 2) Split features and labels
y = df['Dosha'].astype(str)
X = df.drop(columns=['Dosha'])

# 3) Identify categorical and numeric columns
cat_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
num_cols = X.select_dtypes(include=[np.number]).columns.tolist()

# 4) Train/test split (stratify keeps class balance)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 5) Preprocessing
cat_imputer = SimpleImputer(strategy='most_frequent')
num_imputer = SimpleImputer(strategy='median')

preprocessor = ColumnTransformer(transformers=[
    ('cat', Pipeline([
        ('impute', cat_imputer),
        ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ]), cat_cols),
    ('num', Pipeline([
        ('impute', num_imputer)
    ]), num_cols)
], remainder='drop')

# 6) RandomForest (lightweight)
rf = RandomForestClassifier(
    n_estimators=100,      # 100 trees
    max_depth=6,           # each tree depth max 6
    min_samples_leaf=2,    # helps generalization
    n_jobs=-1,
    random_state=42,
    class_weight='balanced'
)

pipeline = Pipeline(steps=[('preprocess', preprocessor),
                           ('classifier', rf)])

# 7) Train
print("\nTraining RandomForest...")
pipeline.fit(X_train, y_train)
print("Training complete.")

# 8) Evaluate
y_pred = pipeline.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\nTest Accuracy: {acc:.3f}\n")
print("Classification report:\n", classification_report(y_test, y_pred))

# 9) Confusion matrix
cm = confusion_matrix(y_test, y_pred, labels=pipeline.classes_)
print("Confusion matrix:\n", pd.DataFrame(cm, index=pipeline.classes_, columns=pipeline.classes_))

# 10) Save model & metadata
MODEL_OUT = 'rf_model.pkl'
joblib.dump(pipeline, MODEL_OUT, compress=3)
print(f"Saved model to {MODEL_OUT} ({os.path.getsize(MODEL_OUT)/1024:.1f} KB)")

meta = {'classes': pipeline.classes_.tolist()}
with open('rf_metadata.json', 'w') as fh:
    json.dump(meta, fh)
print("Saved metadata to rf_metadata.json")
