from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, balanced_accuracy_score, classification_report

def get_svm_pipeline(random_state=42):
    """Returns an SVM pipeline with StandardScaler."""
    return Pipeline([
        ('scaler', StandardScaler()),
        ('svm', SVC(probability=True, random_state=random_state)) # probability=True for predict_proba
    ])

def get_svm_grid_search(pipeline, cv_splits=5, random_state=42):
    """Returns a GridSearchCV object for the SVM pipeline."""
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    param_grid = {
        'svm__kernel': ['rbf', 'linear'],
        'svm__C': [0.1, 1, 10],
        'svm__gamma': ['scale', 'auto']
    }
    return GridSearchCV(pipeline, param_grid, cv=cv, scoring='f1_macro', n_jobs=-1)

def evaluate_model(model, X_test, y_test, target_names=None):
    """Evaluates the model and returns metrics."""
    y_pred = model.predict(X_test)
    metrics = {
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred, average='macro'),
        'Recall': recall_score(y_test, y_pred, average='macro'),
        'Macro F1': f1_score(y_test, y_pred, average='macro'),
        'Balanced Accuracy': balanced_accuracy_score(y_test, y_pred)
    }
    report = classification_report(y_test, y_pred, target_names=target_names, output_dict=True)
    return metrics, report
