import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import StackingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from lime.lime_tabular import LimeTabularExplainer
import webbrowser

def create_stacking_classifier():
    base_models=[
        ('dt',DecisionTreeClassifier()),
        ('svm',SVC(probability=True)),
        ('lr',LogisticRegression(max_iter=1000)),
    ]
    meta_model=LogisticRegression()
    model=StackingClassifier(
        estimators=base_models,
        final_estimator=meta_model
    )
    return model

def create_pipeline():
    return Pipeline(steps=[
        ('imputer',SimpleImputer(strategy='mean')),
        ('scaler',StandardScaler()),
        ('model',create_stacking_classifier())
    ])

if __name__ == "__main__":
    data=pd.read_csv("final_dataset1.csv")
    X=data.drop("Label",axis=1)
    # Convert everything to numeric safely
    X = X.apply(pd.to_numeric, errors='coerce')
    # Replace inf with NaN
    X = X.replace([np.inf, -np.inf], np.nan)
    # Fill missing values
    X = X.fillna(X.mean())
    X = np.log1p(np.abs(X))
    y=data["Label"]
    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
    model=create_stacking_classifier()
    model.fit(X_train,y_train)
    y_pred=model.predict(X_test)
    accuracy=accuracy_score(y_test,y_pred)
    print(f"Accuracy:{accuracy}")
    
    # A2
    pipeline=create_pipeline()
    pipeline.fit(X_train,y_train)
    y_pred1=pipeline.predict(X_test)
    accuracy=accuracy_score(y_test,y_pred1)
    print(f"Pipeline Accuracy:{accuracy}")
    
    # A3
    explainer=LimeTabularExplainer(
        training_data=np.array(X_train),
        feature_names=X.columns.tolist(),
        class_names=["class 0","class 1"],
        mode='classification'
    )
    i=0
    exp=explainer.explain_instance(
        X_test.iloc[i].values,
        pipeline.predict_proba
    )
    exp.save_to_file("lime_explanation.html")
    webbrowser.open("lime_explanation.html")