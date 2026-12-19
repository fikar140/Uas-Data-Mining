# prediksi-titanic

Aplikasi Streamlit untuk memprediksi keselamatan penumpang Titanic (UAS Data Mining), dengan halaman Prediksi, EDA, dan Tentang Model.

## Dataset
Titanic, 891 penumpang. Target: `Survived`. Fitur: Pclass, Sex, Age, SibSp, Parch, Fare, Embarked, serta FamilySize, IsAlone, dan Title (dari kolom Name).

## Model
Dua model dibandingkan: Logistic Regression dan Random Forest (GridSearchCV 5-fold, scoring F1). Pipeline: imputasi, StandardScaler, OneHotEncoder, lalu model. Model yang diserialisasi: Logistic Regression.
Data uji (20%, stratified): Accuracy 0,8547; Precision 0,8413; Recall 0,7681; F1 0,8030; ROC-AUC 0,8791.

## Menjalankan
```
pip install -r requirements.txt
streamlit run titanic_app.py
```

## Catatan
Versi `scikit-learn` pada `requirements.txt` harus sama dengan versi saat model disimpan (1.6.1). Gunakan Python 3.12 saat deploy.
File: `titanic_app.py`, `model_titanic_pipeline.pkl`, `titanic.csv`, `requirements.txt`.
