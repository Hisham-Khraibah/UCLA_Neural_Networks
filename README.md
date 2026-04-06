# ucla_admission_neural_network
This app has been built using Streamlit and deployed with Streamlit Community Cloud.

https://khra0005-ucla-neural-networks.streamlit.app/

This application predicts whether a student has a high chance of admission based on academic and profile characteristics using supervised machine learning (Neural Network). The goal is to help understand the key factors influencing graduate admissions.

## Features
* User-friendly interface powered by Streamlit.
* Input form to enter student details such as GRE score, TOEFL score, CGPA, etc.
* Predicts whether a student has a high admission chance.
* Visualizations including:

  * Correlation heatmap
  * GRE vs TOEFL scatter plot
  * Feature distribution (before and after scaling)
  * Neural network loss curve
  * Confusion matrix
* Model and scaler saved for reuse.

## Dataset
The application uses the **UCLA Graduate Admission Dataset**, which includes the following features:

* Serial_No (removed during preprocessing)
* GRE_Score
* TOEFL_Score
* University_Rating
* SOP
* LOR
* CGPA
* Research
* Admit_Chance

These features are used to predict admission outcomes.

## Machine Learning Approach
* **Algorithm Used:** Neural Network (MLPClassifier)
* **Preprocessing:**
  * Missing value handling
  * One-hot encoding for categorical variables (University_Rating, Research)
  * Feature scaling using MinMaxScaler
* **Target Transformation:**
  * Admit_Chance converted to binary:
    * 1 → High chance (>= 0.8)
    * 0 → Low chance (< 0.8)
* **Evaluation:**
  * Accuracy Score
  * Confusion Matrix

## Project Structure
```
src/
│
├── data/
│   └── make_dataset.py
│
├── features/
│   └── build_features.py
│
├── models/
│   ├── train_model.py
│   └── predict_model.py
│
├── visualization/
│   └── visualize.py
│
main.py
streamlit.py
requirements.txt
```

## Technologies Used
* **Streamlit**: For building the web application.
* **Scikit-learn**: For Neural Network modeling and evaluation.
* **Pandas** and **NumPy**: For data preprocessing.
* **Matplotlib** and **Seaborn**: For data visualization.

## How to Run the Project
### 1. Install dependencies
`pip install -r requirements.txt`

### 2. Run the pipeline
`python main.py`

### 3. Run the Streamlit app
`python -m streamlit run streamlit.py`

## Output
* Trained model saved as:
  `models/NNmodel.pkl`
* Scaler saved as:
  `models/scaler.pkl`
* Visualizations displayed during execution
