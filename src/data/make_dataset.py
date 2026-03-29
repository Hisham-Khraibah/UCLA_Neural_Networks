import pandas as pd

def load_and_preprocess_data(data_path):
    
    try:
        # Import the data from 'Admission.csv'
        df = pd.read_csv(data_path)

        # Convert target variable into binary classification
        # 1 = Admit (>= 0.8), 0 = Not Admit (< 0.8)
        df['Admit_Chance'] = (df['Admit_Chance'] >= 0.8).astype(int)

        # Drop 'Serial_No' as it is just an ID column
        df = df.drop('Serial_No', axis=1)

        return df

    except Exception as e:
        print("Error while loading and preprocessing data:", e)