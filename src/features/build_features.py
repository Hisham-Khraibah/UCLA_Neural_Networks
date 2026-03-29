import pandas as pd

# create dummy features
def create_dummy_vars(df):
    
    try:
        # Convert 'University_Rating' and 'Research' into categorical variables
        df['University_Rating'] = df['University_Rating'].astype('object')
        df['Research'] = df['Research'].astype('object')

        # Create dummy variables for categorical variables
        df = pd.get_dummies(df, columns=['University_Rating', 'Research'], dtype=int)

        # store the processed dataset in data/processed
        df.to_csv('data/processed/Processed_Admission_Dataset.csv', index=None)

        # Separate the input features and target variable
        X = df.drop('Admit_Chance', axis=1)
        y = df['Admit_Chance']

        return X, y

    except Exception as e:
        print("Error while creating dummy variables:", e)