import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
import os

def load_data(path):
    df = pd.read_csv(path)
    return df

def preprocess(df):
    df = df.dropna()

    numeric_cols = ['AGE']
    categorical_cols = ['GENDER', 'SMOKING', 'YELLOW_FINGERS', 'ANXIETY', 'PEER_PRESSURE',
                        'CHRONIC_DISEASE', 'FATIGUE', 'ALLERGY', 'WHEEZING', 'ALCOHOL_CONSUMING',
                        'COUGHING', 'SHORTNESS_OF_BREATH', 'SWALLOWING_DIFFICULTY', 'CHEST_PAIN']

    df['AGE_GROUP'] = pd.qcut(df['AGE'], q=4, labels=['Q1','Q2','Q3','Q4'])

    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])

    scaler = MinMaxScaler()
    df[numeric_cols] = scaler.fit_transform(df[numeric_cols])

    return df

def save_output(df, out_path):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=False)

if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))

    raw = os.path.join(script_dir, "..", "lung_cancer_raw", "lung_cancer.csv")
    out = os.path.join(script_dir, "lung_cancer_preprocessing.csv")

    df = load_data(raw)
    df = preprocess(df)
    save_output(df, out)
    print("Preprocessing selesai →", out)
