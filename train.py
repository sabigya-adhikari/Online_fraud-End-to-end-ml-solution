import pandas as pd
import numpy as np
import joblib
import json


class FraudDetector:

    def __init__(self, pipe_path: str, metadata_path: str):

        self.pipeline = joblib.load(pipe_path)

        with open(metadata_path) as f:
            self.meta = json.load(f)

        self.threshold = self.meta['best_threshold']
        self.model_name = self.meta['model_name']
        self.features = self.meta['features']

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:

        df = df.copy()

        # feature engineering
        amt_cols = [
            'amount',
            'oldbalanceOrg',
            'newbalanceOrig',
            'oldbalanceDest',
            'newbalanceDest'
        ]

        for col in amt_cols:
            df[f'{col}_log'] = np.log1p(df[col])

        df.drop(columns=amt_cols, inplace=True)
        bins = [0, 150, 300, 450, 600, 750]

        labels = ['Very Early', 'Early', 'Mid', 'Late', 'Very Late']

        df['step_group'] = pd.cut(
         df['step'],
         bins=bins,
         labels=labels
        )
        cols = [
    'step',
    'amount_log',
    'oldbalanceOrg_log',
    'newbalanceOrig_log',
    'oldbalanceDest_log',
    'newbalanceDest_log',
    'CASH_OUT',
    'DEBIT',
    'PAYMENT',
    'TRANSFER',
    'Early',
    'Mid',
    'Late',
    'Very Late'
]

        # one hot encoding
        type_new = pd.get_dummies(df['type'], drop_first=True).astype(int)

        step_new = pd.get_dummies(
            df['step_group'],
            drop_first=True
        ).astype(int)

        df = pd.concat([df, type_new, step_new], axis=1)

        df.drop(
            columns=['type', 'step_group', 'nameOrig', 'nameDest'],
            inplace=True
        )

        df = df.reindex(columns=cols, fill_value=0)

        # prediction
        probs = self.pipeline.predict_proba(df)[:, 1]

        labels = (probs >= self.threshold).astype(int)

        return pd.DataFrame({

            'fraud_probability': probs.round(4),

            'label': labels,

            'risk': pd.cut(
                probs,
                bins=[0, 0.3, 0.6, 1.0],
                labels=['Low', 'Medium', 'High']
            )

        })
sample = pd.read_csv("sample.csv")
detector = FraudDetector('best_pipe.joblib', 'metadata.json')
data = detector.predict(sample)
print(data)
