import pandas as pd
import numpy as np
import random

def generate_dummy_data(filepath='fraud_dataset.csv', n_samples=1000):
    """Generates a synthetic fraud detection dataset based on user provided sample."""
    np.random.seed(42)
    
    n_fraud = int(n_samples * 0.05)
    n_normal = n_samples - n_fraud
    
    locations = ['San Francisco', 'New York', 'London', 'Tokyo', 'Paris']
    devices = ['Tablet', 'Mobile', 'Desktop']
    transactions = ['ATM Withdrawal', 'Online Purchase', 'POS Terminal']
    payments = ['Debit Card', 'Credit Card', 'Crypto', 'Cash']
    
    def create_data(n, is_fraud):
        return {
            'Transaction_ID': [f'T{i}' for i in range(n)],
            'User_ID': np.random.randint(1000, 9999, size=n),
            'Transaction_Amount': np.random.exponential(scale=500 if is_fraud else 100, size=n).round(2),
            'Transaction_Type': np.random.choice(transactions, size=n),
            'Time_of_Transaction': np.random.randint(0, 24, size=n),
            'Device_Used': np.random.choice(devices, size=n),
            'Location': np.random.choice(locations, size=n),
            'Previous_Fraud': np.random.randint(0, 10 if is_fraud else 2, size=n),
            'Account_Age_Days': np.random.randint(1, 3650, size=n),
            'Number_of_Transactions': np.random.randint(1, 100, size=n),
            'Payment_Method': np.random.choice(payments, size=n),
            'Fraudulent': [is_fraud] * n
        }
    
    df_normal = pd.DataFrame(create_data(n_normal, 0))
    df_fraud = pd.DataFrame(create_data(n_fraud, 1))
    
    df = pd.concat([df_normal, df_fraud]).sample(frac=1).reset_index(drop=True)
    # Ensure IDs are unique
    df['Transaction_ID'] = [f'T{i}' for i in range(len(df))]
    
    df.to_csv(filepath, index=False)
    print(f"Generated {filepath} with {n_samples} samples matching your attributes.")

if __name__ == "__main__":
    generate_dummy_data()
