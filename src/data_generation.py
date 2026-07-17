import os
import numpy as np
import pandas as pd

def generate_synthetic_data(num_records=10000, seed=42):
    np.random.seed(seed)
    
    # 1. Customer ID
    customer_ids = [f"CUST-{i:05d}" for i in range(1, num_records + 1)]
    
    # 2. Age
    age = np.random.randint(21, 75, size=num_records)
    
    # 3. Gender
    gender = np.random.choice(["Male", "Female", "Other"], size=num_records, p=[0.48, 0.48, 0.04])
    
    # 4. Marital Status
    marital_status = np.random.choice(["Single", "Married", "Divorced", "Widowed"], size=num_records, p=[0.35, 0.45, 0.15, 0.05])
    
    # 5. Employment Status
    employment_status = np.random.choice(["Employed", "Self-Employed", "Unemployed", "Student", "Retired"], size=num_records, p=[0.70, 0.15, 0.05, 0.05, 0.05])
    
    # 6. Occupation mapping based on Employment Status
    occupations = []
    occupation_choices = {
        "Employed": ["Professional", "Manager", "Clerk", "Skilled Manual", "Unskilled"],
        "Self-Employed": ["Business Owner", "Freelancer", "Consultant"],
        "Unemployed": ["Unemployed"],
        "Student": ["Student"],
        "Retired": ["Retired"]
    }
    occupation_probs = {
        "Employed": [0.3, 0.2, 0.2, 0.2, 0.1],
        "Self-Employed": [0.5, 0.3, 0.2],
        "Unemployed": [1.0],
        "Student": [1.0],
        "Retired": [1.0]
    }
    
    for emp in employment_status:
        choices = occupation_choices[emp]
        probs = occupation_probs[emp]
        occupations.append(np.random.choice(choices, p=probs))
    
    # 7. Annual Income (Log-normal distribution to be right-skewed, scale varies by occupation/employment)
    annual_income = []
    for emp in employment_status:
        if emp == "Employed":
            # Mean around 65k, sd 25k
            income = np.random.lognormal(mean=11.0, sigma=0.35)
        elif emp == "Self-Employed":
            # Mean around 75k, sd 40k
            income = np.random.lognormal(mean=11.1, sigma=0.45)
        elif emp == "Retired":
            # retired income (pension, social security)
            income = np.random.uniform(15000, 45000)
        elif emp == "Student":
            income = np.random.uniform(5000, 20000)
        else: # Unemployed
            income = np.random.uniform(3000, 15000)
        annual_income.append(round(income, 2))
    
    annual_income = np.array(annual_income)
    
    # 8. Monthly Income
    monthly_income = np.round(annual_income / 12, 2)
    
    # 9. Monthly Expenses (dependent on monthly income, 40% to 75%)
    monthly_expenses = np.round(monthly_income * np.random.uniform(0.4, 0.75, size=num_records) + np.random.uniform(100, 500, size=num_records), 2)
    # Clamp monthly expenses to not exceed income if income is high, but can exceed if low
    monthly_expenses = np.where((monthly_expenses > monthly_income) & (monthly_income > 1500), np.round(monthly_income * 0.85, 2), monthly_expenses)
    
    # 10. Savings (correlated with age, income, and expenses)
    savings = []
    for idx in range(num_records):
        inc = monthly_income[idx]
        exp = monthly_expenses[idx]
        ag = age[idx]
        # Monthly savings ability
        diff = max(50, inc - exp)
        accumulated = diff * np.random.uniform(5, 60) * (1 + (ag - 21) / 10)
        savings.append(round(accumulated, 2))
    savings = np.array(savings)
    
    # 11. Debt (correlated with annual income)
    debt = np.round(annual_income * np.random.exponential(scale=0.35, size=num_records) * np.random.choice([0, 1], p=[0.1, 0.9], size=num_records), 2)
    
    # 12. Loan Amount requested
    loan_amount = np.round(annual_income * np.random.uniform(0.1, 0.6, size=num_records), 2)
    # Bound to reasonable levels
    loan_amount = np.clip(loan_amount, 2000, 150000)
    
    # 13. Loan Term in months
    loan_term = np.random.choice([12, 24, 36, 60, 120, 180, 240, 360], size=num_records, p=[0.05, 0.1, 0.2, 0.35, 0.1, 0.1, 0.05, 0.05])
    
    # 14. Existing Loans
    existing_loans = np.random.choice([0, 1, 2, 3, 4], size=num_records, p=[0.5, 0.3, 0.13, 0.05, 0.02])
    
    # 15. Credit History Length in years (capped at age - 18)
    credit_history_length = []
    for idx in range(num_records):
        max_len = max(0, age[idx] - 18)
        hist = np.random.randint(0, max_len + 1) if max_len > 0 else 0
        credit_history_length.append(hist)
    credit_history_length = np.array(credit_history_length)
    
    # 16. Previous Defaults
    previous_defaults = np.random.choice([0, 1, 2, 3], size=num_records, p=[0.88, 0.08, 0.03, 0.01])
    
    # 17. Late Payments (more late payments if they have defaults)
    late_payments = []
    for idx in range(num_records):
        def_count = previous_defaults[idx]
        if def_count > 0:
            late = np.random.randint(2, 12)
        else:
            late = np.random.choice([0, 1, 2, 3, 4, 5], p=[0.75, 0.15, 0.05, 0.03, 0.01, 0.01])
        late_payments.append(late)
    late_payments = np.array(late_payments)
    
    # 18. Credit Card Utilization
    credit_card_utilization = np.random.uniform(0.02, 0.98, size=num_records)
    # Higher defaults/late payments correlate with higher utilization
    for idx in range(num_records):
        if previous_defaults[idx] > 0 or late_payments[idx] > 2:
            credit_card_utilization[idx] = np.random.uniform(0.6, 0.99)
    credit_card_utilization = np.round(credit_card_utilization, 4)
    
    # 19. Number of Credit Cards
    number_of_credit_cards = np.random.randint(1, 9, size=num_records)
    
    # 20. Number of Dependents
    number_of_dependents = np.random.choice([0, 1, 2, 3, 4], size=num_records, p=[0.45, 0.25, 0.18, 0.08, 0.04])
    
    # 21. Education
    education = np.random.choice(["High School", "Associate", "Bachelor", "Master", "PhD"], size=num_records, p=[0.25, 0.10, 0.45, 0.17, 0.03])
    
    # 22. Residence Type
    residence_type = np.random.choice(["Own", "Mortgage", "Rent", "Other"], size=num_records, p=[0.30, 0.35, 0.30, 0.05])
    
    # 23. Payment History Score (derived from defaults, late payments, CC utilization)
    payment_history_score = []
    for idx in range(num_records):
        base = 800
        # Deduct for bad behaviors
        base -= previous_defaults[idx] * 120
        base -= late_payments[idx] * 20
        base -= credit_card_utilization[idx] * 80
        # Add random noise
        base += np.random.normal(0, 25)
        # Cap score between 300 and 850
        score = int(np.clip(base, 300, 850))
        payment_history_score.append(score)
    payment_history_score = np.array(payment_history_score)
    
    # 24. Debt to Income Ratio
    debt_to_income_ratio = np.round(debt / np.where(annual_income == 0, 1, annual_income), 4)
    
    # 25. Credit Utilization Ratio (same as Credit Card Utilization)
    credit_utilization_ratio = credit_card_utilization
    
    # Let's create the base dataframe
    df = pd.DataFrame({
        "Customer_ID": customer_ids,
        "Age": age,
        "Gender": gender,
        "Marital_Status": marital_status,
        "Employment_Status": employment_status,
        "Occupation": occupations,
        "Annual_Income": annual_income,
        "Monthly_Income": monthly_income,
        "Monthly_Expenses": monthly_expenses,
        "Savings": savings,
        "Debt": debt,
        "Loan_Amount": loan_amount,
        "Loan_Term": loan_term,
        "Existing_Loans": existing_loans,
        "Credit_History_Length": credit_history_length,
        "Previous_Defaults": previous_defaults,
        "Late_Payments": late_payments,
        "Credit_Card_Utilization": credit_card_utilization,
        "Number_of_Credit_Cards": number_of_credit_cards,
        "Number_of_Dependents": number_of_dependents,
        "Education": education,
        "Residence_Type": residence_type,
        "Payment_History_Score": payment_history_score,
        "Debt_to_Income_Ratio": debt_to_income_ratio,
        "Credit_Utilization_Ratio": credit_utilization_ratio
    })
    
    # Calculate target variable: Creditworthy
    # Let's use a logistic function with noise to decide the class
    # Scale variables for probability check
    norm_score = (payment_history_score - 600) / 100
    norm_income = (annual_income - 50000) / 30000
    norm_savings = np.log1p(savings) / 5
    norm_dti = debt_to_income_ratio * 3
    norm_cc_util = credit_card_utilization * 2
    
    z = (
        1.2 # intercept
        + 1.8 * norm_score
        + 0.5 * norm_income
        + 0.6 * norm_savings
        - 1.5 * previous_defaults
        - 0.3 * late_payments
        - 1.4 * norm_dti
        - 1.2 * norm_cc_util
        - 0.6 * (loan_amount / annual_income)
        + 0.03 * credit_history_length
    )
    
    # sigmoid
    prob = 1.0 / (1.0 + np.exp(-z))
    
    # Determine creditworthy
    creditworthy = []
    for p_val in prob:
        # If probability is high, more likely Good Credit
        if p_val > np.random.uniform(0.1, 0.9):
            creditworthy.append("Good Credit")
        else:
            creditworthy.append("Bad Credit")
            
    df["Creditworthy"] = creditworthy
    
    return df

if __name__ == "__main__":
    # Create directories if they do not exist
    os.makedirs("data/raw", exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    
    print("Generating synthetic credit dataset...")
    df = generate_synthetic_data(num_records=11000) # Generating 11,000 records
    
    raw_path = "data/raw/sample_credit_data.csv"
    df.to_csv(raw_path, index=False)
    print(f"Data saved to {raw_path}")
    
    # Also save to root directory for easy import/run
    root_path = "sample_credit_data.csv"
    df.to_csv(root_path, index=False)
    print(f"Data saved to {root_path}")
    
    # Display some stats
    print(f"Dataset shape: {df.shape}")
    print("Class distribution:")
    print(df["Creditworthy"].value_counts(normalize=True))
