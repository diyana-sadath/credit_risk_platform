import pandas as pd

def get_business_rules():
    data = [
        {
            "Rule": 1,
            "Condition": "EXT_SOURCE_2 < 0.3",
            "Risk Level": "🔴 High Risk",
            "Insight": "Low external credit score"
        },
        {
            "Rule": 2,
            "Condition": "AMT_CREDIT > 1,000,000 AND EXT_SOURCE_2 < 0.4",
            "Risk Level": "🔴 High Risk",
            "Insight": "Large loan, weak credit"
        },
        {
            "Rule": 3,
            "Condition": "AMT_INCOME_TOTAL < 90,000 AND CNT_CHILDREN > 2",
            "Risk Level": "🔴 High Risk",
            "Insight": "Low income, high dependents"
        },
        {
            "Rule": 4,
            "Condition": "DAYS_EMPLOYED < -3000 AND EXT_SOURCE_2 > 0.6",
            "Risk Level": "🟢 Low Risk",
            "Insight": "Stable employment, good credit"
        },
        {
            "Rule": 5,
            "Condition": "AMT_INCOME_TOTAL > 200,000 AND EXT_SOURCE_2 > 0.5",
            "Risk Level": "🟢 Low Risk",
            "Insight": "High income, good credit"
        },
        {
            "Rule": 6,
            "Condition": "NAME_EDUCATION_TYPE = Lower secondary",
            "Risk Level": "🟡 Medium-High Risk",
            "Insight": "Education risk factor"
        },
        {
            "Rule": 7,
            "Condition": "ANNUITY_CREDIT_RATIO > 0.05 AND EXT_SOURCE_2 < 0.35",
            "Risk Level": "🔴 High Risk",
            "Insight": "High repayment burden"
        },
        {
            "Rule": 8,
            "Condition": "EXT_SOURCE_1 > 0.7 AND EXT_SOURCE_3 > 0.7",
            "Risk Level": "🟢 Low Risk",
            "Insight": "Strong multi-bureau scores"
        }
    ]

    return pd.DataFrame(data)