import pandas as pd
from scipy import stats

def perform_chi_square_test(df, feature, target='target'):
    """
    Performs Chi-square test for independence between a categorical feature and the target.
    """
    contingency_table = pd.crosstab(df[feature], df[target])
    chi2, p, dof, expected = stats.chi2_contingency(contingency_table)
    
    is_significant = p < 0.05
    return {
        'test_type': 'Chi-Square',
        'statistic': chi2,
        'p_value': p,
        'is_significant': is_significant
    }

def perform_t_test(df, feature, target='target'):
    """
    Performs Independent T-test between the means of a numerical feature for the two target classes.
    """
    group0 = df[df[target] == 0][feature].dropna()
    group1 = df[df[target] == 1][feature].dropna()
    
    t_stat, p = stats.ttest_ind(group0, group1)
    
    is_significant = p < 0.05
    return {
        'test_type': 'Independent T-test',
        'statistic': t_stat,
        'p_value': p,
        'is_significant': is_significant
    }

def analyze_all_significance(df, target='target'):
    """
    Automatically runs appropriate tests for all features against the target.
    """
    results = {}
    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    if target in numeric_cols: numeric_cols.remove(target)

    for col in numeric_cols:
        # If the column has very few unique values, treat as categorical
        if df[col].nunique() <= 5:
            results[col] = perform_chi_square_test(df, col, target)
        else:
            results[col] = perform_t_test(df, col, target)
            
    return results