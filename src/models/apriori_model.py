from mlxtend.frequent_patterns import apriori, association_rules
import pandas as pd


def find_frequent_itemsets(
        df: pd.DataFrame,
        min_support: float = 0.01,
        use_colnames: bool = True
) -> pd.DataFrame:
    """
    Find frequent itemsets using Apriori algorithm

    Returns:
    pd.DataFrame
        DataFrame with columns 'support' and 'itemsets'
    """
    frequent_itemsets = apriori(
        df,
        min_support=min_support,
        use_colnames=use_colnames
    )
    return frequent_itemsets


def generate_rules(
        frequent_itemsets: pd.DataFrame,
        metric: str = "lift",
        min_threshold: float = 1.0
) -> pd.DataFrame:
    """
    Generate association rules from frequent itemsets.

    Returns:
    pd.DataFrame
        DataFrame with association rules and their metrics
        (antecedents, consequents, support, confidence, lift, etc.)
    """
    rules = association_rules(
        frequent_itemsets,
        metric=metric,
        min_threshold=min_threshold
    )
    return rules


def filter_rules_by_lift(rules: pd.DataFrame, min_lift: float = 1.5) -> pd.DataFrame:
    """
    Filter rules by minimum lift value.

    Returns:
    pd.DataFrame
        Filtered rules sorted by lift (descending)
    """
    return rules[rules['lift'] >= min_lift].sort_values('lift', ascending=False)


def filter_rules_by_confidence(rules: pd.DataFrame, min_conf: float = 0.5) -> pd.DataFrame:
    """
    Filter rules by minimum confidence value.

    Returns:
    pd.DataFrame
        Filtered rules sorted by confidence (descending)
    """
    return rules[rules['confidence'] >= min_conf].sort_values('confidence', ascending=False)


def get_top_rules(rules: pd.DataFrame, top_n: int = 10, sort_by: str = 'lift') -> pd.DataFrame:
    """
    Get top N rules based on specified metric.

    Returns:
    pd.DataFrame
        Top N rules sorted by specified metric (descending)
    """
    return rules.sort_values(sort_by, ascending=False).head(top_n)


def display_rules_summary(rules: pd.DataFrame) -> None:
    """
    Display summary statistics of association rules.
    """
    print("=" * 50)
    print("ASSOCIATION RULES SUMMARY")
    print("=" * 50)

    print(f"Total rules: {len(rules)}")
    print(f"Lift range: {rules['lift'].min():.2f} to {rules['lift'].max():.2f}")
    print(f"Confidence range: {rules['confidence'].min():.2f} to {rules['confidence'].max():.2f}")
    print(f"Support range: {rules['support'].min():.4f} to {rules['support'].max():.4f}")
    print("=" * 50)