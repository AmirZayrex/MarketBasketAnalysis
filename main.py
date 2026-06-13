from src.data.loader import load_data
from src.data.preprocessor import preprocess
from src.models.apriori_model import (
    find_frequent_itemsets,
    generate_rules,
    get_top_rules,
    display_rules_summary
)


def main():
    print("=" * 60)
    print("Main Module")
    print("=" * 60)

    df = load_data('Data/Market_Basket_Optimisation.csv')
    print(f"Shape: {df.shape}")

    one_hot_df = preprocess(df)
    print(f"Shape after one-hot: {one_hot_df.shape}")

    frequent_itemsets = find_frequent_itemsets(one_hot_df, min_support=0.01)

    rules = generate_rules(frequent_itemsets, metric="lift", min_threshold=1.0)

    display_rules_summary(rules)

    top_rules = get_top_rules(rules, top_n=10, sort_by='lift')

    cols_to_show = ['antecedents', 'consequents', 'support', 'confidence', 'lift']
    print(top_rules[cols_to_show].to_string(index=False))

    import os
    os.makedirs("results", exist_ok=True)
    rules.to_csv("results/association_rules.csv", index=False)


    from src.visualization.plot_rules import (
        plot_scatter_rules,
        plot_top_rules,
        plot_heatmap,
        plot_network,
        plot_distributions
    )

    plot_scatter_rules(rules)
    plot_top_rules(rules, top_n=10)
    plot_heatmap(rules, top_n=15)
    plot_network(rules, top_n=20)
    plot_distributions(rules)

if __name__ == "__main__":
    main()