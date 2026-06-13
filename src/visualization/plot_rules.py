import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np


def plot_scatter_rules(rules: pd.DataFrame, figsize: tuple = (10, 6)):
    """
    Scatter plot: Support vs Confidence (color = Lift)
    """
    plt.figure(figsize=figsize)

    scatter = plt.scatter(
        rules['support'],
        rules['confidence'],
        c=rules['lift'],
        cmap='RdYlGn',
        s=50,
        alpha=0.6,
        edgecolors='black',
        linewidth=0.5
    )

    plt.colorbar(scatter, label='Lift')

    mean_conf = rules['confidence'].mean()
    mean_sup = rules['support'].mean()

    plt.axhline(mean_conf, color='blue', linestyle='--', alpha=0.7,
                label=f'Mean Confidence: {mean_conf:.2f}')
    plt.axvline(mean_sup, color='green', linestyle='--', alpha=0.7,
                label=f'Mean Support: {mean_sup:.3f}')

    plt.xlabel('Support')
    plt.ylabel('Confidence')
    plt.title('Association Rules: Support vs Confidence')
    plt.legend(loc='upper right')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_top_rules(rules: pd.DataFrame, top_n: int = 10, figsize: tuple = (12, 6)):
    """
    Horizontal bar plot: Top N rules by Lift
    """
    top_rules = rules.nlargest(top_n, 'lift').copy()

    top_rules['rule'] = top_rules.apply(
        lambda x: f"{set(x['antecedents'])} -> {set(x['consequents'])}",
        axis=1
    )

    plt.figure(figsize=figsize)

    colors = plt.cm.RdYlGn(top_rules['lift'] / top_rules['lift'].max())

    plt.barh(range(top_n), top_rules['lift'], color=colors,
             edgecolor='black', linewidth=1)

    for i, (_, row) in enumerate(top_rules.iterrows()):
        plt.text(row['lift'] + 0.05, i, f"{row['lift']:.2f}", va='center')

    plt.axvline(x=1.0, color='red', linestyle='--', linewidth=1.5,
                label='Lift = 1 (Independence)')

    plt.yticks(range(top_n), top_rules['rule'], fontsize=9)
    plt.xlabel('Lift')
    plt.title(f'Top {top_n} Association Rules by Lift')
    plt.legend(loc='lower right')
    plt.gca().invert_yaxis()
    plt.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_heatmap(rules: pd.DataFrame, top_n: int = 15, figsize: tuple = (10, 8)):
    """
    Heatmap of Lift between top items
    """
    top_rules = rules.nlargest(top_n, 'lift')

    items = set()
    for _, row in top_rules.iterrows():
        items.update(row['antecedents'])
        items.update(row['consequents'])
    items = sorted(list(items))

    lift_matrix = pd.DataFrame(1.0, index=items, columns=items)

    for _, row in top_rules.iterrows():
        for a in row['antecedents']:
            for c in row['consequents']:
                lift_matrix.loc[a, c] = row['lift']
                lift_matrix.loc[c, a] = row['lift']

    mask = np.triu(np.ones_like(lift_matrix, dtype=bool), k=1)

    plt.figure(figsize=figsize)
    sns.heatmap(
        lift_matrix,
        annot=True,
        fmt='.2f',
        cmap='RdYlGn',
        center=1,
        square=True,
        linewidths=0.5,
        cbar_kws={'label': 'Lift'},
        mask=mask
    )
    plt.title(f'Lift Matrix (Top {top_n} Rules)')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.show()


def plot_network(rules: pd.DataFrame, top_n: int = 20, figsize: tuple = (12, 10)):
    """
    Network graph of association rules (requires networkx)
    """
    try:
        import networkx as nx
    except ImportError:
        print("networkx not installed. Run: pip install networkx")
        return

    top_rules = rules.nlargest(top_n, 'lift')

    G = nx.DiGraph()
    for _, row in top_rules.iterrows():
        for a in row['antecedents']:
            for c in row['consequents']:
                G.add_edge(str(a), str(c), weight=row['lift'], lift=row['lift'])

    pos = nx.spring_layout(G, k=2, seed=42)

    fig, ax = plt.subplots(figsize=figsize)

    nx.draw_networkx_nodes(G, pos, node_size=4000, node_color='lightblue',
                           edgecolors='black', linewidths=1.5, ax=ax)
    edges = G.edges()
    weights = [G[u][v]['lift'] for u, v in edges]
    nx.draw_networkx_edges(G, pos, edgelist=edges, width=2,
                           edge_color=weights, edge_cmap=plt.cm.RdYlGn,
                           edge_vmin=min(weights), edge_vmax=max(weights),
                           arrows=True, arrowsize=20, arrowstyle='->', ax=ax)

    nx.draw_networkx_labels(G, pos, font_size=10, font_weight='bold', ax=ax)

    sm = plt.cm.ScalarMappable(cmap=plt.cm.RdYlGn,
                               norm=plt.Normalize(vmin=min(weights), vmax=max(weights)))
    sm.set_array(weights)
    plt.colorbar(sm, ax=ax, shrink=0.7, label='Lift')

    ax.set_title(f'Association Rules Network (Top {top_n} rules)')
    ax.axis('off')
    plt.tight_layout()
    plt.show()

def plot_distributions(rules: pd.DataFrame, figsize: tuple = (15, 4)):
    """
    Distribution plots for Support, Confidence, and Lift
    """
    fig, axes = plt.subplots(1, 3, figsize=figsize)

    # Support
    axes[0].hist(rules['support'], bins=30, color='steelblue', edgecolor='black', alpha=0.7)
    axes[0].axvline(rules['support'].mean(), color='red', linestyle='--',
                    label=f"Mean: {rules['support'].mean():.3f}")
    axes[0].set_xlabel('Support')
    axes[0].set_ylabel('Frequency')
    axes[0].set_title('Support Distribution')
    axes[0].legend()

    # Confidence
    axes[1].hist(rules['confidence'], bins=30, color='coral', edgecolor='black', alpha=0.7)
    axes[1].axvline(rules['confidence'].mean(), color='red', linestyle='--',
                    label=f"Mean: {rules['confidence'].mean():.2f}")
    axes[1].set_xlabel('Confidence')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title('Confidence Distribution')
    axes[1].legend()

    # Lift
    axes[2].hist(rules['lift'], bins=30, color='seagreen', edgecolor='black', alpha=0.7)
    axes[2].axvline(rules['lift'].mean(), color='red', linestyle='--',
                    label=f"Mean: {rules['lift'].mean():.2f}")
    axes[2].axvline(1.0, color='purple', linestyle=':', linewidth=2, label='Lift = 1')
    axes[2].set_xlabel('Lift')
    axes[2].set_ylabel('Frequency')
    axes[2].set_title('Lift Distribution')
    axes[2].legend()

    plt.suptitle('Rule Metrics Distributions', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()