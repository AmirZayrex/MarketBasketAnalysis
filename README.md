# Market Basket Analysis with Apriori

Association rule mining on transaction data to discover product purchase patterns.

## Overview

This project implements the Apriori algorithm to find association rules in market basket data. Given 7,501 transactions, the algorithm identifies frequently bought item combinations and generates rules with support, confidence, and lift metrics.

## Results

- **Total transactions:** 7,501
- **Unique items:** 120
- **Frequent itemsets:** 257 (min_support = 0.01)
- **Association rules:** 406

### Top Rules by Lift

| Rule | Support | Confidence | Lift |
|------|---------|------------|------|
| herb & pepper → ground beef | 1.60% | 32.3% | **3.29** |
| mineral water + spaghetti → ground beef | 1.71% | 28.6% | **2.91** |
| olive oil → mineral water + spaghetti | 1.03% | 15.6% | **2.61** |

### Interpretation

- **Lift = 3.29:** Customers who buy herb & pepper are 3.29x more likely to buy ground beef than average
- **Business application:** Place these items together on shelves or use for cross-selling recommendations

## Project Structure
BasketAnalysis/
├── src/
│ ├── data/
│ │ ├── loader.py # CSV loading
│ │ └── preprocessor.py # One-hot encoding with TransactionEncoder
│ ├── models/
│ │ └── apriori_model.py # Apriori and association rules
│ └── visualization/
│ └── plot_rules.py # Scatter, bar, heatmap, network plots
├── data/
│ └── Market_Basket_Optimization.csv
├── results/
│ └── association_rules.csv
├── main.py
└── requirements.txt


## Visualizations

Plot	Description
Scatter plot:	Support vs Confidence (color = Lift)
Bar chart:	Top 10 rules by Lift
Heatmap:	Lift matrix between top items
Network:	Directed graph of item relationships
Distributions:	Histograms of support, confidence, lift


## Business Value

Association rules help retailers:

Optimize product placement (put complementary items together)
Create cross-selling recommendations
Design promotional bundles
Improve store layout based on purchase patterns

## Dependencies

Python 3.10+
pandas
mlxtend
matplotlib
seaborn
networkx (optional, for network graph)

