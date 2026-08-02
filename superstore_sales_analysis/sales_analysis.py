import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os


# Set Style
sns.set_theme(style="whitegrid")

# Create images folder
if not os.path.exists("images"):
    os.makedirs("images")


# 1. Load Data
df = pd.read_csv("Sample - Superstore.csv", encoding="latin-1")

# 2. Data Cleaning
print("------ DATA INFO ------")
print(df.info())

print("\n------ MISSING VALUES ------")
print(df.isnull().sum())

# Remove duplicate rows
df.drop_duplicates(inplace=True)

# Convert dates
df["Order Date"] = pd.to_datetime(df["Order Date"])
df["Ship Date"] = pd.to_datetime(df["Ship Date"])

# Create additional columns
df["Month"] = df["Order Date"].dt.to_period("M").astype(str)
df["Year"] = df["Order Date"].dt.year

print("\nDataset Shape:", df.shape)


# 3. Analysis & Visualizations

# Q1. Top 10 Products by Sales
top_products = (
    df.groupby("Product Name")["Sales"]
    .sum()
    .nlargest(10)
)

plt.figure(figsize=(12,6))
sns.barplot(
    x=top_products.values,
    y=top_products.index,
    palette="viridis"
)
plt.title("Top 10 Products by Sales")
plt.xlabel("Sales")
plt.ylabel("")
plt.tight_layout()
plt.savefig("images/top_products_sales.png")
plt.close()


# Q2. Top 10 States by Profit
top_states = (
    df.groupby("State")["Profit"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

plt.figure(figsize=(10,6))
sns.barplot(
    x=top_states.values,
    y=top_states.index,
    palette="crest"
)
plt.title("Top 10 Most Profitable States")
plt.tight_layout()
plt.savefig("images/top_profitable_states.png")
plt.close()


# Q3. Monthly Sales Trend
monthly_sales = (
    df.groupby("Month")["Sales"]
    .sum()
    .reset_index()
)

plt.figure(figsize=(14,5))
sns.lineplot(
    data=monthly_sales,
    x="Month",
    y="Sales",
    marker="o",
    color="red"
)

plt.xticks(rotation=45)
plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Sales")
plt.tight_layout()
plt.savefig("images/monthly_sales_trend.png")
plt.close()


# Q4. Sales Distribution
plt.figure(figsize=(10,6))
sns.histplot(
    df["Sales"],
    bins=40,
    kde=True,
    color="blue"
)
plt.title("Distribution of Sales")
plt.tight_layout()
plt.savefig("images/sales_distribution.png")
plt.close()


# Q5. Discount vs Profit
plt.figure(figsize=(10,6))
sns.scatterplot(
    data=df,
    x="Discount",
    y="Profit",
    hue="Category",
    size="Sales",
    alpha=0.7
)
plt.title("Impact of Discount on Profit")
plt.tight_layout()
plt.savefig("images/discount_vs_profit.png")
plt.close()


# Q6. Sales by Sub-Category
subcategory_sales = (
    df.groupby("Sub-Category")["Sales"]
    .sum()
    .sort_values()
)

plt.figure(figsize=(14,7))
sns.barplot(
    x=subcategory_sales.values,
    y=subcategory_sales.index,
    palette="rocket"
)
plt.title("Sales by Sub-Category")
plt.tight_layout()
plt.savefig("images/subcategory_sales.png")
plt.close()


# Q7. Correlation Heatmap
plt.figure(figsize=(8,6))
sns.heatmap(
    df[["Sales","Profit","Quantity","Discount"]].corr(),
    annot=True,
    cmap="YlGnBu",
    linewidths=1,
    square=True
)
plt.title("Correlation Between Numerical Features")
plt.tight_layout()
plt.savefig("images/correlation_heatmap.png")
plt.close()


# Q8. Shipping Time by Ship Mode
df["Shipping Days"] = (
    df["Ship Date"] - df["Order Date"]
).dt.days

plt.figure(figsize=(10,5))
sns.boxplot(
    data=df,
    x="Ship Mode",
    y="Shipping Days",
    palette="viridis"
)
plt.title("Shipping Time by Ship Mode")
plt.tight_layout()
plt.savefig("images/shipping_days_boxplot.png")
plt.close()

print("\n------ ANALYSIS COMPLETE ------")
print("All charts have been saved in the 'images' folder.")