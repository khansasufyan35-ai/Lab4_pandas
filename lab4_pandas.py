
import numpy as np
import pandas as pd

print("Pandas Version:", pd.__version__)

# ==========================================
# Task 1: Load and Explore
# ==========================================

print("\n========== TASK 1 ==========")

df = pd.read_csv("sales.csv")

# 1a: First 5 rows
print("\nFirst 5 Rows:")
print(df.head())

# 1b: Shape and columns
print("\nShape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

# 1c: Statistical description
print("\nDescription:")
print(df.describe().round(1))

# 1d: Different products
print("\nDifferent Products:")
print(df["product"].nunique())


# ==========================================
# Task 2: Select, Filter, Sort
# ==========================================

print("\n========== TASK 2 ==========")

# 2a: Select product and qty
print("\nProduct and Quantity:")
print(df[["product", "qty"]].head(3))

# 2b: City of row label 3
print("\nCity at Label 3:")
print(df.loc[3, "city"])

# 2c: Orders from Lahore
print("\nLahore Orders:")
print(df[df["city"] == "Lahore"])

# 2d: Electronics with price above 1000
print("\nElectronics Orders Above 1000:")
print(df[
    (df["category"] == "Electronics") &
    (df["price"] > 1000)
][["product", "city", "price"]])

# 2e: Top 3 largest quantities
print("\nTop 3 Orders by Quantity:")
print(df.nlargest(3, "qty")[["product", "qty"]])


# ==========================================
# Task 3: Analyse
# ==========================================

print("\n========== TASK 3 ==========")

# 3a: Calculate revenue
df["revenue"] = df["qty"] * df["price"]

print("\nTotal Revenue:")
print(df["revenue"].sum())

# 3b: Revenue by category
print("\nRevenue by Category:")
print(df.groupby("category")["revenue"].sum())

# 3c: Revenue by city
print("\nRevenue by City:")
print(df.groupby("city")["revenue"].sum().sort_values(ascending=False))

# 3d: Top 3 products by quantity sold
print("\nTop 3 Products:")
print(
    df.groupby("product")["qty"]
    .sum()
    .sort_values(ascending=False)
    .head(3)
)

# 3e: Biggest order
print("\nBiggest Order:")
biggest_order = df["revenue"].idxmax()
print(df.loc[biggest_order, ["order_id", "product", "revenue"]])

# 3f: Big and Small orders
df["size"] = np.where(df["revenue"] >= 3000, "Big", "Small")

print("\nOrder Sizes:")
print(df["size"].value_counts())


# ==========================================
# Task 4: Clean Messy Data
# ==========================================

print("\n========== TASK 4 ==========")

# 4a: Load messy data
m = pd.read_csv("sales_messy.csv")

print("\nMissing Values:")
print(m.isnull().sum())

# 4b: Remove duplicate rows
m = m.drop_duplicates()

# 4c: Clean city names
m["city"] = m["city"].str.strip().str.title()

# 4d: Convert quantity into numeric
m["qty"] = pd.to_numeric(m["qty"], errors="coerce")

# 4e: Fill missing prices with median
m["price"] = m["price"].fillna(m["price"].median())

# 4f: Drop remaining missing values
m = m.dropna()

print("\nCleaned Data:")
print(m)

print("\nCleaned Data Shape:")
print(m.shape)

# 4g: Save cleaned data
m.to_csv("sales_clean.csv", index=False)

print("\nFile saved successfully as sales_clean.csv")

print("\n========== LAB 4 COMPLETED ==========")
