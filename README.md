# Retail_Sales
Text analytics and a rule-based sales assistant built on retail transaction data, using TF-IDF, sentence embeddings, and trusted Python functions.

# Retail Sales Text Analytics and Question-Answering Assistant

A course project (CISB 63) that applies text processing, similarity methods, and simple tool routing to retail transaction data. It ends with an assistant that answers plain-English sales questions by routing them to trusted Python functions.

## Overview
- **Data:** `retail_sales.csv`, a 500-row sample of retail transactions (12 countries, 391 products) with fields for invoice, product description, quantity, unit price, and country.
- **Goal:** Turn product text into usable features, compare items by meaning, and answer sales questions with results that can be checked against the source data.

## What it does
1. **Text preprocessing:** Cleans product descriptions (lowercasing, removing punctuation, numbers, and stop words, tokenizing, lemmatizing).
2. **Count Vectorization and TF-IDF:** Builds 500 × 506 term matrices to compare raw word counts with weighted scores.
3. **Embeddings:** Generates 384-dimension sentence embeddings with `all-MiniLM-L6-v2` and compares items using cosine similarity, which finds related products that TF-IDF misses.
4. **LLM and prompt engineering:** Compares basic and improved prompts on a sales-analysis task and checks the output against the data for unsupported claims.
5. **Function-routing assistant:** A rule-based router matches a question to one of two functions:
   - `sales_by_Country`: total sales for a country
   - `popularDesc_by_Country`: best-selling product in a country
6. **Testing:** Expected-versus-actual test cases, including an unsupported question, plus a manual check of one result against the raw CSV.

## Example
```
User: What are the total sales for Spain?
Selected tool: sales_by_Country
Assistant: Spain: $965.55

User: What is tomorrow's weather?
Assistant: I cannot answer that with my current tools.
```

## Tech stack
Python, pandas, NumPy, NLTK, scikit-learn, sentence-transformers, Jupyter Notebook. LLM assistance: Claude.

## Limitations
- Small 500-row sample with no date field.
- A few countries have very few rows (Poland and Norway have one each).
- The router recognizes only a handful of question patterns.
- The popular-item function returns one winner even when products tie.

## Possible improvements
- Handle ties and more question formats.
- Use embeddings in the router so it matches questions by meaning.

## How to run
1. Clone the repo and install the requirements.
2. Place `retail_sales.csv` in the project folder.
3. Open the notebook in Jupyter and run the cells in order.
