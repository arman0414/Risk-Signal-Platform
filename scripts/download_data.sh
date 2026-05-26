#!/bin/bash
# Download instructions for Kaggle Credit Card Fraud Detection dataset
#
# This dataset requires Kaggle credentials and cannot be fully automated.
# Follow these steps:

echo "=== Kaggle Credit Card Fraud Detection Dataset ==="
echo ""
echo "1. Create a Kaggle account at https://www.kaggle.com"
echo "2. Go to Account settings and create an API token (kaggle.json)"
echo "3. Place kaggle.json at ~/.kaggle/kaggle.json"
echo "4. Run:"
echo ""
echo "   kaggle datasets download -d mlg-ulb/creditcardfraud -p data/raw/"
echo "   unzip data/raw/creditcardfraud.zip -d data/raw/"
echo "   mv data/raw/creditcard.csv data/raw/creditcard.csv 2>/dev/null || true"
echo ""
echo "5. Verify: data/raw/creditcard.csv exists (~150 MB, 284,807 rows)"
echo ""
echo "Alternative: Download manually from:"
echo "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud"
echo "and place creditcard.csv in data/raw/"
