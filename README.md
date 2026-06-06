# AdventureWorks22 Semantic Classifier & Cognitive Mapper

[![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org) [![pyodbc](https://img.shields.io/badge/pyodbc-CC2927?style=flat&logo=microsoft-sql-server&logoColor=white)](https://github.com/mkleehammer/pyodbc) [![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat&logo=pandas&logoColor=white)](https://pandas.pydata.org) [![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikit-learn&logoColor=white)](https://scikit-learn.org) ![GitHub repo size](https://img.shields.io/github/repo-size/Jalpan04/AdventureWorks22) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A machine learning pipeline for extracting database schema structures and training a semantic entity classifier on SQL Server AdventureWorks databases. It builds a structured "cognitive map" of database schemas, tables, relationships, and datatypes, then uses machine learning to semantically classify columns and tables.

## Features

- **Cognitive Database Mapping (`cognitive_map.py`)**: Connects to MS SQL Server to crawl the database catalog. It extracts table schemas, datatype constraints, row count partitions, primary key fields, and foreign key relations, outputting a complete relational schema tree to `adventureworks_cognitive_map.json`.
- **Semantic ML Classifier (`train_classifier_semantic.py`)**: Trains a supervised classification model using `scikit-learn` to identify database column types, semantic categories, and table context.
- **Automated Validation (`test_classifier_semantic.py`)**: Performs validation checks on trained models against test datasets, reporting performance metrics, accuracy, and hard negatives.
- **Connection Diagnostics (`check_connection.py`)**: Verifies ODBC connection properties and driver compatibility before launching extraction pipelines.

## Tech Stack

- **Language**: Python 3.8+
- **Database Connection**: `pyodbc` (for SQL Server connections)
- **Data Manipulation**: `pandas`
- **Machine Learning**: `scikit-learn`
- **Model Storage**: `joblib`
- **Configuration**: `python-dotenv`

## File Structure

```
├── cognitive_map.py                  # Extractor for database INFORMATION_SCHEMA
├── train_classifier_semantic.py      # Script to train scikit-learn classifier
├── test_classifier_semantic.py       # Validation script for checking accuracy
├── check_connection.py               # ODBC database connection validator
├── requirements.txt                  # Python dependency configuration
├── adventureworks_cognitive_map.json  # Output structural schema tree
├── classifier_training_data.json     # Input labeled training data
├── classifier_test_data.json         # Labeled test data
├── classifier_hard_negatives.json    # Hard negative samples for tuning
├── classifier_output.json            # Model classification outputs
├── training_summary.json             # Summary statistics of model training
└── LICENSE                           # MIT License
```

## Setup & Execution

### Prerequisites
- Python 3.8 or higher installed.
- MS SQL Server hosting an AdventureWorks database instance.
- Appropriate ODBC Drivers installed on your host system (e.g., ODBC Driver 17 for SQL Server).

### Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/Jalpan04/AdventureWorks22.git
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Set up your environment credentials in a `.env` file in the root directory:
   ```env
   DB_DRIVER="ODBC Driver 17 for SQL Server"
   DB_SERVER="your-db-server"
   DB_DATABASE="AdventureWorks2022"
   DB_USER="your-db-user"
   DB_PASSWORD="your-db-password"
   ```

### Execution

1. **Verify Connection**:
   ```bash
   python check_connection.py
   ```
2. **Generate Cognitive Schema Map**:
   ```bash
   python cognitive_map.py
   ```
3. **Train Classifier Model**:
   ```bash
   python train_classifier_semantic.py
   ```
4. **Evaluate Model Accuracy**:
   ```bash
   python test_classifier_semantic.py
   ```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
