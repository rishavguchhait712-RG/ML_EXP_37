# Industrial Predictive Maintenance Using Machine Learning

## 1. Project overview

This project uses machine learning to predict whether an industrial machine is likely to experience a failure. It uses the AI4I 2020 Predictive Maintenance Dataset and compares three classification algorithms:

1. Logistic Regression
2. Decision Tree
3. Random Forest

The target column is `Machine failure`:
- `0` = no machine failure
- `1` = machine failure

## 2. Project objectives

- Explore machine operating data.
- Prepare the input features for machine-learning models.
- Divide the data into training, validation, and testing sets.
- Train and compare three classification models.
- Evaluate predictions using accuracy, precision, recall, F1-score, and a confusion matrix.
- Use the selected model to predict a machine failure.

## 3. Dataset

The project uses the **AI4I 2020 Predictive Maintenance Dataset**.

Dataset source: UCI Machine Learning Repository  
https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset

Place the downloaded CSV file here:

`data/ai4i2020.csv`

The notebook expects that exact filename and location.

## 4. Project structure

```text
Industrial_Predictive_Maintenance_Project/
│
├── data/
│   └── ai4i2020.csv              # Add the downloaded dataset here
│
├── images/
│   ├── 01_target_distribution.png
│   ├── 02_confusion_matrix.png
│   └── 03_model_comparison.png
│                                  # Generated automatically by the notebook
│
├── Predictive_Maintenance_Three_Models.ipynb
├── README.md
├── requirements.txt
└── .gitignore
```

The `images` folder is populated automatically when the relevant notebook cells are run.

## 5. Machine-learning workflow

### Step 1: Import libraries
Pandas and NumPy are used for data handling. Matplotlib and Seaborn are used for graphs. Scikit-learn provides preprocessing, model training, and evaluation tools.

### Step 2: Load and explore the dataset
The notebook reads `data/ai4i2020.csv`, checks its dimensions, columns, data types, missing values, and target distribution.

### Step 3: Feature selection
`Machine failure` is selected as the target. Identifier columns and failure-subtype columns (`TWF`, `HDF`, `PWF`, `OSF`, and `RNF`) are excluded from the input features to avoid giving the model information that would not be available for a genuine advance prediction.

### Step 4: Split the dataset
The data is split using stratified sampling:
- 70% training data
- 15% validation data
- 15% testing data

The training set is used to fit models. The validation set is used to compare models and select one. The test set is kept separate for the final evaluation.

### Step 5: Preprocessing
Numeric features are imputed using the median and standardised. Categorical features are imputed using the most frequent value and one-hot encoded. The preprocessing steps are placed inside a pipeline so they are fitted on training data only.

### Step 6: Train three models
- **Logistic Regression:** estimates the probability of a machine failure.
- **Decision Tree:** predicts using a sequence of feature-based decisions.
- **Random Forest:** combines predictions from multiple decision trees.

### Step 7: Compare and evaluate
The notebook compares validation accuracy, precision, recall, and F1-score. It selects the model with the highest validation F1-score, then reports final test metrics and a confusion matrix.

## 6. Evaluation metrics

- **Accuracy:** proportion of all predictions that are correct.
- **Precision:** among the records predicted as failures, the proportion that are actual failures.
- **Recall:** among actual failures, the proportion correctly identified by the model.
- **F1-score:** harmonic mean of precision and recall.
- **Confusion matrix:** shows true negatives, false positives, false negatives, and true positives.

Because machine failures are relatively uncommon in this dataset, accuracy should not be considered by itself. Recall is especially relevant because a false negative means a real failure was missed.

## 7. Installation and execution

Open a terminal in this project folder and create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Open the notebook in Visual Studio Code or Jupyter, select the virtual environment as the kernel, and run the cells from top to bottom.

## 8. Expected outputs

After running the notebook, it displays:
- Dataset overview and target counts.
- Target distribution graph.
- Validation metrics for all three models.
- The selected model.
- Test accuracy, precision, recall, F1-score, classification report, and confusion matrix.
- A validation model-comparison graph.
- An example machine-failure prediction.

The graphs are saved in the `images/` folder automatically.

## 9. Conclusion

This project demonstrates a basic predictive-maintenance workflow using three supervised classification algorithms. The models are compared on a validation set, and the selected model is evaluated on a separate test set. The evaluation considers precision, recall, F1-score, and the confusion matrix in addition to accuracy.

## 10. Acknowledgement

The AI4I 2020 dataset is a publicly available dataset provided through the UCI Machine Learning Repository. The project implementation and notebook workflow are prepared for this student project.
