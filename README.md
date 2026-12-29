# Supervised Learning From Scratch

KNN and a single-neuron classifier on the [Pima Indians Diabetes dataset](https://www.kaggle.com/datasets/kumargh/pimaindiansdiabetescsv), using Python and NumPy.
Scikit-learn is used only for data splitting.

## Structure
- `data/diabetes.csv`: the dataset (768 rows)
- `notebooks/`: run in order, 01 to 04
- `src/supervised_learning_from_scratch/`: preprocessing, KNN, linear classifier, evaluation
- `results/experiment_results.csv`: all experiments (the `experiment` column says which)
- `results/plots/`: saved figures

## Run
    pip install -r requirements.txt
    jupyter notebook
Open each notebook in `notebooks/` and choose "Restart & Run All".

## Settings
Stratified 60/20/20 split, seed 42. Impossible zeros are filled with the training median;
features are standardized with training statistics.

## Test results (154 patients)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| KNN (K=7, Manhattan) | 0.721 | 0.609 | 0.528 | 0.566 | 0.778 |
| Single neuron | 0.734 | 0.643 | 0.509 | 0.568 | 0.787 |
