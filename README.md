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
```bash
pip install -r requirements.txt
jupyter notebook
```
> Or, if you have [uv](https://github.com/astral-sh/uv), you can run the notebooks in order with:
Install the project dependencies and start Jupyter with `uv`:
```bash
uv sync
uv run jupyter notebook
```

Open the notebooks in `notebooks/` and run them in order (`01` to `04`). Choose
"Restart & Run All" for each notebook. Run notebooks 02 and 03 before 04,
because notebook 04 reads the selected settings they save to `results/`.
## Settings
Stratified 60/20/20 split, seed 42. Impossible zeros are filled with the training median;
features are standardized with training statistics.

## Test results (154 patients)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| KNN (K=7, Manhattan) | 0.721 | 0.609 | 0.528 | 0.566 | 0.778 |
| Single neuron | 0.734 | 0.643 | 0.509 | 0.568 | 0.787 |
