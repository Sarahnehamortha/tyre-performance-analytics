# Tyre Performance Analytics

Small Python project for exploring synthetic tyre wear data and trying out a few
regression and classification models.

The data is made in `src/data_generation.py`, so this is not a study of real tyre
performance. The project also includes a Streamlit page and a local FastAPI
service for looking at predictions.

## Setup

The commands below assume Windows:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run

Generate the CSV and train the models:

```powershell
python -m src.data_generation
python -m src.train
```

Start the dashboard:

```powershell
streamlit run dashboard/app.py
```

Start the API:

```powershell
uvicorn api.main:app --reload
```

Useful scripts:

```powershell
python -m src.eda
python -m src.evaluate
python -m src.explainability
pytest
```

## Files

- `src/data_generation.py` creates the synthetic records
- `src/preprocessing.py` validates columns and builds the sklearn pipeline
- `src/train.py` trains and compares the models
- `src/evaluate.py` writes residual and actual-vs-predicted plots
- `src/explainability.py` calculates permutation importance
- `notebooks/01_eda.ipynb` contains the exploratory work
- `docs/` has short notes on the data, methods and deployment
