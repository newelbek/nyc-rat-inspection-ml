# NYC rat-activity prediction (6COSC017C-n CW1, ID 00021960)

Predicts whether an *initial* NYC property inspection will find rat activity, using only information available before the visit.

| Source | Where |
|---|---|
| Rodent Inspection | NYC Open Data `p937-wjvj` |
| PLUTO 26v3 | NYC Department of City Planning |
| 311 rodent complaints | NYC Open Data `76ig-c548` (2010-2019), `erm2-nwe9` (2020-) |

Train 2012-2024, validate 2025, test 2026. History and complaint features use only days before the inspection.

## Setup (Python 3.12)
    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt

## Data, notebook, app
    python src/download_data.py
    python src/download_311.py
    jupyter lab notebooks/coursework.ipynb      # run all cells
    streamlit run app/Home.py                   # uses the saved model in app/assets

Raw data is not stored in Git because of its size; the two scripts above rebuild it. Data are updated by the city, so counts can change slightly.

## Docker
    docker build -t nyc-rats . && docker run -p 8501:8501 nyc-rats

## Licence
MIT (code). Source data keeps its own terms.

## Live app
https://newelbek-nyc-rat-inspection-ml-apphome-jpphsu.streamlit.app/

## Tests
    pip install pytest && PYTHONPATH=app python -m pytest tests
