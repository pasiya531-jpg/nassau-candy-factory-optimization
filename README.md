# Factory Reallocation & Shipping Optimization Recommendation System - Nassau Candy Distributor
Unified Mentor internship project.

## Data used
Only the supplied file `data/raw/Nassau_Candy_Distributor.csv` (10,194 rows, 18 columns). It is never edited.
Factory coordinates and the product -> factory table are copied from the official project page (`src/config.py`).

## Live dashboard
Streamlit app: (https://gvxkafoqup3stv93tdugh6.streamlit.app/)
Offline copy: open `dashboard.html` in any browser (same four modules and controls, no installation needed).

## How to run on your own computer
Only these libraries are needed locally: `pip install pandas numpy matplotlib seaborn`
(`requirements.txt` also lists plotly and streamlit, which are needed only for the Streamlit app.)
The machine-learning code uses NumPy only (`src/mini_ml.py`), so scikit-learn is NOT required.
```
python src\data_prep.py      (clean data + EDA charts)
python src\stats_tests.py    (are group differences real? Kruskal-Wallis)
python src\train_models.py   (3 models, RMSE/MAE/R2 -> data\processed\model_results.csv)
python src\clustering.py     (route clusters, slow routes, congested combos)
python src\simulation.py     (scenario simulation + ranked recommendations + KPIs)
python src\make_dashboard.py (builds dashboard.html)
python -m streamlit run app\app.py   (Streamlit dashboard, optional)
```
Or double-click `run_all.bat`.

## Folder guide
| Folder / file | Purpose |
|---|---|
| src/config.py | factory coordinates, product-factory map, approximate state centres |
| src/data_prep.py | cleaning, lead time, EDA charts |
| src/mini_ml.py | Linear Regression, Random Forest, Gradient Boosting, KMeans, Kruskal-Wallis written with NumPy |
| src/train_models.py | trains and compares the models (RMSE, MAE, R2) |
| src/clustering.py | route clusters, slow routes, congested combos |
| src/simulation.py | what-if engine, ranking logic, KPIs |
| src/make_dashboard.py | builds the offline dashboard.html |
| app/app.py | Streamlit dashboard (4 modules + controls) |
| reports/ | research paper and executive summary (.docx) |

## Important decisions and limitations
- Lead time = Ship Date - Order Date exactly as supplied. Values are 904-1,642 days, which is not realistic shipping time; the data was kept unchanged and results are used for relative comparison only.
- The dataset has no "origin factory" column. Factory comes from the official product table (each product has one factory).
- With the official features (product, factory, region, ship mode) R2 is close to 0 (no predictive skill). Order year/month explain much more (R2 about 0.53) but are not official features.
- Customer coordinates are not in the data. Distances use APPROXIMATE state/province centres added by us (assumption).
- Freight and factory costs are not in the data. Profit impact uses a PROPOSED sensitivity assumption (default 1% of Sales per +1000 km, adjustable).
- All factories are treated as eligible for every product (assumption).
- KPI formulas are proposed definitions, not official ones. All improvements are simulated, not achieved.
