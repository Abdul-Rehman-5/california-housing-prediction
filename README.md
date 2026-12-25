# California housing price prediction

Predicts the median house value of a California district from its location, age, size and income. A web app lets you change each input and see the new estimate.

## Results

Measured on 4,128 districts that were held out from training:

- **R²:** 0.839
- **Mean absolute error:** about $29,900
- **Root mean squared error:** about $45,900

## Run it

```bash
git clone https://github.com/Abdul-Rehman-5/california-housing-prediction.git
cd california-housing-prediction
pip install -r requirements.txt
streamlit run app.py
```

To train it again, run `python price.py`. It takes a while, because it tries 25 combinations of settings.

## How it works

The pipeline fills in missing values, scales the numbers, encodes the distance to the ocean, and adds three features, such as rooms per household. A gradient boosting model then learns from them. Randomized search with 3-fold cross-validation chose its settings.

## Files

| File | What it is |
|---|---|
| `app.py` | The Streamlit app |
| `price.py` | Builds the pipeline, tunes it and saves the best model |
| `housing.csv` | The California housing dataset |
| `model.pkl` | The trained pipeline |

## Limitations

The dataset comes from the 1990 census, so the prices are far below today's. Use it to study the method, not to value a house.
