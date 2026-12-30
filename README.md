# Machine failure prediction

Experiments in predictive maintenance: finding unusual readings in industrial sensor data and forecasting machine failures from it.

A team project by Chebrolu Niranjan and [Kavan Thakkar](https://github.com/Ka1Thakkar). This is a copy of the team's original repository, [chebro1eu/BISAG](https://github.com/chebro1eu/BISAG).

## The data

Hourly readings from three pieces of equipment (loads, pressures, temperatures, water flow and oil level) with a failure flag. The dataset is not included, and the scripts read it from fixed local paths, so they will not run as they are.

## What's here

| Step | Approach | Where |
|---|---|---|
| Clean the data | Hot-deck imputation | `project.py` |
| Find anomalies | Mahalanobis distance | `MahalonobisDistance.py`, `mahalonobis distance.ipynb` |
| | Isolation forest, local outlier factor, one-class SVM | `IsolationForest.py`, `LocalOutlierFactor.py`, `OneClassSVM.py` |
| | Autoencoder reconstruction error | `autoencoder.py` |
| Forecast failures | LSTM | `forecasted.py` |
| | Bi-LSTM encoder-decoder with attention | `Bi-DirectionalLSTM.py` |
| | Convolutional and encoder-decoder networks | `ShortenedData.ipynb` |
| | Stacked Bi-LSTM classifier | `Final.ipynb` |

## Reading the results

Failures are rare: 31 of the 1,072 hours in the test period in `Final.ipynb`. Always predicting "no failure" would score 97.1% there, so accuracy says little about these models. Precision and recall on failures, measured on held-out data, would be the numbers to trust, and they have not been calculated yet.

## Built with

Python, pandas, scikit-learn, TensorFlow/Keras and Matplotlib.
