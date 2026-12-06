# Dynamic BG Market Forecasting

## What this project does
Uses 153 market factors to predict the next market return.
The model can decide which factors matter at different times.

## Main result
Dynamic BG reduced squared forecast error by 19.6% compared with
the rolling historical-mean benchmark.

This improvement was not statistically significant at the 5% level,
so it should be treated as promising rather than proven.

## How it works
1. Uses past market-factor data.
2. Gives each factor an on/off probability.
3. Lets factor effects change over time.
4. Produces an out-of-sample forecast.

## Run the project
[three or four simple commands]

## Important limits
- Daily returns are difficult to predict.
- Results do not prove a profitable trading strategy.
- The model's uncertainty forecasts were weaker than Ridge regression.

## Technical details
[Put CAVI, equations, hyperparameters, GMRF, and full limitations here.]
