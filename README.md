# Cricket Pitch Forecast

This Python project implements the two prediction tasks in *Cricket Pitch ML EL Phase 1*. Given an IPL or men’s T20I matchup, venue and date, it returns four pitch probabilities and an expected first-innings total with a calibrated score range. It can explain the leading class with SHAP and show a toss suggestion based on recent venue results.

## Results from the supplied model

The dataset contains 4,531 eligible matches, with weather available for 468. The latest evaluation covers 818 score predictions and 600 pitch labels from July 2025 through December 2026.

| Task | Validation-selected model | Latest-date result | Baseline |
| --- | --- | ---: | ---: |
| Pitch classification | Random forest with weather available | 0.250 macro-F1 | 0.255 venue prior, 0.174 majority |
| First-innings score | XGBoost | 36.35 runs MAE | 37.44 runs venue average |

The weather-free random forest scored 0.254 macro-F1. The score range covered 73.2% of held-out totals against an 80% target. Pitch classification remains exploratory. See the [latest evaluation](artifacts/evaluation.json) and the [initial evaluation](artifacts/initial_evaluation.json) for the development comparison.

## Run the prototype

On Windows, install Git and 64-bit Python 3.12. For a first-time setup, run these commands in PowerShell:

```powershell
git clone https://github.com/kiran2007varma-ops/AEC-EL.git
cd AEC-EL
py -3.12 -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe -m streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) on the laptop running the app. The repository includes the trained model in `artifacts/`, so the forecast runs without downloading the training data. For an existing checkout, run `git pull` from the project folder and launch Streamlit again.

The **Pitch profile** shows expected first-innings runs per over and pace and spin wickets per 100 legal deliveries in the powerplay (overs 1–6), middle (7–15), and death (16–20). Independent ridge models learn residuals around historical venue rates using team batting and bowling history. The app also shows the competition average and the number of legal deliveries behind the venue rates. Wicket rates use deliveries with a known bowling style.

In the **Matchup toss simulator**, select the team assumed to win the toss. Two logistic models estimate its chance of winning when it chooses to bat or field. They use recent team form, batting and bowling history, and pre-match venue and phase statistics. The app shows venue counts for both choices, a 90% bootstrap model-fit range for the difference, and flags sparse histories. A tentative lean requires a difference of at least three percentage points and at least five relevant historical examples for each action and each team's form. Historical decisions were observed, so the simulator's estimates can reflect selection effects.

Both features cover IPL and men's T20I. The [strategy evaluation](artifacts/strategy_evaluation.json) compares the profile models with rolling venue rates and the toss models with historical venue win probabilities on later matches. Toss evaluation scores the action actually taken in each held-out match.

For a command-line prediction, supply a date after the model’s calibration period. The app selects a date within that range automatically.

```powershell
.venv/Scripts/python.exe predict.py --competition IPL --date 2027-04-10 --venue "M Chinnaswamy Stadium" --teams "Royal Challengers Bengaluru" "Chennai Super Kings" --explain
```

## Reproduce training

```powershell
py -3.12 -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe fetch_data.py matches
.venv/Scripts/python.exe train.py
```

To rebuild the profile and toss models from the same data:

```powershell
.venv/Scripts/python.exe train_strategy.py
```

To test weather, download daily observations for the grounds in `venues.csv` and pass the resulting table to training. The date in each weather row is the local **observation date**. Training joins the previous day’s temperature, humidity, wind, cloud cover and rainfall. The Open-Meteo archive is retrospective reanalysis. At prediction time the optional weather values should come from observations available before the toss. The manual entries in the app are editable examples.

```powershell
.venv/Scripts/python.exe fetch_data.py weather --end 2026-08-31
.venv/Scripts/python.exe train.py --weather data/weather.csv
```

The weather fetch reports grounds the public API could not serve. The evaluation lists the actual match coverage by competition. If weather wins on validation, predictions without weather inputs use the separately selected weather-free model. Data downloads may be newer than the original run. The evaluation records file hashes and exact split dates.

## How to interpret the numbers

- **Pitch labels.** The pipeline compares first-innings scoring rate and boundary rate with the most recent 300 earlier matches in that competition. A mean standardized deviation of at least +0.55 yields Batting-friendly. Scores between −0.55 and +0.55 yield Balanced. In lower-scoring innings, a style must take at least two wickets from at least 12 legal deliveries with a smoothed wicket rate at least 1.5 percentage points above the other style. This adjusts for how often each style was used. Bowling-style coverage must meet the checks in [cricket_data.py](cricket_data.py). Ambiguous low-scoring innings are left unlabeled and can still train the score model. These are match-derived proxies for playing conditions.
- **Pre-toss inputs.** The model uses recent venue scoring, boundaries, wicket and bowling-style history, the two teams’ earlier batting and bowling records, competition, season and optionally previous-day weather. Each historical feature uses strictly earlier match dates. The score forecast assumes a scheduled 20-over match and treats the two teams symmetrically because the batting order is unknown. DLS-affected, incomplete and invalid first innings are excluded.
- **Model selection.** Logistic regression, random forest and XGBoost compete for pitch classification. Ridge, random forest and XGBoost compete for score regression. The oldest dates fit the models and the next dates select their settings. Each selected candidate is refit on both periods before calibration. A separate window estimates score intervals and adjusts class probabilities using empirical class frequencies and venue priors. The newest dates are held out from fitting, selection and calibration. The initial holdout results were reviewed before revising the pipeline, so the final run on the same dates is a development comparison. Both runs are saved under `artifacts/`. The evaluation contains venue and majority baselines, class-level results, confusion matrices, competition-specific results and measured score-range coverage.
- **Toss suggestion.** The demo uses decisive results from up to 30 earlier matches at the ground in that competition. It focuses on the predicted pitch category when at least 10 of those matches share that label. With at least five decisions, it shows a lean when the posterior probability of one side having the higher historical win share reaches 60%. A firm call still requires at least 10 decisions and more than 95% posterior support. The observed share can reflect team strength and selection effects.

## Sources

- [Cricsheet match archives and data coverage](https://cricsheet.org/downloads/)
- [cricketdata player metadata](https://robjhyndman.r-universe.dev/cricketdata), matched by Cricsheet registry ID
- [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api), with approximate venue coordinates in [venues.csv](venues.csv)
