# Retraining policy

When Sentinel's fraud model is retrained, and when it is not. Every number here comes
from `scripts/drift_report.py` on the replay period (July to December 2020).

## Two drift baselines

| Baseline | Compares each month with | Use |
|---|---|---|
| Yearly (table 1) | the whole training year | context and capacity planning |
| Seasonal (table 2) | the same month of the training year | the drift decision |

December 2020 showed why the seasonal baseline decides. Against the whole year,
`tx_count_7d` had PSI 0.905 and `tx_count_24h` 0.500. Against December 2019 they were
0.003 and 0.001: holiday shopping that recurs every year, not a change in behaviour.

`day_of_week` is excluded from drift decisions. It stays between 0.05 and 0.21 against
both baselines because each month's mix of weekdays changes with the calendar, and it
carries 0.7% of the model's gain.

## Retrain when

1. **Seasonal drift.** Seasonal PSI above 0.25 on `amt`, `is_night`, `amt_ratio_30d` or
   `category` (the four features with the most gain), or above 0.10 on `model_score`.
   Investigate the cause first; retrain once the shift is confirmed as lasting.
2. **Performance.** Recall at the investigate threshold below 88% for two consecutive
   months. July to November 2020 ranged from 90.8% to 96.3%. Labels arrive weeks after
   the transactions, so this check runs on confirmed fraud only.
3. **Schedule.** At least once a year, always on whole years, so every season appears in
   the training data. The current model learned December from a single month (2019).

## Do not retrain when

- Only the yearly baseline is high and the seasonal one is low. Plan capacity instead:
  December 2020 had 139,538 transactions, about twice a normal month.
- PR-AUC falls in a month whose fraud rate also falls. PR-AUC depends on the fraud rate:
  December's 0.781 came with a fraud rate of 0.185%, against 0.37% to 0.55% in other
  months. Check recall before acting.
- December recall alone dips below the floor for one month (86.8% in 2020): watch it,
  and retrain only if January stays low.

## Gates before a new model goes live

A retrained model replaces the current one only if all of these hold:

- Test PR-AUC is no more than 0.01 below the current model on the same test window.
- Recall at the investigate threshold is not lower than the current model's.
- The agent evaluations still reach action accuracy 1.0 on the gold and held-out sets.
- The large-amount guardrail is recomputed from the new training split.
- The training run is recorded in MLflow from a clean, committed Git state.

The previous model files are kept, so a rollback is a file swap.
