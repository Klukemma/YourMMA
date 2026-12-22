PRE-REGISTERED PLAN - G1-03, predicting a test's uncertainty before its outcomes are read
Written 2026-12-22, before scripts/power_check.py computed any prediction.

What was seen before (disclosed, not hidden). The author of this plan has
read the results of every past test it is checked on: candidate_home_test
(model-only log loss -0.0067, interval -0.0151 to +0.0011, in PLAN.md since
2026-12-20), candidate_features' A1 interval (-0.0012 to +0.0027), and the
others' verdicts. So this is NOT a blind check. What keeps it honest: the
predictor below reads no outcome column (y) at all, so knowing the results
cannot tune it except through the choice of method, which is fixed here,
with no free constant, before it is run once.

The approved idea (G1-03) predicted a new test's uncertainty from the most
similar past test's spread. From numbers already seen, that does not
transfer: A1's interval is about a quarter as wide as A6's on the same
2,088 fights, because A6 moved the chances far more. The spread of a paired
difference depends on how far the arm moves each prediction, which is known
before any outcome. Hence this predictor.

The predictor (scripts/power_check.py, predicted_se). Inputs per row: the
baseline's chance p0, the arm's chance p1, an outcome chance q, and the
row's event. For a row, the arm's log-loss gain d (arm minus baseline) is
log(p0/p1) if the event happens and log((1-p0)/(1-p1)) if not. With
q = the market's no-vig chance where the row has one, else p0:
    E[d] = q*d1 + (1-q)*d0,   Var[d] = q*(1-q)*(d1-d0)^2.
Rows of one event are summed, as the tests' event bootstrap resamples
events. Predicted variance of the mean difference over n rows:
    (1/n^2) * sum over events g of [ sum_{i in g} Var[d_i]
                                     + (sum_{i in g} (E[d_i] - mean E[d]))^2 ]
predicted_se = its square root. Chances are clipped to [1e-12, 1-1e-12].

The observed uncertainty of a past test: its reported event-bootstrap
interval for the log-loss difference, (event_high - event_low) / (2*z),
z = the normal quantile at 1 - alpha/2 for the test's own alpha.

The check, run once.
  Primary: candidate_home_test, model-only arm (p_A6 against p_baseline,
  engine/experiments/candidate_home_test_rows.csv.gz). PASS if the
  predicted SE is within 25% of the observed: |pred/obs - 1| <= 0.25.
  Reported beside it, not deciding: the same ratio for every model-only
  arm whose per-row file is committed - candidate_features A1, A2, A3, A4
  and ALL (candidate_features_rows.csv.gz), candidate_debut_test
  (candidate_debut_test_rows.csv.gz, p_A5).

If it passes: new plans state "Smallest detectable effect" = (z +
0.8416) * predicted_se (80% power at the plan's alpha) from a dry run of
the arm's predictions, beside the yardstick (the 75th percentile of the
absolute effects of the same kind in scripts/registered/registry.json); a
plan whose detectable effect is above the yardstick carries the line
"underpowered: a fail is not evidence of no effect" written beforehand.
If it fails: the result is said as it is, and plans state the registry's
nearest past interval as a rough guide, marked as unvalidated.

Also reported, not deciding (from the registry, no prediction involved):
how many past failed arms had a detectable effect above their kind's
yardstick - fails that could not have seen a typical effect.
