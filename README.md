# Spot Bitcoin ETF approval and Bitcoin–Nasdaq-100 risk transmission

Code for the ECON4200 Senior Seminar final report (HKU, Group 4: Jenny Lo, Kyongjun Oh, Tom Xu), December 2026.
It reproduces every table and figure number in the report from one cleaned Bloomberg file.

## Files
- `code/btc_ndx_model.py` – descriptive track: GARCH, DCC correlation, Diebold–Yilmaz spillovers, jump tests, robustness
- `code/etf_tests.py` – verdict track (T1–T8): beta and correlation tests, calibration, placebo dates, direction tests, Ether comparison, ETF flows, weekly data, simulated p-values
- `data/README.md` – how to obtain the data (not included: Bloomberg licence)
- `requirements.txt` – package versions used

## How to run
    python3 -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    cd code
    python btc_ndx_model.py --data ../data/ECON4200_G4_clean_data.xlsx --robust
    python etf_tests.py --data ../data/ECON4200_G4_clean_data.xlsx

`--skip-sim` skips the slow simulation (T8); `--fast` uses fewer draws. Results go to `code/output/`.

## Where report results come from
| Report | Output file |
|---|---|
| Table 4.1 col. 1, §4.2, calibration, placebo dates | `etf_tests/T1_beta.csv`, `T1_calibration.csv`, `T1_placebo_scan.csv` |
| Correlation 0.28 → 0.43 | `etf_tests/T1_correlation.csv` |
| Table 4.1 col. 2 (Ether) | `etf_tests/T4_did_beta.csv` |
| Table 4.1 col. 3 (ETF flows) | `etf_tests/T6_flows.csv` |
| Table 4.1 col. 4 (stress days) | `etf_tests/T1_stress_calm.csv` |
| Table 4.2 Panel A | `etf_tests/T3_connectedness_bootstrap.csv`, `T5_connectedness_range_bootstrap.csv` |
| Table 4.2 Panel B | `etf_tests/T2_direction_grid_garch.csv`, `T5_direction_grid_range*.csv` |
| Weekly checks (Table 5.1 row 6) | `etf_tests/T7_weekly_*.csv` |
| Rolling-spillover simulated p-values | `etf_tests/T8_rolling_dy_simulated_p.csv` |
| Figures 4.1, 4.3; DCC and jump tests; Table 5.1 rows 5, 10–12 | `MAIN_BRRNY_NDX_*`, `robustness_*.csv`, `process_*.csv` |

Seeds are fixed, so bootstrap and simulation p-values repeat exactly.
Jump-test p-values in `btc_ndx_model.py` are descriptive only; the verdict comes from `etf_tests.py`.
