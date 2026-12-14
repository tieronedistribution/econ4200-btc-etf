# Data (not included)

The data come from Bloomberg and are licensed, so they are not in this repository.
Place the cleaned file here as `data/ECON4200_G4_clean_data.xlsx`.

## Series (Bloomberg Excel add-in, BDH, daily, downloaded 20 Nov 2026)

| Column(s) | Bloomberg ticker | Fields |
|---|---|---|
| brrny | BRRNY Index | PX_LAST |
| btc, btc_hi, btc_lo | XBTUSD Curncy | PX_LAST, PX_HIGH, PX_LOW |
| ndx, ndx_hi, ndx_lo | NDX Index | PX_LAST, PX_HIGH, PX_LOW |
| eth, eth_hi, eth_lo | XETUSD Curncy | PX_LAST, PX_HIGH, PX_LOW |
| qqq | QQQ US Equity | PX_LAST |
| ndxe | NDXE Index | PX_LAST |
| vix | VIX Index | PX_LAST |
| ust2y | USGG2YR Index | PX_LAST |
| dxy | DXY Curncy | PX_LAST |
| ibit, ibit_vol, ibit_aum | IBIT US Equity | PX_LAST, PX_VOLUME, FUND_TOTAL_ASSETS |
| fbtc, fbtc_vol, fbtc_aum | FBTC US Equity | PX_LAST, PX_VOLUME, FUND_TOTAL_ASSETS |

Prices 1 Dec 2020 – 19 Nov 2026, aligned on Nasdaq trading days (1,499 daily returns).

## File layout
- Sheet `Prices_aligned`: `date` plus the price columns above.
- Sheet `Returns`: `date, r_btc, r_brrny, r_eth, r_ndx, r_qqq, r_ndxe, d_vix, d_ust2y, r_dxy` (100 × log change; `d_` = daily change).
