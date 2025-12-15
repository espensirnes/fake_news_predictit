This code is terribly written and complex. SImplify it and the simple structure is shall have is that 

all rows in df_markets should be in the result
when there is a name match betwen a market and name in df_names that is found in a statement in df_polit, add the df_polit data to the row. Understood?

Here is the hoplessly complicated and wrong code 

import requests
import pandas as pd
from datetime import datetime, timedelta
import os
from functions import unzip_df, zip_df
import ast

# Procedure:
# 1. use politifact.py to scrape politifact data and save to data/politifact_factcheck_data_new.dmp
# 2. use extractnames.py to extract names from politifact data and predictit markets
# 3. match the predictit data (predictit_data.xlsx) with politifact data here

PATH = os.path.dirname(os.path.abspath(__file__)).replace('\\','/')
LAGS = [-3, -2, -1, 0, 1, 2, 3]

def main():
    df_mkts = pd.read_excel(PATH+'/data/predictit_data.xlsx').iloc[:,:10]
    df_names = pd.read_excel('data/predictit_markets_with_names.xlsx')
    df_polit = unzip_df('data/politifact_data.dmp')
    df_polit = df_polit[['statement_date', 'statement_originator', 'statement', 'verdict']].drop_duplicates()
    
    df_analysis = pd.DataFrame(columns=(df_mkts.columns.tolist() + 
                                [f'price t({t})' for t in LAGS] + 
                                [f'return t({t})' for t in LAGS[1:]] +
                                df_polit.columns.tolist())
                                )    
    # --- 0. Pre-work: parse names and pre-group DataFrames ---

    # Parse the 'names' column once instead of using eval() in the loop
    df_names = df_names.copy()
    df_names['names_list'] = df_names['names'].map(ast.literal_eval)

    # Group names by Market ID to avoid full scans for each market row
    names_by_market = {mkt_id: g for mkt_id, g in df_names.groupby('Market ID')}

    # Group political statements by date to avoid full scans by date
    polit_by_date = {d: g for d, g in df_polit.groupby('statement_date')}

    # Prepare to collect rows efficiently
    rows = []

    # Number of polit columns (for padding with None when needed)
    n_polit_cols = df_polit.shape[1]

    # OPTIONAL: if you want to control the columns in df_analysis precisely,
    # define these:
    price_cols = [f"p({t})" for t in LAGS]   # e.g. ["price1", "price2", ...]
    return_cols = [f"r({t})" for t in LAGS[1:]] # e.g. ["ret1", "ret2", ...]


    # --- 1. Main loop over markets ---

    for idx, r in df_mkts.iterrows():
        # Progress
        if idx % 1000 == 0:
            print(f"Processing market {idx} / {len(df_mkts)}")

        mkt_id = r['Market ID']
        date = r['Date (ET)']

        # Get prices/returns once per market row
        prices, returns = get_prices(df_mkts, date, mkt_id)

        # Names relevant for this market ID
        names_for_market = names_by_market.get(mkt_id)
        if names_for_market is None:
            # No names at all for this market ID
            rows.append(r.tolist() + prices + returns + [None] * n_polit_cols + [False, False])
            continue

        # Filter names by active interval
        active_names = names_for_market[
            (names_for_market['Start Date (ET)'] < date) &
            (names_for_market['Closed Date (ET)'] > date)
        ]

        # If no active names, replicate your original "no names" behaviour
        if active_names.empty:
            rows.append(r.tolist() + prices + returns + [None] * n_polit_cols + [False, False])
            continue

        # Political statements for this date only (instead of scanning df_polit every time)
        polit_today = polit_by_date.get(date)
        if polit_today is None:
            # In your original code, you only add a None-row when len(idx_names) == 0,
            # not when there are names but no political matches, so we keep that.
            # i.e., skip adding rows here.
            continue

        # --- 2. Inner loops: names and political statements ---

        for _, name_row in active_names.iterrows():
            for full_name in name_row['names_list']:
                # keep your original "last name = everything after first token" logic
                last_name = ' '.join(full_name.split(' ')[1:])
                if not last_name:
                    continue

                # Filter polit_today for this last name
                name_in_originator = polit_today['statement_originator'].str.contains(last_name, regex=False, na=False)
                name_in_statement  = polit_today['statement'].str.contains(last_name,  regex=False, na=False)

                mask = name_in_originator | name_in_statement
                df_polit_relevant = polit_today[mask].copy()
                df_polit_relevant['name_in_originator'] = name_in_originator[mask].values
                df_polit_relevant['name_in_statement']  = name_in_statement[mask].values
                for rp in df_polit_relevant.itertuples(index=False):
                    rows.append(
                        r.tolist()
                        + prices
                        + returns
                        + list(rp)  # rp has all columns including the flags
                    )

            if len(name_row['names_list'])==0:
                # No names extracted from this row; replicate original behaviour
                rows.append(r.tolist() + prices + returns + [None] * n_polit_cols + [False, False])


    # --- 3. Build df_analysis once at the end ---

    df_analysis = pd.DataFrame(
        rows,
        columns=(
            list(df_mkts.columns) +
            price_cols +
            return_cols +
            list(df_polit.columns) +
            ['name_in_originator', 'name_in_statement']
        )
    )
    zip_df(df_analysis, 'data/predictit_analysis.dmp')
    df_analysis.iloc[:10000].to_excel('data/predictit_analysis_subsample.xlsx', index=False)

def get_prices(df_mkts, date, mkt):
    prices = []
    returns = []
    df_mkts = df_mkts[df_mkts['Market ID'] == mkt]
    df_mkts = df_mkts[(df_mkts['Date (ET)'] >= date + timedelta(days=min(LAGS))) &
                      (df_mkts['Date (ET)'] <= date + timedelta(days=max(LAGS)))
                     ]
    for t in LAGS:
        dt = date + timedelta(days=t)
        px = df_mkts[df_mkts['Date (ET)'] == dt]
        if px is not None and not px.empty:
            prices.append(px['Close Share Price'].iloc[0])
        else:
            prices.append(None)
        if len(prices)>1 and prices[-1] is not None and prices[-2] is not None:
            ret = prices[-1]-prices[-2] # the prices are probabilities, so no need for relative returns
            returns.append(ret)
        else:
            returns.append(None)

    return prices, returns[1:]




main()