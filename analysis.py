from functions import unzip_df, zip_df
import paneltime as pt
import numpy as np
import pandas as pd
import os
from matplotlib import pyplot as plt

def main():
    df = unzip_df('data/predictit_markets_politifact.dmp')

    df['abs_r1'] = np.abs(df['r_1'])
    df['abs_r2'] = np.abs(df['r_2'])
    df['abs_r3'] = np.abs(df['r_3'])
    df.plot.scatter('r_1','statement_verdict_score')
    plt.show()
    r = pt.execute('r_1 = statements_matched+originators_matched+statement_verdict_score', df)
    print(r)
    a=0




def collapse(df):
    df_mkt_contr = df[['Market Name', 'Contract Name']].drop_duplicates()
    df_mkt = df[['Market Name']].drop_duplicates()
    collapsed = []

    df = (    
        df.dropna(subset=['r(1)'])
        .drop_duplicates(subset=['Market Name', 'Contract Name', 'Date (ET)'])
    )
    df['ID'] = df['Market ID']*10000000 +  df['Contract ID']
    # df_mkt has a single column, so iterate rows and read 'Market Name'
    for _, row in df_mkt.iterrows():
        mktnm = row['Market Name']

        subset = df_mkt_contr[df_mkt_contr['Market Name'] == mktnm]

        if len(subset) > 1:
            # This is already filtered by Market Name, so just take the Contract Name column
            cntrcts = subset['Contract Name']

            variances = []
            for cntrid in cntrcts:
                # Select the Closing Price series for this market/contract
                p = df.loc[
                    (df['Market Name'] == mktnm) &
                    (df['Contract Name'] == cntrid),
                    'Close Share Price'
                ]
                variances.append(p.var())

            # Handle the case where all variances are NaN (e.g. only one obs per contract)
            if np.all(np.isnan(variances)):
                best_cntr = cntrcts.iloc[0]
            else:
                best_cntr = cntrcts.iloc[int(np.nanargmax(variances))]

            # Append all rows for the chosen contract in this market
            collapsed.append(
                df[
                    (df['Market Name'] == mktnm) &
                    (df['Contract Name'] == best_cntr)
                ]
            )
        else:
            # Only one contract in this market: keep all its rows
            collapsed.append(df[df['Market Name'] == mktnm])

    # collapsed is a list of DataFrames, so concat instead of DataFrame([...])
    df_collapsed = pd.concat(collapsed, ignore_index=True)

    return df_collapsed











main()