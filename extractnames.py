import pandas as pd
import re
from functions import zip_df, unzip_df, collect_names




def main():
    df_mkts = pd.read_excel('data/predictit_markets.xlsx')
    df_polit = pd.read_pickle('data_politifact/politifact_factcheck_data_new.dmp')
    names_mkts = collect_names(df_mkts, 'Market')
    names_polit = collect_names(df_polit, 'statement', 'statement_names')
    zip_df(df_polit,'data/politifact_data.dmp')
    names_originator = set(df_polit['statement_originator'].dropna().unique())

    allnames = []
    polit_names = names_polit & names_originator
    polit_last_names = {' '.join(name.split(' ')[1:]) for name in polit_names}
    df_mkts['matched'] = False
    for idx,r in df_mkts.iterrows():
        mkt_startdate = df_mkts.loc[idx,'Start Date (ET)']
        mkt_enddate = df_mkts.loc[idx,'Closed Date (ET)']
        for name in r['names']:
            last_name = ' '.join(name.split(' ')[1:])
            if last_name in polit_last_names:
                datematch = False
                df_relevant = df_polit[(df_polit['statement_date']>mkt_startdate)
                                    *(df_polit['statement_date']<mkt_enddate)]
                for idxp,rp in df_relevant.iterrows():
                    for pname in rp['names']:
                        if last_name == ' '.join(pname.split(' ')[1:]):
                            datematch = True
                            break
                    if datematch:
                        break
                if datematch:
                    df_mkts.loc[idx,'matched'] = True
                    break

    df_mkts.to_excel('data/predictit_markets_with_names.xlsx', index=False)






def print_frec(namelist):
    df = pd.DataFrame(namelist, columns=["Name"])

    frequency_table = df["Name"].value_counts().reset_index()
    frequency_table.columns = ["Name", "Frequency"]

    print(frequency_table)

main()