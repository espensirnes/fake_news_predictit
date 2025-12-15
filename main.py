
import pandas as pd
import numpy as np
import yfinance as yf
import os
import re
import statsmodels.api as sm
import sentiment

def main():
    df = pd.read_pickle('data_politifact/politifact_factcheck_data_new.dmp')

    compare(df)



def compare(df):


    # --- 1) Clean input DF ---
    # Ensure datetimes
    df = df.copy()
    df = df.drop_duplicates(subset=['verdict', 'statement_originator', 'statement'])
    df['factcheck_date'] = pd.to_datetime(df['factcheck_date'])
    df['statement_date'] = pd.to_datetime(df['statement_date'])
    df['clean_source'] = df['statement_source'].apply(extract_source)
    df = df[~df['verdict'].str.lower().isin(['no flip', 'half flip', 'half-flip', 'full flop', 'full-flop'])]

    # Keep only rows with a factcheck date
    df = df.dropna(subset=['factcheck_date'])

    # --- 2) Download index prices (SPY by default; you can switch to ^GSPC) ---
    ticker = "SPY"     # or "^GSPC"
    start = df['factcheck_date'].min() - pd.Timedelta(days=7)
    end   = df['factcheck_date'].max() + pd.Timedelta(days=10)

    if os.path.exists('data/spy_prices.dmp'):
        px = pd.read_pickle('data/spy_prices.dmp')
    else:
        px = yf.download(ticker, start=start.strftime("%Y-%m-%d"), end=end.strftime("%Y-%m-%d"))[['Close']]
        px.to_pickle('data/spy_prices.dmp')
    
    px.columns = [c[-1] for c in px.columns]
    px = px.rename(columns={'SPY': 'close_t'}).sort_index()
    px.index = pd.to_datetime(px.index)

    # --- 3) Helper to find next trading day given a date ---
    # We’ll use the price index (trading calendar) to find the next valid date strictly after t
    trading_days = px.index

    def next_trading_day(ts):
        # if ts is during the day, ensure we move to strictly next trading day
        pos = trading_days.searchsorted(pd.Timestamp(ts).normalize(), side='right')
        return trading_days[pos] if pos < len(trading_days) else pd.NaT

    # --- 4) Compute event returns: close_t -> close_next ---
    # First, align the factcheck_date to the same calendar as px (if factcheck happens on a non-trading day,
    # we’ll look for the most recent trading day at/ before factcheck_date to get close_t; if none, set NaN).
    def prev_or_same_trading_day(ts):
        pos = trading_days.searchsorted(pd.Timestamp(ts).normalize(), side='right') - 1
        return trading_days[pos] if pos >= 0 else pd.NaT

    df['t_day'] = df['factcheck_date'].apply(prev_or_same_trading_day)
    df['t1_day'] = df['factcheck_date'].apply(next_trading_day)
    df = df.merge(px[['close_t']], left_on='t_day', right_index=True, how='left')
    df = df.merge(px.rename(columns={'close_t':'close_t1'})[['close_t1']], left_on='t1_day', right_index=True, how='left')


    # Simple percentage return from t close to next trading day close
    df['ret_t_to_t1'] = (df['close_t1'] / df['close_t'] - 1)

    # Optionally, drop rows without a valid return
    df_returns = df.dropna(subset=['ret_t_to_t1']).copy()

    


    # --- 6) Correlations: which originators/sources are associated with returns? ---
    # We compute point-biserial correlations by correlating the return with a binary indicator
    # (1 if row belongs to that originator/source, else 0). This is Pearson corr with a dummy.

    if os.path.exists('data/characteristics.dmp') and False:
            top_originators, top_sources = pd.read_pickle('data/characteristics.dmp')
    else:
        top_originators = top_biserial_correlations(df_returns, 'statement_originator', min_n=20, top_k=30)
        top_sources     = top_biserial_correlations(df_returns, 'clean_source',     min_n=20, top_k=30)
        pd.to_pickle((top_originators, top_sources), 'data/characteristics.dmp')

    print("\nTop originators by |correlation| with next-day return:")
    print(top_originators)

    print("\nTop statement sources by |correlation| with next-day return:")
    print(top_sources)

    df_returns = df_returns[df_returns['statement_originator'].isin(top_originators['statement_originator'])]

    #Normalize verdict

    df_returns['verdict'] = (
        df_returns['verdict']
        .astype(str)
        .str.strip()
        .str.lower()
        .str.replace('!', '', regex=False)
        .str.replace('-', ' ', regex=False)
    )

    #Set the order

    df_returns['verdict'] = pd.Categorical(df_returns['verdict'],
                                       categories=[
                                                'pants fire',
                                                'false',
                                                'mostly false',
                                                'barely true',
                                                'half true',
                                                'mostly true',
                                                'true'
                                            ],
                                       ordered=True)

    # --- 7) Does the verdict affect returns? ---
    # A) Group means (and counts)
    
    verdict_summary = (
        df_returns
        .groupby('verdict', dropna=False)['ret_t_to_t1']
        .agg(['count','mean','std'])
        .sort_values('mean', ascending=False)
    )
    print("\nReturn by verdict category (close_t -> close_t+1):")
    print(verdict_summary)

    # B) Simple regression: return ~ verdict dummies (no intercept drop so one category is baseline)
    #    Uses statsmodels if you have it; otherwise we’ll do a quick OLS with pandas.get_dummies + numpy.

    

    df_pred  = sentiment.predict_statment_dir_bert(df_returns)
    X = pd.get_dummies(df_pred['verdict'].astype('category'), prefix='verdict', drop_first=True)
    y = df_pred['ret_t_to_t1']*df_pred['direction'].map({'good': 1, 'bad': -1})
    X = sm.add_constant(X).astype(float)  # add intercept
    model = sm.OLS(y, X, missing='drop').fit(cov_type='HC1')  # robust s.e.
    print("\nOLS: ret_t_to_t1 ~ verdict dummies (baseline is the first category alphabetically):")
    print(model.summary())
    a=0
 


def top_biserial_correlations(df_ev, col, min_n=20, top_k=20):
    # counts per group
    counts = df_ev[col].value_counts()
    keep = counts[counts >= min_n].index
    out = []
    r = df_ev['ret_t_to_t1']

    for val in keep:
        d = (df_ev[col] == val).astype(float)
        # Corr guards: need variance in the dummy and non-null returns
        if d.std(ddof=0) > 0 and r.notna().any():
            corr = np.corrcoef(d[r.notna()], r[r.notna()])[0,1]
            out.append((val, corr, counts[val], r[df_ev[col]==val].mean()))
    res = pd.DataFrame(out, columns=[col, 'corr_with_return', 'n', 'mean_return_for_group'])
    res['abs_corr'] = res['corr_with_return'].abs()
    res = res.sort_values('abs_corr', ascending=False).drop(columns=['abs_corr'])
    return res.head(top_k)

def extract_source(text):
    if not isinstance(text, str):
        return None
    # Remove leading date (e.g. "May 4, 2022") and optional punctuation, keep what's after "in"
    m = re.search(r'\bin\s+(?:a|an|the)?\s*(.+)', text, re.IGNORECASE)
    if not m:
        return None
    source = m.group(1).strip()
    # Remove trailing punctuation like ':' or '.'
    source = re.sub(r'[:\.]+$', '', source)
    return source

main()