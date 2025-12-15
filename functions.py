import json
import zipfile
import pandas as pd
import io
import numpy as np

import re

# Regex for names: two or more capitalised words in a row
NAME_PATTERN = re.compile(r'\b([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)+)\b')

def zip_df(df, path):
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as z:
        with z.open('data', 'w') as f:
            df.to_pickle(f)

def unzip_df(path):
    with zipfile.ZipFile(path, 'r') as z:
        with z.open('data', 'r') as f:
            df = pd.read_pickle(f)
    return df

def summarize_statements_by_date(
    df,
    verdict_map,
    date_col="statement_dates",
    verdict_col="verdict",
    text_col="statement",
    unique_text=True,
    sep=" || "
):
    # 1) Convert verdicts to float using your dict; also allow already-numeric values
    v_map = df[verdict_col].map(verdict_map)
    v_num = pd.to_numeric(df[verdict_col], errors="coerce")
    df = df.copy()
    df["verdict_value"] = np.where(v_num.notna(), v_num, v_map).astype(float)

    # 2) Group and aggregate:
    #    - average verdict_value
    #    - compiled string of statements that day
    def join_text(s):
        s = s.dropna().astype(str)
        if unique_text:
            # keep order while removing duplicates
            s = pd.Series(pd.unique(s))
        return sep.join(s)

    out = (
        df.groupby(date_col, dropna=False)
          .agg(
              avg_verdict=("verdict_value", "mean"),
              statements=(text_col, join_text),
              n_statements=(text_col, lambda s: s.notna().sum())
          )
          .reset_index()
          .sort_values(date_col)
    )
    return out



def extract_names(text):
    if not isinstance(text, str):
        return []
    return NAME_PATTERN.findall(text)

def collect_names(df, text_col, new_col='names'):
    all_names = set()
    total_names = []
    names_list = []
    for txt in df[text_col].fillna(''):
        names = extract_names(txt[1:])
        if len(names) ==0:
             names = extract_names(txt)
        all_names.update(names)
        names_list.append(names)
        total_names.extend(n.split(' ')[-1] for n in names)
    print_frec(total_names)
    df[new_col]= names_list
    return all_names

def print_frec(namelist):
    df = pd.DataFrame(namelist, columns=["Name"])

    frequency_table = df["Name"].value_counts().reset_index()
    frequency_table.columns = ["Name", "Frequency"]

    print(frequency_table)