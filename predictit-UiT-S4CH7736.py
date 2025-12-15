import os
import ast
from pathlib import Path
import numpy as np

import pandas as pd
from functions import unzip_df, zip_df, collect_names

BASE_PATH = Path(__file__).resolve().parent

LAGS = [-3, -2, -1, 0, 1, 2, 3]

def main():
	df_mkts, df_polit = load_data()
	df_result = match_markets_and_politics(df_mkts, df_polit)

	# Save result
	out_path_dmp = BASE_PATH / "data" / "predictit_markets_politifact.dmp"
	out_path_xlsx = BASE_PATH / "data" / "predictit_markets_politifact_sample.xlsx"

	zip_df(df_result, out_path_dmp)
	df_result.head(10_000).to_excel(out_path_xlsx, index=False)
	a=0 

def match_markets_and_politics(df_mkts, df_polit):
	df_polit = df_polit.set_index("statement_date").sort_index()
	df_mkts['statements_matched'] = 0
	df_mkts['statement_verdict_score'] = 0
	df_mkts['originators_matched'] = 0
	for mid, mkt in df_mkts.iterrows():
		dt = mkt['Date (ET)']
		statements = df_polit[df_polit.index == dt]
		for pid, stmt in statements.iterrows():
			stmt_names = stmt['names']
			mkt_name = mkt['Market Name']+mkt['Contract Name']
			if any(name in mkt_name for name in stmt_names):
				df_mkts.loc[mid,'statements_matched'] += 1
			if stmt['statement_originator'] in mkt_name:
				df_mkts.loc[mid,'originators_matched'] += 1
			if df_mkts.loc[mid,'originators_matched']>0 or df_mkts.loc[mid,'statements_matched']>0:
				df_mkts.loc[mid,'statement_verdict_score'] += stmt['verdict_score']

	pass

def load_data():
	"""Load markets, names, and politifact data."""
	if os.path.exists(BASE_PATH / "data" / "predictit_data.dmp"):
		df_mkts = unzip_df(BASE_PATH / "data" / "predictit_data.dmp")
	else:
		df_mkts = pd.read_excel(BASE_PATH / "data" / "predictit_data.xlsx").iloc[:, :10]
		process_contract_name(df_mkts)
		df_mkts = collapse(df_mkts)
		df_mkts = calculate_lagged_prices_and_returns(df_mkts)
		zip_df(df_mkts, BASE_PATH / "data" / "predictit_data.dmp")

	df_polit = unzip_df(BASE_PATH / "data" / "politifact_data.dmp")

	df_polit = (
		df_polit[["statement_date", "statement_originator", "statement", "verdict"]]
		.drop_duplicates()
	)
	collect_names(df_polit, "statement", "names")
	map_verdict(df_polit)
	return df_mkts, df_polit

def calculate_lagged_prices_and_returns(df):
	df = df.sort_values(by=['ID', 'Date (ET)'])
	for lag in LAGS:
		df[f'P_{lag}'] = df.groupby(['Market ID', 'Contract ID'])['Close Share Price'].shift(-lag)
	for lag in LAGS[1:]:
		df[f'r_{lag}'] = (df[f'P_{lag}'] - df[f'P_{lag}'] ) 
	return df


def collapse(df):
	df_mkt_contr = df[['Market Name', 'Contract Name']].drop_duplicates()
	df_mkt = df[['Market Name']].drop_duplicates()
	collapsed = []

	df = (df.drop_duplicates(subset=['Market Name', 'Contract Name', 'Date (ET)']))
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


def map_verdict(df):
	mapping = {
		'pants-fire': -5,
		'false': -4,
		'mostly-false': -3,
		'barely-true': -2,
		'half-true': -1,
		'half-flip': 0,
		'full-flop': 0,
		'mostly-true': 2,
		'true': 4,
		None: 0
	}

	df['verdict_score'] = df['verdict'].map(mapping)

def process_contract_name(df):
	is_name = df['Contract Name'].str.match(r'(?:[A-Z][a-z]*(?:[A-Z][a-z]*)*)(?:\s+[A-Z][a-z]*(?:[A-Z][a-z]*)*)*$', na=False) 

	included = (
		(df['Contract Name'] != df['Market Name']) &
		(~df['Contract Name'].str.contains('run for president', case=False, na=False)) &
		(~df['Contract Name'].str.contains('Will', case=False, na=False)) &
		# Exclude single names that look like personal names
		(~is_name) &
		(~df['Contract Name'].str.contains('january', case=False, na=False))&
		(~df['Contract Name'].str.contains('december', case=False, na=False))&
		(~df['Contract Name'].str.contains('july', case=False, na=False))&
		(~df['Contract Name'].str.contains('august', case=False, na=False))&
		(~df['Contract Name'].str.contains('february', case=False, na=False))

		)
	
	df['Contract Name'] = (df['Contract Name'].str.replace(r'^B\d+\)\s*', '', regex=True))
	df['Contract Name simple'] = (df['Contract Name']
							.str.replace('$', '')
							.str.replace('%', '')
							.str.replace(',', '')
							.str.replace('k', '')
							.str.replace('below', '<', case=False)
							.str.replace('less than', '<', case=False)
							.str.replace('million', '', case=False)
							.str.replace('1st', '10', case=False)
							.str.replace('2nd', '9', case=False)
							.str.replace('3rd', '8', case=False)
							.str.replace('4th', '7', case=False)
							.str.replace('5th', '6', case=False)
							.str.replace('votes', '', case=False)
							.str.replace('higher','')#, '>', case=False)
							.str.replace('less','')#, '<', case=False)
							.str.replace('fewer','')#, '<', case=False)
							.str.replace('more','')#, '>', case=False)
							.str.replace('lower','')#, '<', case=False)
							.str.replace('M', '')
							.str.replace('none', '', case=False)
							.str.replace('<', '')
							.str.replace('>', '')
							.str.replace('≥', '')
							.str.replace('≤', '')
							.str.replace('M', '')
							.str.replace('mln', '', case=False)
						)

	df_tmp = (
				df[included]['Contract Name simple']
				.str.split(r'\b(?:to|or)\b|-', n=1, expand=True)
			)

	df_tmp = df_tmp.applymap(lambda x: str(x).replace(' ', ''))
	df[['Low Estimate', 'High Estimate']] = None
	
	for i, name in  [(0, 'Low Estimate'), (1, 'High Estimate')]:
		df_tmp[i][df_tmp[i]==''] = None
		df_tmp[i][df_tmp[i]=='None'] = None
		df.loc[included, name] = df_tmp[i].astype(float)
		df.loc[df[name].isna(), name] = np.nan

	df['Market Name'] = np.where(is_name, df['Market Name'] + ' ' + df['Contract Name'], df['Market Name'])

	df.drop(columns=['Contract Name simple'], inplace=True)
	a=0


main()
