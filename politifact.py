import pandas as pd
import requests
from bs4 import BeautifulSoup
import json
import time
from datetime import datetime
import os


def main():
	# Load the most recently scraped results (target output) — used for context/logging
	df_new = pd.read_pickle('data_politifact/politifact_factcheck_data_new.dmp')
	#save_df()  # Helper to build the initial base pickle from JSON (left disabled on purpose)

	# Load the historical/base dataset we will append to
	df = pd.read_pickle('data/politifact_factcheck_data.dmp')

	# Show the latest factcheck date already present in base data
	latest_date = df['factcheck_date'].max()
	print(f"Latest factcheck in dataset: {latest_date}")

	# Convenience columns: year for grouping, and page placeholder
	df['year'] = df['factcheck_date'].dt.year
	df['page'] = -1

	# Politifact list API via HTML: page + pubdate (year) are used as filters
	base_url = "https://www.politifact.com/factchecks/?page={}&pubdate={}"

	# Identify the scraper politely with a UA string
	headers = {
		'User-Agent': 'Mozilla/5.0 (compatible; PoliteScraper/1.0; +espen.sirnes@uit.no)'
	}

	# Start paging/scraping loop
	iterate_pages(df, base_url, headers)


def iterate_pages(df, base_url, headers):
	# Loop through paginated Politifact list pages and per-year buckets
	# Maintains incremental state in local pickles to resume without re-fetching.

	# Where we accumulate newly discovered rows this run
	if not os.path.exists('data/new_df.pickle'):
		new_df  = df.iloc[0:0].copy()  # empty frame with same columns as df
	else:
		new_df = pd.read_pickle('data/new_df.pickle')

	# A small log to avoid re-fetching already-processed (page, year) pairs
	if not os.path.exists('data/record.pickle'):
		record = pd.DataFrame(columns=['page', 'year'])
	else:
		record = pd.read_pickle('data/record.pickle')

	# Iterate through target years and pages
	for year in range(2022, 2026):
		new_entries = []  # temporary buffer for entries found within this year
		for p in range(1, 1000):
			# Skip if we've recorded this (page, year) already
			if ((record['page'] == p) & (record['year'] == year)).any():
				print(f"Already fetched page {p} of {year}. Skipping.")
				continue

			print(f"Fetching page {p} of {year}")
			url = base_url.format(p, year)

			# Fetch list page
			res = requests.get(url, headers=headers)
			soup = BeautifulSoup(res.text, 'html.parser')

			# Each item corresponds to a factcheck card on the list page
			items = soup.select('.o-listicle__item')

			# Stop paging if the list is empty — end of results for this year
			if not items:
				print("No more items found.")
				break

			# Parse each card and (optionally) enrich by visiting the article
			for item in items:
				parsed = parse_factcheck(item, headers, p, year)
				if parsed:
					new_entries.append(parsed)

			# Throttle requests to be polite to the site
			time.sleep(2)  # 💤 Be polite: wait 2 seconds between requests

			# Persist progress incrementally so the job can resume if interrupted
			new_df = pd.concat([new_df, pd.DataFrame(new_entries)], ignore_index=True)
			record = pd.concat([record, pd.DataFrame({'page': [p], 'year': [year]})], ignore_index=True)
			record.to_pickle('data/record.pickle')
			new_df.to_pickle('data/new_df.pickle')

		# Save last batch of entries collected for this year (overwrites each loop)
		pd.DataFrame(new_entries).to_pickle('data/politifact_factcheck_data.pickle')

	# Merge newly scraped rows with the historical/base dataset and persist
	df_combined = pd.concat([df, new_df], ignore_index=True)
	df_combined.to_pickle('data/politifact_factcheck_data_new.dmp')

	print(f"Added {len(new_df)} new entries. Total rows now: {len(df_combined)}")


def save_df():
	# Saves the original JSONL-like source into a DataFrame and pickles it.
	# Expects one JSON object per line in 'politifact_factcheck_data.json'.
	with open('data/politifact_factcheck_data.json', 'r', encoding='utf-8') as f:
		data = [json.loads(line) for line in f]

	df = pd.DataFrame(data)

	# Normalize date columns to datetime (coerce invalids to NaT)
	df['factcheck_date'] = pd.to_datetime(df['factcheck_date'], format='%m/%d/%Y', errors='coerce')
	df['statement_date'] = pd.to_datetime(df['statement_date'], format='%m/%d/%Y', errors='coerce')

	# Base dataset used by main() as the starting point
	df.to_pickle('data/politifact_factcheck_data.dmp')


def parse_factcheck(item, headers, page, year):
	# Extract fields from a factcheck card element on the list page.
	# Also follows the link into the article to enrich with author and factcheck date.

	# Verdict label (e.g., "true", "mostly false", etc.) from meter image alt text
	verdict = item.select_one('.m-statement__meter img')['alt'].strip().lower()

	# Person/organization who made the statement
	originator = item.select_one('.m-statement__name').get_text(strip=True)

	# The quoted statement text
	statement = item.select_one('.m-statement__quote').get_text(strip=True).strip('"')

	# Description line usually contains "Says ... on <Month day, Year> in <place/medium>"
	desc = item.select_one('.m-statement__desc').text.strip()
	desc_split = desc.split(' on ')
	datesource = ' '.join(desc_split[1:])
	datesource = datesource.split(' in ')
	statement_source = ' '.join(desc_split[1:])

	# Parse the statement date from the first component after "on "
	statement_date = datetime.strptime(datesource[0], '%B %d, %Y')

	# Link to the detailed factcheck article
	factcheck_link = "https://www.politifact.com" + item.select_one('.m-statement__quote a')['href']

	# -----------------------------
	# Enrich by visiting article
	# -----------------------------
	time.sleep(1)  # polite pause before visiting article
	res = requests.get(factcheck_link, headers=headers)
	soup_article = BeautifulSoup(res.text, 'html.parser')

	# Factcheck publication date as shown on the article page
	date_tag = soup_article.select_one('.m-author__date')
	date = date_tag.text.strip()
	try:
		factcheck_date= datetime.strptime(date, '%B %d, %Y')
	except ValueError as e:
		# Handle cases where month is abbreviated or formatting deviates
		print(f"Error parsing {date}: {e}")
		month, day, year = date.split()
		try:
			factcheck_date= datetime.strptime(f"{month[:3]} {day} {year}", '%b %d, %Y')
		except ValueError as e:
			# If still not parseable, skip this entry
			print(f"Error parsing {date}: {e}")
			return None

	# Extract factchecker (author name) if present
	factchecker_tag = soup_article.select_one('.m-author__content a')
	factchecker = factchecker_tag.get_text(strip=True) if factchecker_tag else 'unknown'

	# Package parsed/enriched record
	result = {
		'verdict': verdict,
		'statement_originator': originator,
		'statement': statement,
		'statement_date': statement_date,
		'statement_source': statement_source,
		'factchecker': factchecker,
		'factcheck_date': factcheck_date,
		'factcheck_analysis_link': factcheck_link, 
		'page': page, 
		'year': year
	}

	return result


# Entry point
main()
