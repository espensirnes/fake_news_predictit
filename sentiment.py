# pip install scikit-learn
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import os

def predict_statement_direction(df):
    # Saving catch
    CATCH_FNAME = 'data/df_pred_log.dmp'
    DF_FNAME = 'data/df.dmp'
    if os.path.exists(DF_FNAME) and os.path.exists(CATCH_FNAME):    
        df_saved = pd.read_pickle(DF_FNAME)
        try:
            pd.testing.assert_frame_equal(df, df_saved) # collect random rows only once for a unique dataset
            return pd.read_pickle(CATCH_FNAME)
        except AssertionError:
            pass
    df.to_picle(DF_FNAME)
    # --- 0) Ensure required columns exist and are clean ---

    df = df.copy()
    df = df[df['statements'].notna() & df['ret_t_to_t1'].notna()].copy()

    # Define binary target: positive return = "good" (1), negative = "bad" (0)
    df['target'] = (df['ret_t_to_t1'] > 0).astype(int)

    # --- 1) Split into training (25%) and remaining 75% for prediction ---
    train_df, predict_df = train_test_split(df, train_size=0.25, random_state=42, stratify=df['target'])

    # --- 2) Train model on 25% subset ---
    model = Pipeline([
        ('tfidf', TfidfVectorizer(
            lowercase=True,
            stop_words='english',
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.9
        )),
        ('clf', LogisticRegression(
            max_iter=1000,
            class_weight='balanced'
        ))
    ])

    model.fit(train_df['statements'], train_df['target'])

    # --- 3) Predict on the remaining 75% ---
    proba_good = model.predict_proba(predict_df['statements'])[:, 1]
    direction = np.where(proba_good >= 0.5, 'good', 'bad')

    # --- 4) Return a DataFrame with predictions only (no training data) ---
    result_df = predict_df.copy()
    result_df['direction_score'] = proba_good
    result_df['direction'] = direction

    # Optional: sort or reset index
    result_df = result_df.reset_index(drop=True)

    print(f"Trained on {len(train_df)} rows; predicted direction for {len(result_df)} rows.")
    result_df.head()
    result_df.to_pickle(CATCH_FNAME)
    return result_df



def predict_statment_dir_bert(df):
    # --- cache files
    CATCH_FNAME = 'data/df_pred_bert.dmp'
    DF_FNAME    = 'data/df.dmp'

    # Use the original df as the cache key
    if os.path.exists(DF_FNAME) and os.path.exists(CATCH_FNAME):
        df_saved = pd.read_pickle(DF_FNAME)
        try:
            pd.testing.assert_frame_equal(df, df_saved)
            # Cached result already has full columns; return it
            return pd.read_pickle(CATCH_FNAME)
        except AssertionError:
            pass  # fall through and recompute

    # Save current input as cache key
    df.to_pickle(DF_FNAME)

    print('importing torch and transformers, this may take a while...')
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
    from datasets import Dataset
    import torch
    print('import done.')

    # --- 0) Prep: keep rows with text+return; build binary target; keep original index for mapping back
    df_work = df.copy()
    valid_mask = df_work['statements'].notna() & df_work['ret_t_to_t1'].notna()
    df_valid = df_work.loc[valid_mask].copy()
    df_valid['target'] = (df_valid['ret_t_to_t1'] > 0).astype(int)



    # --- 1) Split: 25% train, 75% predict; keep original index for join-back
    tmp = df_valid[['statements', 'target']].copy()
    tmp['__orig_index__'] = tmp.index

    train_df, predict_df = train_test_split(
        tmp, train_size=0.25, random_state=42, stratify=tmp['target']
    )

    # --- 2) Model / tokenizer
    model_name = "distilbert-base-uncased"
    tokenizer  = AutoTokenizer.from_pretrained(model_name)
    model      = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

    # --- 3) Tokenize to HF Datasets
    def tok(batch):
        return tokenizer(batch["statements"], truncation=True, padding="max_length", max_length=128)

    # Trainer expects "labels" column
    train_ds = Dataset.from_pandas(
        train_df[['statements', 'target']].rename(columns={'target': 'labels'}).reset_index(drop=True)
    ).map(tok, batched=True).with_format("torch")

    predict_ds = Dataset.from_pandas(
        predict_df[['statements']].reset_index(drop=True)
    ).map(tok, batched=True).with_format("torch")

    # --- 4) Training args
    args = TrainingArguments(
        output_dir="./bert_out",
        per_device_train_batch_size=16,
        num_train_epochs=2,
        learning_rate=2e-5,
        weight_decay=0.01,
        logging_steps=50,
        save_strategy="no",
        seed=42
    )
    trainer = Trainer(model=model, args=args, train_dataset=train_ds)

    # --- 5) Train
    trainer.train()

    # --- 6) Predict for the 75% only
    pred_logits = trainer.predict(predict_ds).predictions
    probs = torch.softmax(torch.tensor(pred_logits), dim=1).numpy()
    proba_good = probs[:, 1]
    direction = np.where(proba_good >= 0.5, "good", "bad")

    # --- 7) Build a FULL result with all original rows/columns
    # Start from the original df, add empty prediction columns
    result_full = df.copy()
    result_full['direction_score'] = np.nan
    result_full['direction'] = np.nan

    # Map predictions back using the saved original indices
    pred_index = predict_df['__orig_index__'].to_numpy()
    result_full.loc[pred_index, 'direction_score'] = proba_good
    result_full.loc[pred_index, 'direction'] = direction

    print(f"Trained on {len(train_df)} rows; predicted for {len(predict_df)} rows out of {len(df_valid)} valid rows.")
    # Optionally peek:
    # print(result_full.loc[pred_index].head())

    # --- 8) Cache full result and return
    result_full.to_pickle(CATCH_FNAME)
    return result_full

