from sklearn.datasets import make_classification
import pandas as pd
import numpy as np
import random
import argparse
import json
import os

# --- Faker ---
from faker import Faker
from faker.providers import internet

RANDOM_SEED = 123
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

fake = Faker()
fake.seed_instance(RANDOM_SEED)
fake.add_provider(internet)

# --- catboost ---
from catboost import CatBoostClassifier, Pool

# --- sklearn ---
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.model_selection import train_test_split


# Dispatch table mapping config expression strings to callables.
# This eliminates eval() for both identity and categorical features.
FAKER_DISPATCH = {
    "str(fake.date_time_between(start_date='-1y', end_date='now', tzinfo=None))":
        lambda: str(fake.date_time_between(start_date='-1y', end_date='now', tzinfo=None)),
    "fake.random_number(digits=10, fix_len=True)":
        lambda: fake.random_number(digits=10, fix_len=True),
    "fake.name()":
        lambda: fake.name(),
    "safe_address1()":
        lambda: safe_address1(),
    "fake.state_abbr(include_territories=False)":
        lambda: fake.state_abbr(include_territories=False),
    "fake.postcode_in_state(state_abbr='FL')":
        lambda: fake.postcode_in_state(state_abbr='FL'),
    "safe_phone()":
        lambda: safe_phone(),
    "fake.credit_card_provider()":
        lambda: fake.credit_card_provider(),
    "'synth_'+fake.free_email()":
        lambda: 'synth_' + fake.free_email(),
    "fake.user_agent()":
        lambda: fake.user_agent(),
    "fake.ipv4(network=False, address_class=None, private=None)":
        lambda: fake.ipv4(network=False, address_class=None, private=None),
    "fake.random_uppercase_letter()":
        lambda: fake.random_uppercase_letter(),
}


def _resolve_faker_expr(expr):
    """Look up a config expression in the dispatch table instead of calling eval()."""
    fn = FAKER_DISPATCH.get(expr)
    if fn is None:
        raise ValueError(
            "Unknown faker expression in config: %r. "
            "Add it to FAKER_DISPATCH in make_synthetic.py." % expr
        )
    return fn()


def _config_bool(value):
    """Interpret config values as booleans, accepting both real bools and strings."""
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() == "true"


# --- functions ---
def get_config(config_path):
    """Convert a JSON config file into a dict."""
    print("load config...")
    with open(config_path, 'r') as f:
        config_dict = json.load(f)[0]
    return config_dict


def get_dataset(config_path):
    """Creates a predictive dataset based on the config."""
    print("generate base dataset...")
    config = get_config(config_path)

    n_features = len(config['categorical_features']) + len(config['numeric_features'])

    X, y = make_classification(n_samples=config['n_samples'],
                               n_features=n_features,
                               n_informative=n_features,
                               n_redundant=0,
                               n_repeated=0,
                               weights=config['weights'],
                               n_classes=config['n_classes'],
                               flip_y=config['flip_y'],
                               class_sep=config['class_sep'],
                               random_state=RANDOM_SEED)
    # -- main processing --
    df = pd.DataFrame(X)
    df = set_columns(df, config)
    df = set_nulls(df, config)
    df[config['target_feature']] = y
    summary_stats(df)

    # -- write dataset --
    os.makedirs(config['output_path'], exist_ok=True)
    df.to_csv(config['output_path'] + config['output_file'] + ".csv", index=False)

    if _config_bool(config["s3_upload"]):
        upload_df_s3(df, config)

    if _config_bool(config["predict_baseline"]):
        model_rpt(df, config)
    return df


def _get_s3_resource():
    """Lazy-initialize the boto3 S3 resource only when needed."""
    import boto3
    return boto3.resource('s3')


def upload_df_s3(df, config):
    import s3fs  # noqa: F401 — imported for pandas S3 backend
    s3_path = "s3://{}/{}/{}.csv".format(
        config['s3_bucket'], config['s3_path'], config['output_file'])
    df.to_csv(s3_path, index=False)


def upload_file_s3(txt, config):
    s3 = _get_s3_resource()
    local_path = config['output_path'] + config['output_file'] + '.txt'
    remote_key = config['s3_path'] + "/" + config['output_file'] + '.txt'
    s3.Bucket(config["s3_bucket"]).upload_file(local_path, remote_key)


def rename_columns(df):
    """Rename the columns of a dataframe to have 'x' prefix."""
    df = df.copy()
    df.columns = ['x' + str(i) for i in df.columns]
    return df


def set_category(df, key, val):
    df = df.copy()
    df[key] = pd.cut(df[key], bins=len(val), labels=val)
    return df


def get_fakeid():
    p1 = random.randint(10, 900)
    p2 = random.randint(1000, 90000)
    return str(p1) + "-" + str(p2)


def set_columns(df, config):
    print("building columns :")
    cat_features = config['categorical_features']
    num_features = config['numeric_features']
    id_features = config['identity_features']
    i = 0
    df = rename_columns(df)

    # --- identity features ---
    for col in id_features:
        print("\t - " + col)
        expr = id_features[col]
        df[col] = [_resolve_faker_expr(expr) for _ in range(len(df))]

    # --- numeric features ---
    for col in num_features:
        print("\t - " + col)
        df = df.rename(columns={'x' + str(i): col})
        val = list(range(int(num_features[col][0]), int(num_features[col][1])))
        df = set_category(df, col, set(val))
        df[col] = df[col].astype('float64')
        i += 1

    # --- category features ---
    for col in cat_features:
        print("\t - " + col)
        df = df.rename(columns={'x' + str(i): col})
        expr = cat_features[col]
        val = [_resolve_faker_expr(expr) for _ in range(int(config['n_categories']))]
        df = set_category(df, col, set(val))
        i += 1

    return df

def summary_stats(df):
    """ Generate summary statsitics for a panda's data frame 
        
        Args:
            df (DataFrame): panda's dataframe to create summary statisitcs for.
    
        Returns:
            DataFrame of summary statistics 
    """
    df = df.copy()
    rowcnt = len(df)
    df_s1  = df.agg(['count', 'nunique']).transpose().reset_index().rename(columns={"index":"_column"})
    df_s1["null"] = (rowcnt - df_s1["count"]).astype('int64')
    df_s1["not_null"] = rowcnt - df_s1["null"]
    df_s1["null_pct"] = df_s1["null"] / rowcnt
    df_s1["nunique_pct"] = df_s1['nunique']/ rowcnt
    dt = pd.DataFrame(df.dtypes).reset_index().rename(columns={"index":"_column", 0:"_dtype"})
    df_stats = pd.merge(dt, df_s1, on='_column', how='inner').round(4)
    df_stats['nunique'] = df_stats['nunique'].astype('int64')
    df_stats['count'] = df_stats['count'].astype('int64')
    
    # -- null check 
    df_stats['null_check'] =  df_stats['null_pct'].apply(lambda x: 'Pass' if x <= 0.5 else '-- Fail --')
    # -- unique check 
    df_stats['nunique_check'] =  df_stats['nunique_pct'].apply(lambda x: 'Pass' if x <= 0.5 else '-- Fail --')
    # -- target check 
    

    print("--- summary stats ---")
    print(df_stats)
    print("\n")
    return df_stats

def set_nulls(df, config):
    # -1 because last col will always be y
    def _insert_random_null(x):
        x[random.randint(0, len(x) - 1)] = np.nan
        return x
    df = df.copy()
    pct_missing = config["pct_missing"]
    sample_index = df.sample(frac=pct_missing).index 
    df.loc[sample_index] = df.loc[sample_index].apply(_insert_random_null, axis=1)

    return df 

def safe_email():
    email = 'fake_' + fake.safe_email()
    return email

def safe_name():
    name = "Fake " + fake.first_name() + " " + fake.last_name()
    return name

def safe_phone():
    phone = "(555)" + str(random.randint(100,999)) + ' - ' + str(random.randint(1000,9999))
    return phone 

def get_null():
    return ""

def safe_address1():
    addr1 = str(fake.building_number()) + " " + fake.street_name() + " Fake St."
    return addr1

# --- model builder --- 

def prep_df(df, numeric_features, categorical_features):
    df = df.copy()
    df[numeric_features]=df[numeric_features].fillna(-1)
    df[categorical_features]=df[categorical_features].astype('str').fillna('<UNK>')
    
    return df 

def part_df(df, pct):
    return train_test_split(df, test_size=pct, random_state=RANDOM_SEED)

def column_index(df, query_cols):
    cols = df.columns.values
    sidx = np.argsort(cols)
    return sidx[np.searchsorted(cols,query_cols,sorter=sidx)]


def model_rpt(df, config):
    print("training model...")
    numeric_features = list(config['numeric_features'].keys())
    categorical_features = list(config['categorical_features'].keys())
    target = config['target_feature']
    feature_cols = numeric_features + categorical_features

    rpt_path = config['output_path'] + config['output_file'] + ".txt"

    df = prep_df(df, numeric_features, categorical_features)
    X_train, X_eval = part_df(df[feature_cols + [target]], 0.2)
    X_eval, X_test = part_df(X_eval, 0.5)

    categorical_features_pos = column_index(X_train[feature_cols], categorical_features)

    model = CatBoostClassifier(100)
    model.fit(X_train[feature_cols],
              X_train[target].values,
              plot=False,
              verbose=False,
              cat_features=categorical_features_pos,
              eval_set=(X_eval[feature_cols], X_eval[target].values))

    prob_cat_train = model.predict_proba(X_train[feature_cols])[:, 1]
    prob_cat_eval = model.predict_proba(X_eval[feature_cols])[:, 1]
    prob_cat_test = model.predict_proba(X_test[feature_cols])[:, 1]

    auc_train = roc_auc_score(X_train[target].values, prob_cat_train)
    auc_eval = roc_auc_score(X_eval[target].values, prob_cat_eval)
    auc_test = roc_auc_score(X_test[target], prob_cat_test)

    print("(Train)")
    print("AUC Score        : %f" % auc_train)
    print("\n")
    print("(eval)")
    print("AUC Score        : %f" % auc_eval)
    print("\n")
    print("(Test)")
    print("AUC Score        : %f" % auc_test)
    print("\n")

    fpr, tpr, thr = roc_curve(X_test[target], prob_cat_test)
    model_stat = pd.concat([
        pd.DataFrame(fpr).rename(columns={0: 'fpr'}),
        pd.DataFrame(tpr).rename(columns={0: 'tpr'}),
        pd.DataFrame(thr).rename(columns={0: 'threshold'})
    ], axis=1).round(decimals=2)

    m = model_stat.loc[model_stat.groupby(["fpr"])["threshold"].idxmax()]
    fprtbl = m.loc[(m['fpr'] > 0.0) & (m['fpr'] <= 0.1)].reset_index(drop=True)

    print("--- score thresholds ---")
    print(fprtbl)
    print("\n")

    shap_values = model.get_feature_importance(
        Pool(X_test[feature_cols], label=X_test[target],
             cat_features=categorical_features_pos),
        type="ShapValues")
    shap_values = shap_values[:, :-1]

    vals = np.abs(shap_values).mean(0)
    feature_importance = pd.DataFrame(
        list(zip(feature_cols, vals)),
        columns=['feature_name', 'feature_importance'])
    feature_importance.sort_values(
        by=['feature_importance'], ascending=False, inplace=True)

    print("--- feature importance  ---")
    print(feature_importance.reset_index(drop=True))

    with open(rpt_path, 'w') as rpt:
        rpt.write("--- dataset summary --- \n")
        rpt.write("output_file          = " + config['output_file'] + ".csv\n")
        rpt.write("n_samples            = " + str(config['n_samples']) + "\n")
        rpt.write("n_features           = " + str(len(feature_cols)) + "\n")
        rpt.write("pct_missing          = " + "{:.2%}".format(config['pct_missing']) + "\n")
        rpt.write("\n")
        rpt.write("--- model features --- \n")
        rpt.write("numeric_features     = " + str(numeric_features) + "\n")
        rpt.write("categorical_features = " + str(categorical_features) + "\n")
        rpt.write("\n")
        rpt.write("--- dataset performance ---\n")
        rpt.write("Train AUC Score        : %f\n" % auc_train)
        rpt.write("Eval  AUC Score        : %f\n" % auc_eval)
        rpt.write("Test  AUC Score        : %f\n\n" % auc_test)
        rpt.write("--- score thresholds ---\n")
        rpt.write("THR \t FPR \t TPR\t \n")
        for _, row in fprtbl.iterrows():
            rpt.write("%1.2f\t %1.2f\t %1.2f\n" % (
                row['threshold'], row['fpr'], row['tpr']))
        rpt.write("\n")
        rpt.write("--- feature importance  ---\n")
        for _, row in feature_importance.iterrows():
            rpt.write("%-30s\t %1.4f\n" % (
                row['feature_name'], row['feature_importance']))
        rpt.write("\n")

    if _config_bool(config["s3_upload"]):
        upload_file_s3('txt', config)

    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate synthetic fraud-detection datasets")
    parser.add_argument("config", help="Path to JSON config file")
    args = parser.parse_args()

    print('processing config file: ' + args.config)
    df = get_dataset(args.config)
    print("\n")

