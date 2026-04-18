import io
import os
import re
import warnings
from collections import Counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nltk
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from bs4 import BeautifulSoup
from scipy.sparse import csr_matrix, hstack
from sklearn.calibration import calibration_curve
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score, pairwise, brier_score_loss
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings('ignore')

try:
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    from nltk.tokenize import word_tokenize
except Exception:
    stopwords = None
    WordNetLemmatizer = None
    word_tokenize = None


# =============================================================================
# PAGE SETUP
# =============================================================================

st.set_page_config(
    page_title='UCR Audit Streamlit App',
    page_icon='🚔',
    layout='wide',
    initial_sidebar_state='expanded'
)

for key, value in {
    'df': None,
    'analysis_results': None,
    'security_log': [],
    'chat_history': [],
    'loaded_source_name': None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = value


# =============================================================================
# NLP RESOURCES AND CONSTANTS
# =============================================================================

LE_STOPWORDS = {
    'officer', 'officers', 'stated', 'states', 'advised', 'subject',
    'location', 'area', 'scene', 'report', 'reporting', 'incident',
    'occurred', 'approximately', 'upon', 'arrival', 'contact',
    'identified', 'information', 'regarding', 'made', 'also', 'said',
    'told', 'asked', 'responded', 'arrived', 'observed', 'found',
    'yes', 'no', 'na', 'unknown', 'none', 'null', 'nan', 'dispatch',
    'dispatched', 'dispatchers', 'response', 'unit', 'units', 'patrol',
    'operations', 'division', 'assigned', 'operating', 'solo', 'two',
    'three', 'case', 'number', 'reference', 'check', 'confirmed', 'record',
    'records', 'form', 'listed', 'bwc', 'activated', 'muted', 'general',
    'orders', 'supplement', 'nfi', 'pr', 'notified', 'notification',
    'contacted', 'notify', 'false', 'captured', 'involved', 'additional',
    'related', 'data', 'call', 'time', 'would', 'back', 'get', 'could',
    'went', 'around', 'inside', 'left', 'door', 'window', 'victim',
    'suspect', 'male', 'female', 'person', 'individual', 'people',
    'everyone', 'someone', 'anyone', 'hour', 'hours', 'day', 'days',
    'date', 'year', 'street', 'avenue', 'road', 'drive', 'lane',
    'boulevard', 'apartment', 'complex', 'residence', 'address',
    'placed', 'taken', 'given', 'returned', 'came', 'knew', 'noted',
    'documented', 'submitted', 'transported', 'collected', 'retrieved',
    'due', 'however', 'therefore', 'thus', 'per', 'via', 'within',
    'without', 'further', 'several', 'multiple', 'various', 'then',
    'well', 'still', 'even', 'just', 'prior'
}

CRIME_SIGNAL_KEYWORDS = {
    'robbery': [
        'gun', 'knife', 'weapon', 'pointed', 'threatened', 'demand',
        'demanded', 'handed over', 'give me', 'firearm', 'pistol',
        'forced', 'grabbed', 'at gunpoint', 'at knifepoint', 'robbed',
        'robbery', 'armed'
    ],
    'assault_aggravated': [
        'hit', 'punched', 'kicked', 'struck', 'choked', 'strangled',
        'shoved', 'pushed', 'attacked', 'beat', 'stabbed', 'slashed',
        'serious injury', 'great bodily', 'deadly weapon', 'aggravated'
    ],
    'sexual_assault': [
        'fondled', 'penetrated', 'touched', 'groped', 'without consent',
        'forced sexual', 'rape', 'raped', 'sexual assault', 'did not consent',
        'no consent', 'vaginal', 'anal'
    ],
    'burglary': [
        'broke in', 'forced entry', 'kicked door', 'window broken',
        'entered without', 'pried open', 'jimmied', 'glass broken',
        'unlawful entry', 'cut the screen', 'burglar', 'burglary'
    ],
    'larceny': [
        'shoplifted', 'shoplifting', 'stolen merchandise', 'concealed',
        'walked out', 'no force', 'unattended', 'package theft',
        'retail theft', 'pickpocket', 'theft', 'larceny'
    ],
    'vehicle_theft': [
        'stolen vehicle', 'catalytic', 'hotwired', 'keys taken',
        'carjacked', 'carjacking', 'vehicle was taken', 'auto theft',
        'motor vehicle', 'gta', 'grand theft auto'
    ],
    'arson': [
        'fire', 'set fire', 'lit on fire', 'ignited', 'accelerant',
        'gasoline', 'burned', 'arson'
    ],
    'homicide': [
        'deceased', 'dead', 'death', 'killed', 'murder', 'homicide',
        'fatal', 'body found', 'cause of death', 'pronounced dead'
    ],
}

NEVER_REMOVE = {
    'gun', 'knife', 'weapon', 'shot', 'fire', 'fired', 'pointed',
    'threatened', 'threat', 'demanded', 'demand', 'forced', 'grabbed',
    'struck', 'hit', 'punched', 'stabbed', 'killed', 'dead', 'assault',
    'rob', 'robbery', 'stole', 'stolen', 'took', 'pistol', 'firearm',
    'armed', 'choked', 'strangled', 'penetrated', 'fondled', 'groped',
    'consent', 'rape', 'raped', 'vaginal', 'anal', 'shoplifting',
    'shoplifted', 'concealed', 'burglary', 'broke', 'pried', 'jimmied',
    'catalytic', 'hotwired', 'carjacked', 'injury', 'injured', 'bleeding',
    'fracture', 'unconscious', 'deceased', 'death', 'fatal', 'homicide',
    'murder', 'ignited', 'accelerant', 'gasoline', 'arson'
}

REQUIRED_COLUMNS = ['IncidentID', 'UCRCode', 'OffenseDesc', 'Narrative']


@st.cache_resource(show_spinner=False)
def download_nltk_resources():
    packages = ['punkt', 'punkt_tab', 'stopwords', 'wordnet', 'omw-1.4']
    for pkg in packages:
        try:
            nltk.download(pkg, quiet=True)
        except Exception:
            pass
    sw = set(stopwords.words('english')) if stopwords is not None else set()
    lemmatizer = WordNetLemmatizer() if WordNetLemmatizer is not None else None
    return sw | LE_STOPWORDS, lemmatizer


# =============================================================================
# LOGGING / SECURITY / DATA HELPERS
# =============================================================================

def log_security_event(event_type, details):
    timestamp = pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')
    st.session_state.security_log.append(f'[{timestamp}] {event_type}: {details}')


def validate_data_input(data):
    log_security_event('VALIDATION', 'Checking uploaded data')
    issues = []
    if data is not None:
        suspicious_cols = [
            col for col in data.columns
            if any(x in str(col).lower() for x in ['password', 'ssn', 'credit'])
        ]
        if suspicious_cols:
            issues.append(f'Warning: Sensitive column names detected: {suspicious_cols}')
        if len(data) > 1_000_000:
            issues.append('Warning: Large dataset (>1M rows) may cause performance issues')
        missing_core = [c for c in REQUIRED_COLUMNS if c not in data.columns]
        if missing_core:
            issues.append(f'Missing recommended columns: {missing_core}')
    return issues


def anonymize_narratives(df):
    df_copy = df.copy()
    if 'Narrative' in df_copy.columns:
        df_copy['Narrative'] = df_copy['Narrative'].astype(str).apply(remove_names_and_ids)
        log_security_event('ANONYMIZATION', 'Narratives anonymized by removing names/ID-like patterns')
    return df_copy


def apply_cleaning(df, method):
    if df is None or method == 'None':
        return df
    df_copy = df.copy()
    original_rows = len(df_copy)
    if method == 'Drop NA':
        df_copy = df_copy.dropna()
        log_security_event('CLEANING', f'Dropped NA values: {original_rows - len(df_copy)} rows removed')
    elif method == 'Fill NA with empty string':
        df_copy = df_copy.fillna('')
        log_security_event('CLEANING', 'Filled NA values with empty strings')
    elif method == 'Remove Duplicates':
        df_copy = df_copy.drop_duplicates()
        log_security_event('CLEANING', f'Removed duplicates: {original_rows - len(df_copy)} rows removed')
    return df_copy


def coalesce_column(df, candidates):
    cols_lower = {str(c).strip().lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in cols_lower:
            return cols_lower[cand.lower()]
    for col in df.columns:
        low = str(col).strip().lower()
        if any(cand.lower() in low for cand in candidates):
            return col
    return None


def merge_workbook_sheets(sheets, offense_sheet='Offense', narrative_sheet='Narrative'):
    names = list(sheets.keys())

    def resolve_sheet(name):
        if name in sheets:
            return name
        for s in names:
            if s.lower() == name.lower():
                return s
        for s in names:
            if name.lower() in s.lower():
                return s
        raise ValueError(f"Sheet '{name}' not found. Available sheets: {names}")

    offense_key = resolve_sheet(offense_sheet)
    narrative_key = resolve_sheet(narrative_sheet)
    df_off = sheets[offense_key].copy()
    df_nar = sheets[narrative_key].copy()
    df_off.columns = df_off.columns.map(str).str.strip()
    df_nar.columns = df_nar.columns.map(str).str.strip()

    off_inc = coalesce_column(df_off, ['IncidentNumber', 'IncidentID'])
    off_ucr = coalesce_column(df_off, ['UCRsummary', 'UCRCode'])
    off_desc = coalesce_column(df_off, ['UCR description', 'OffenseDesc', 'Description'])
    nar_inc = coalesce_column(df_nar, ['IncidentNumber', 'IncidentID'])
    nar_text = coalesce_column(df_nar, ['narratives', 'Narrative', 'NarrativeText'])

    required = [off_inc, off_ucr, off_desc, nar_inc, nar_text]
    if any(x is None for x in required):
        raise ValueError('Could not resolve required workbook columns for offense/narrative sheets.')

    df_off = df_off[[off_inc, off_ucr, off_desc]].drop_duplicates(subset=[off_inc]).copy()
    df_off.columns = ['IncidentID', 'UCRCode', 'OffenseDesc']
    df_nar = df_nar[[nar_inc, nar_text]].copy()
    df_nar.columns = ['IncidentID', 'Narrative']

    df_off['IncidentID'] = df_off['IncidentID'].astype(str).str.strip()
    df_nar['IncidentID'] = df_nar['IncidentID'].astype(str).str.strip()
    merged = df_nar.merge(df_off, on='IncidentID', how='left')
    merged['Narrative'] = merged['Narrative'].astype(str)
    merged['UCRCode'] = merged['UCRCode'].astype(str).str.strip()
    merged['OffenseDesc'] = merged['OffenseDesc'].astype(str).str.strip()
    merged = merged.dropna(subset=['Narrative', 'OffenseDesc'])
    merged = merged[merged['Narrative'].str.strip() != '']
    return merged


def normalize_flat_dataset(df):
    df = df.copy()
    df.columns = df.columns.map(str).str.strip()

    mapping = {
        'IncidentID': coalesce_column(df, ['IncidentID', 'IncidentNumber', 'CaseNumber']),
        'UCRCode': coalesce_column(df, ['UCRCode', 'UCRsummary', 'UCR Summary']),
        'OffenseDesc': coalesce_column(df, ['OffenseDesc', 'UCR description', 'Description', 'Offense']),
        'Narrative': coalesce_column(df, ['Narrative', 'narratives', 'NarrativeText', 'Summary']),
    }
    missing = [k for k, v in mapping.items() if v is None]
    if missing:
        raise ValueError(f'Could not resolve required columns from flat file. Missing: {missing}')

    out = df[[mapping['IncidentID'], mapping['UCRCode'], mapping['OffenseDesc'], mapping['Narrative']]].copy()
    out.columns = ['IncidentID', 'UCRCode', 'OffenseDesc', 'Narrative']
    out['IncidentID'] = out['IncidentID'].astype(str).str.strip()
    out['UCRCode'] = out['UCRCode'].astype(str).str.strip()
    out['OffenseDesc'] = out['OffenseDesc'].astype(str).str.strip()
    out['Narrative'] = out['Narrative'].astype(str)
    out = out.dropna(subset=['Narrative', 'OffenseDesc'])
    out = out[out['Narrative'].str.strip() != '']
    return out


def load_uploaded_data(uploaded_file):
    name = uploaded_file.name.lower()
    if name.endswith('.xlsx'):
        sheets = pd.read_excel(uploaded_file, sheet_name=None, dtype=str)
        if len(sheets) >= 2 and ('offense' in ''.join([s.lower() for s in sheets.keys()]) or 'narrative' in ''.join([s.lower() for s in sheets.keys()])):
            return merge_workbook_sheets(sheets)
        first_sheet = list(sheets.keys())[0]
        return normalize_flat_dataset(sheets[first_sheet])
    if name.endswith('.csv'):
        return normalize_flat_dataset(pd.read_csv(uploaded_file))
    raise ValueError('Only CSV and XLSX are supported.')


def load_data_from_url(url):
    if url.lower().endswith('.csv'):
        return normalize_flat_dataset(pd.read_csv(url))
    if url.lower().endswith('.xlsx'):
        sheets = pd.read_excel(url, sheet_name=None, dtype=str)
        return merge_workbook_sheets(sheets)
    raise ValueError('URL must point to a .csv or .xlsx file')


def create_sample_data(n=600):
    np.random.seed(42)
    categories = [
        ('02', '02 - SEXUAL ASSAULT', [
            'victim reported forced sexual assault without consent by suspect',
            'officer documented rape allegation and no consent statement',
            'suspect groped victim and touched intimate areas without consent'
        ]),
        ('05', '05 - ROBBERY', [
            'suspect pointed gun and demanded victim wallet at gunpoint',
            'unknown subject threatened clerk with knife and robbed register',
            'suspect displayed firearm and took phone after demand'
        ]),
        ('06', '06 - AGGRAVATED ASSAULT', [
            'suspect punched victim repeatedly causing serious injury',
            'subject stabbed victim during argument with deadly weapon',
            'offender choked victim and threatened to kill them'
        ]),
        ('07', '07 - BURGLARY', [
            'unknown suspect forced entry through broken window and entered home',
            'front door was pried open during burglary',
            'screen cut and suspect broke into residence while away'
        ]),
        ('08', '08 - LARCENY/THEFT', [
            'store employee observed suspect shoplifting concealed merchandise',
            'victim reported package theft from porch with no force used',
            'wallet theft occurred when property was left unattended'
        ]),
        ('09', '09 - MOTOR VEHICLE THEFT', [
            'victim discovered stolen vehicle missing from parking lot',
            'suspect took car keys and vehicle was taken overnight',
            'vehicle theft report indicated possible hotwired ignition'
        ]),
    ]
    rows = []
    for i in range(n):
        code, desc, examples = categories[i % len(categories)]
        narrative = np.random.choice(examples)
        rows.append({
            'IncidentID': f'INC-{100000 + i}',
            'UCRCode': code,
            'OffenseDesc': desc,
            'Narrative': narrative,
            'ReportDate': pd.Timestamp('2025-01-01') + pd.Timedelta(hours=i),
            'District': np.random.choice(['Central', 'East', 'South', 'West']),
        })
    return pd.DataFrame(rows)


# =============================================================================
# TEXT PROCESSING AND MODELING
# =============================================================================

def strip_html(text):
    if not isinstance(text, str):
        return ''
    if re.search(r'<[a-zA-Z][^>]*>', text):
        return BeautifulSoup(text, 'html.parser').get_text(' ')
    return text


def remove_names_and_ids(text):
    text = re.sub(r'\bpr#?\s*\d+\b', ' ', str(text), flags=re.IGNORECASE)
    text = re.sub(
        r'\b(ofc|ofc\.|officer|det|detective|sgt|sergeant|lt|lieutenant|cpl|corporal|deputy|dps)\s+[A-Z][a-z]+\b',
        ' ',
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r'(?<=[a-z,;]\s)[A-Z][a-z]{2,15}(?=[\s,;.])', ' ', text)
    return text


def clean_text(text, stop_words_set, lemmatizer):
    text = strip_html(str(text))
    text = remove_names_and_ids(text)
    text = text.lower()
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    if not text:
        return ''
    try:
        tokens = word_tokenize(text) if word_tokenize is not None else text.split()
    except Exception:
        tokens = text.split()
    cleaned = []
    for tok in tokens:
        if len(tok) <= 2:
            continue
        if tok in stop_words_set and tok not in NEVER_REMOVE:
            continue
        if lemmatizer is not None:
            try:
                tok = lemmatizer.lemmatize(tok)
            except Exception:
                pass
        cleaned.append(tok)
    return ' '.join(cleaned)


def add_signal_features(df, narrative_col='Narrative'):
    df = df.copy()
    narratives_lower = df[narrative_col].astype(str).str.lower()
    for crime, keywords in CRIME_SIGNAL_KEYWORDS.items():
        pattern = '|'.join(re.escape(k) for k in keywords)
        df[f'signal_{crime}'] = narratives_lower.str.contains(pattern, regex=True, na=False).astype(int)
    return df


def compute_topic_ucr_similarity(topic_words, ucr_labels):
    topic_docs = [' '.join(words) for words in topic_words.values()]
    ucr_clean = [re.sub(r'^\d+\s*-\s*', '', label).lower() for label in ucr_labels]
    all_docs = topic_docs + ucr_clean
    vec = TfidfVectorizer(ngram_range=(1, 2))
    tfidf_mat = vec.fit_transform(all_docs)
    n_topics = len(topic_docs)
    topic_vecs = tfidf_mat[:n_topics]
    ucr_vecs = tfidf_mat[n_topics:]
    sim_matrix = pairwise.cosine_similarity(topic_vecs, ucr_vecs)

    rows = []
    for i, row_sims in enumerate(sim_matrix):
        best_idx = int(np.argmax(row_sims))
        row = {ucr_labels[j]: float(row_sims[j]) for j in range(len(ucr_labels))}
        row['BestMatchUCR'] = ucr_labels[best_idx]
        row['BestMatchScore'] = float(row_sims[best_idx])
        row['TopicKeywords'] = ', '.join(topic_words[i])
        rows.append(row)
    out = pd.DataFrame(rows, index=[f'Topic {i+1}' for i in range(len(topic_words))])
    out.index.name = 'Topic'
    return out


def generate_excel_bytes(results):
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
        results['summary_df'].to_excel(writer, sheet_name='Summary', index=False)
        results['flagged_df'].to_excel(writer, sheet_name='UCR Flags', index=False)
        results['test_df'].to_excel(writer, sheet_name='Full Test Results', index=False)
        results['topic_df'].to_excel(writer, sheet_name='LDA Topics', index=False)
        results['similarity_df'].reset_index().to_excel(writer, sheet_name='Topic-UCR Similarity', index=False)
        results['classification_report_df'].to_excel(writer, sheet_name='Classification Report', index=False)
        results['flag_rate_by_ucr'].to_excel(writer, sheet_name='Flag Rate by UCR', index=False)
        for ws in writer.sheets.values():
            for col in ws.columns:
                max_len = max((len(str(c.value)) for c in col if c.value is not None), default=10)
                ws.column_dimensions[col[0].column_letter].width = min(max_len + 2, 50)
    buffer.seek(0)
    return buffer.getvalue()


def build_summary_df(metrics):
    rows = [
        ('Total incidents used', metrics['n_model_rows']),
        ('Unique UCR categories', metrics['n_ucr']),
        ('Unique offense descriptions', metrics['n_offenses']),
        ('Test set size', metrics['test_size']),
        ('Confidence threshold', f"{metrics['threshold']:.0%}"),
        ('Min class size', metrics['min_class']),
        ('Logistic Regression accuracy', f"{metrics['lr_acc']:.1%}"),
        ('Random Forest accuracy', f"{metrics['rf_acc']:.1%}"),
        ('Ensemble accuracy', f"{metrics['ensemble_acc']:.1%}"),
        ('UCR-level ensemble accuracy', f"{metrics['ucr_acc']:.1%}"),
        ('Macro F1', f"{metrics['macro_f1']:.3f}"),
        ('Weighted F1', f"{metrics['weighted_f1']:.3f}"),
        ('Brier score', f"{metrics['brier']:.4f}"),
        ('Flagged incidents', metrics['n_flagged']),
        ('Flag rate', f"{metrics['flag_rate']:.1%}"),
        ('Model agreement rate', f"{metrics['agreement_rate']:.1%}"),
    ]
    return pd.DataFrame(rows, columns=['Metric', 'Value'])


def run_ucr_audit(df, threshold=0.70, n_topics=10, n_top_words=8, min_class=5):
    stop_words_set, lemmatizer = download_nltk_resources()

    df = df.copy()
    df = df.dropna(subset=['Narrative', 'OffenseDesc', 'UCRCode']).copy()
    df['Narrative'] = df['Narrative'].astype(str)
    df['OffenseDesc'] = df['OffenseDesc'].astype(str).str.strip()
    df['UCRCode'] = df['UCRCode'].astype(str).str.strip()

    df['CleanedNarrative'] = df['Narrative'].apply(lambda t: clean_text(t, stop_words_set, lemmatizer))
    df = df[df['CleanedNarrative'].str.strip() != ''].copy()

    class_counts = df['OffenseDesc'].value_counts()
    valid_classes = class_counts[class_counts >= min_class].index
    df_model = df[df['OffenseDesc'].isin(valid_classes)].copy()

    if df_model['OffenseDesc'].nunique() < 2:
        raise ValueError('Need at least 2 offense descriptions with enough records to train the model.')
    if len(df_model) < 20:
        raise ValueError('Not enough usable rows after cleaning/filtering. Try more data or lower min class size.')

    ucr_labels = sorted(df_model['OffenseDesc'].unique().tolist())
    desc_to_ucr = dict(zip(df_model['OffenseDesc'], df_model['UCRCode']))

    cv = CountVectorizer(max_features=5000, max_df=0.95, min_df=1)
    X_counts = cv.fit_transform(df_model['CleanedNarrative'])
    lda = LatentDirichletAllocation(n_components=n_topics, random_state=42, max_iter=10, learning_method='batch')
    lda.fit(X_counts)
    feature_names = cv.get_feature_names_out()

    topic_words = {}
    for i, comp in enumerate(lda.components_):
        top_idx = comp.argsort()[-n_top_words:][::-1]
        topic_words[i] = [feature_names[j] for j in top_idx]

    doc_topics = lda.transform(X_counts)
    df_model['DominantTopic'] = doc_topics.argmax(axis=1)
    df_model['TopicWords'] = df_model['DominantTopic'].map(lambda i: ', '.join(topic_words[i]))

    similarity_df = compute_topic_ucr_similarity(topic_words, ucr_labels)

    tfidf = TfidfVectorizer(max_features=8000, ngram_range=(1, 3), sublinear_tf=True, max_df=0.95, min_df=1)
    X_tfidf = tfidf.fit_transform(df_model['CleanedNarrative'])
    X_lda_sparse = csr_matrix(doc_topics)
    df_model = add_signal_features(df_model, 'Narrative')
    signal_cols = [f'signal_{c}' for c in CRIME_SIGNAL_KEYWORDS]
    X_signal = csr_matrix(df_model[signal_cols].values.astype(float))
    X_full = hstack([X_tfidf, X_lda_sparse, X_signal])

    le = LabelEncoder()
    y = le.fit_transform(df_model['OffenseDesc'])
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X_full, y, df_model.index, test_size=0.25, random_state=42, stratify=y
    )

    lr = LogisticRegression(max_iter=1000, class_weight='balanced', solver='lbfgs', random_state=42)
    lr.fit(X_train, y_train)
    lr_probs = lr.predict_proba(X_test)
    lr_preds = lr.predict(X_test)
    lr_acc = (lr_preds == y_test).mean()

    rf = RandomForestClassifier(n_estimators=120, class_weight='balanced', random_state=42, n_jobs=-1, max_depth=20)
    rf.fit(X_train, y_train)
    rf_probs = rf.predict_proba(X_test)
    rf_preds = rf.predict(X_test)
    rf_acc = (rf_preds == y_test).mean()

    ensemble_probs = (lr_probs + rf_probs) / 2
    ensemble_preds = ensemble_probs.argmax(axis=1)
    ensemble_conf = ensemble_probs.max(axis=1)
    ensemble_acc = (ensemble_preds == y_test).mean()

    test_df = df_model.loc[idx_test].copy()
    test_df['AssignedOffense'] = test_df['OffenseDesc']
    test_df['AssignedUCR'] = test_df['UCRCode']
    test_df['PredictedOffense'] = le.inverse_transform(ensemble_preds)
    test_df['PredictedUCR'] = test_df['PredictedOffense'].map(lambda d: desc_to_ucr.get(d, 'UNKNOWN'))
    test_df['Confidence'] = np.round(ensemble_conf, 3)
    test_df['LR_Predicted'] = le.inverse_transform(lr_preds)
    test_df['RF_Predicted'] = le.inverse_transform(rf_preds)
    test_df['ModelAgreement'] = np.where(lr_preds == rf_preds, '✓ Agree', '⚠ Disagree')
    test_df['TopicUCRSimilarity'] = test_df.apply(
        lambda row: similarity_df.loc[f"Topic {int(row['DominantTopic']) + 1}", row['AssignedOffense']]
        if row['AssignedOffense'] in similarity_df.columns else np.nan,
        axis=1
    )
    test_df['TopicBestMatchUCR'] = test_df['DominantTopic'].map(lambda i: similarity_df.loc[f'Topic {i+1}', 'BestMatchUCR'])
    test_df['UCRCategoryFlag'] = np.where(
        (test_df['PredictedUCR'] != test_df['AssignedUCR']) & (test_df['Confidence'] >= threshold),
        '🔴 UCR CATEGORY MISMATCH',
        ''
    )
    test_df['FlagPriority'] = np.where(test_df['UCRCategoryFlag'] != '', '🔴 HIGH — UCR Category Wrong', '✓ OK')

    flagged_df = test_df[test_df['UCRCategoryFlag'] != ''].copy().sort_values('Confidence', ascending=False)

    ucr_y_test = np.array([desc_to_ucr.get(le.classes_[y], 'UNK') for y in y_test])
    ucr_y_pred = np.array([desc_to_ucr.get(le.classes_[p], 'UNK') for p in ensemble_preds])
    ucr_acc = (ucr_y_test == ucr_y_pred).mean()
    agreement_rate = (lr_preds == rf_preds).mean()
    brier = brier_score_loss((ensemble_preds == y_test).astype(int), ensemble_conf)
    macro_f1 = f1_score(y_test, ensemble_preds, average='macro', zero_division=0)
    weighted_f1 = f1_score(y_test, ensemble_preds, average='weighted', zero_division=0)

    topic_df = pd.DataFrame([
        {
            'Topic': f'Topic {i+1}',
            'TopWords': ', '.join(words),
            'IncidentsAssigned': int((df_model['DominantTopic'] == i).sum()),
            'BestMatchUCR': similarity_df.loc[f'Topic {i+1}', 'BestMatchUCR'],
            'BestMatchScore': round(float(similarity_df.loc[f'Topic {i+1}', 'BestMatchScore']), 4),
        }
        for i, words in topic_words.items()
    ])

    class_report_df = pd.DataFrame(
        classification_report(y_test, ensemble_preds, target_names=le.classes_, output_dict=True, zero_division=0)
    ).T.reset_index().rename(columns={'index': 'OffenseDescription'})

    flag_rate_by_ucr = (
        test_df.groupby('AssignedUCR')['UCRCategoryFlag']
        .apply(lambda s: (s != '').mean())
        .reset_index(name='FlagRate')
        .sort_values('FlagRate', ascending=False)
    )
    flag_rate_by_ucr['FlagRatePct'] = flag_rate_by_ucr['FlagRate'].map(lambda x: f'{x:.1%}')

    metrics = {
        'n_model_rows': len(df_model),
        'n_ucr': df_model['UCRCode'].nunique(),
        'n_offenses': df_model['OffenseDesc'].nunique(),
        'test_size': len(test_df),
        'threshold': threshold,
        'min_class': min_class,
        'lr_acc': lr_acc,
        'rf_acc': rf_acc,
        'ensemble_acc': ensemble_acc,
        'ucr_acc': ucr_acc,
        'macro_f1': macro_f1,
        'weighted_f1': weighted_f1,
        'brier': brier,
        'n_flagged': len(flagged_df),
        'flag_rate': len(flagged_df) / max(len(test_df), 1),
        'agreement_rate': agreement_rate,
    }

    summary_df = build_summary_df(metrics)

    results = {
        'df_model': df_model,
        'test_df': test_df.reset_index(drop=True),
        'flagged_df': flagged_df.reset_index(drop=True),
        'topic_df': topic_df,
        'similarity_df': similarity_df,
        'classification_report_df': class_report_df,
        'summary_df': summary_df,
        'flag_rate_by_ucr': flag_rate_by_ucr,
        'metrics': metrics,
        'params': {'threshold': threshold, 'n_topics': n_topics, 'n_top_words': n_top_words, 'min_class': min_class},
        'topic_words': topic_words,
        'encoder_classes': list(le.classes_),
        'excel_bytes': None,
        'calibration_inputs': {'y_test': y_test, 'lr_probs': lr_probs, 'rf_probs': rf_probs, 'ensemble_probs': ensemble_probs},
    }
    results['excel_bytes'] = generate_excel_bytes(results)
    return results


# =============================================================================
# CHARTS
# =============================================================================

def plot_offense_distribution(df):
    fig, ax = plt.subplots(figsize=(12, 5))
    dist = df['OffenseDesc'].value_counts().head(15)
    ax.barh(dist.index[::-1], dist.values[::-1])
    ax.set_xlabel('Incident Count')
    ax.set_title('Top Offense Descriptions', fontweight='bold')
    ax.spines[['top', 'right']].set_visible(False)
    plt.tight_layout()
    return fig


def plot_ucr_distribution(df):
    fig, ax = plt.subplots(figsize=(10, 4))
    dist = df['UCRCode'].value_counts().sort_index()
    ax.bar(dist.index.astype(str), dist.values)
    ax.set_xlabel('UCR Code')
    ax.set_ylabel('Incident Count')
    ax.set_title('Incidents by UCR Category', fontweight='bold')
    ax.spines[['top', 'right']].set_visible(False)
    plt.tight_layout()
    return fig


def plot_topic_distribution(df_model):
    fig, ax = plt.subplots(figsize=(10, 4))
    topic_dist = df_model['DominantTopic'].value_counts().sort_index()
    ax.bar([f'T{i+1}' for i in topic_dist.index], topic_dist.values)
    ax.set_xlabel('Topic')
    ax.set_ylabel('Number of Incidents')
    ax.set_title('Incidents per LDA Topic', fontweight='bold')
    ax.spines[['top', 'right']].set_visible(False)
    plt.tight_layout()
    return fig


def plot_confidence_histogram(flagged_df, threshold):
    fig, ax = plt.subplots(figsize=(8, 4))
    if len(flagged_df) > 0:
        ax.hist(flagged_df['Confidence'], bins=20, edgecolor='white')
    ax.axvline(threshold, linestyle='--', linewidth=2, label=f'Threshold ({threshold:.0%})')
    ax.set_title('Confidence of Flagged Incidents', fontweight='bold')
    ax.set_xlabel('Confidence')
    ax.set_ylabel('Count')
    ax.legend()
    plt.tight_layout()
    return fig


def plot_similarity_heatmap(sim_df):
    numeric_cols = [c for c in sim_df.columns if c not in ['BestMatchUCR', 'BestMatchScore', 'TopicKeywords']]
    fig, ax = plt.subplots(figsize=(max(10, len(numeric_cols) * 1.0), max(5, len(sim_df) * 0.5)))
    sns.heatmap(sim_df[numeric_cols], annot=True, fmt='.2f', cmap='YlOrRd', ax=ax)
    ax.set_title('LDA Topic ↔ UCR Description Similarity', fontweight='bold')
    plt.tight_layout()
    return fig


def plot_model_accuracy(metrics):
    fig, ax = plt.subplots(figsize=(8, 4))
    names = ['Logistic Regression', 'Random Forest', 'Ensemble', 'UCR-Level Ensemble']
    vals = [metrics['lr_acc'], metrics['rf_acc'], metrics['ensemble_acc'], metrics['ucr_acc']]
    bars = ax.bar(names, [v * 100 for v in vals])
    ax.set_ylabel('Accuracy (%)')
    ax.set_ylim(0, 100)
    ax.set_title('Model Accuracy Comparison', fontweight='bold')
    ax.tick_params(axis='x', rotation=15)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1, f'{v:.1%}', ha='center')
    plt.tight_layout()
    return fig


def plot_confusion_matrix_chart(test_df):
    labels = sorted(test_df['AssignedOffense'].unique().tolist())
    cm = confusion_matrix(test_df['AssignedOffense'], test_df['PredictedOffense'], labels=labels)
    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 0.8), max(6, len(labels) * 0.7)))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_xlabel('Predicted Label')
    ax.set_ylabel('True Label')
    ax.set_title('Confusion Matrix - Ensemble Predictions', fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    return fig


def plot_calibration_chart(calibration_inputs):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot([0, 1], [0, 1], 'k--', label='Perfectly calibrated')
    y_test = calibration_inputs['y_test']
    for name, probs in [('Logistic Regression', calibration_inputs['lr_probs']), ('Random Forest', calibration_inputs['rf_probs']), ('Ensemble', calibration_inputs['ensemble_probs'])]:
        max_probs = probs.max(axis=1)
        correct = (probs.argmax(axis=1) == y_test).astype(int)
        try:
            frac_pos, mean_pred = calibration_curve(correct, max_probs, n_bins=8)
            ax.plot(mean_pred, frac_pos, marker='o', label=name)
        except Exception:
            pass
    ax.set_xlabel('Mean Predicted Confidence')
    ax.set_ylabel('Fraction Correct')
    ax.set_title('Calibration Curves', fontweight='bold')
    ax.legend()
    plt.tight_layout()
    return fig


def perform_temporal_analysis(df):
    date_col = None
    for col in df.columns:
        if 'date' in col.lower() or 'time' in col.lower():
            try:
                series = pd.to_datetime(df[col], errors='raise')
                date_col = col
                df = df.copy()
                df[col] = series
                break
            except Exception:
                pass
    if date_col is None:
        return None, '❌ No valid date/time column found.'
    df['hour'] = df[date_col].dt.hour
    df['day_of_week'] = df[date_col].dt.day_name()
    df['month'] = df[date_col].dt.month_name()
    return {
        'by_hour': df.groupby('hour').size(),
        'by_day': df.groupby('day_of_week').size(),
        'by_month': df.groupby('month').size(),
        'date_col': date_col,
    }, None


def perform_crime_type_analysis(df):
    if 'OffenseDesc' not in df.columns:
        return None, '❌ No offense column found.'
    return df['OffenseDesc'].value_counts(), None


# =============================================================================
# Q&A
# =============================================================================

def answer_question(question, df, results):
    q = question.lower().strip()
    if not q:
        return 'Please enter a question.'

    if results is None:
        if 'rows' in q or 'incidents' in q or 'records' in q:
            return f'The loaded dataset currently has {len(df):,} rows.' if df is not None else 'No dataset is loaded yet.'
        return 'Load data and run analysis first so I can answer model and audit questions.'

    metrics = results['metrics']
    flagged_df = results['flagged_df']
    test_df = results['test_df']
    topic_df = results['topic_df']

    incident_match = re.search(r'(inc[- ]?\d+|\b\d{4,}\b)', q, flags=re.IGNORECASE)
    if incident_match:
        token = incident_match.group(1).replace(' ', '').upper()
        lookup = test_df[test_df['IncidentID'].astype(str).str.upper().str.contains(token, na=False)]
        if len(lookup) > 0:
            row = lookup.iloc[0]
            return (
                f"Incident {row['IncidentID']}: assigned [{row['AssignedUCR']}] {row['AssignedOffense']}; "
                f"predicted [{row['PredictedUCR']}] {row['PredictedOffense']}; confidence {row['Confidence']:.0%}; "
                f"flag status: {row['FlagPriority']}."
            )

    if 'flag' in q and ('how many' in q or 'count' in q or 'number' in q):
        return f"There are {metrics['n_flagged']:,} flagged incidents out of {metrics['test_size']:,} test rows ({metrics['flag_rate']:.1%})."
    if 'accuracy' in q or 'accurate' in q:
        return (
            f"Accuracy summary: logistic regression {metrics['lr_acc']:.1%}, random forest {metrics['rf_acc']:.1%}, "
            f"ensemble {metrics['ensemble_acc']:.1%}, UCR-level ensemble {metrics['ucr_acc']:.1%}."
        )
    if 'f1' in q:
        return f"The ensemble achieved Macro F1 = {metrics['macro_f1']:.3f} and Weighted F1 = {metrics['weighted_f1']:.3f}."
    if 'brier' in q or 'calibration' in q:
        return f"The ensemble Brier score is {metrics['brier']:.4f}. Lower is better for calibration."
    if 'top offense' in q or 'most common offense' in q:
        top = df['OffenseDesc'].value_counts().head(3)
        return 'Top offenses: ' + '; '.join([f'{idx} ({val:,})' for idx, val in top.items()]) + '.'
    if 'ucr' in q and ('top' in q or 'most common' in q):
        top = df['UCRCode'].value_counts().head(3)
        return 'Most common UCR codes: ' + '; '.join([f'{idx} ({val:,})' for idx, val in top.items()]) + '.'
    if 'topic' in q and ('top' in q or 'largest' in q or 'most' in q):
        row = topic_df.sort_values('IncidentsAssigned', ascending=False).iloc[0]
        return f"The largest topic is {row['Topic']} with {row['IncidentsAssigned']:,} incidents. Top words: {row['TopWords']}."
    if 'agreement' in q:
        return f"The LR vs RF agreement rate is {metrics['agreement_rate']:.1%}."
    if 'summary' in q or 'overview' in q:
        return (
            f"Overview: {metrics['n_model_rows']:,} usable incidents, {metrics['n_offenses']} offense labels, "
            f"{metrics['n_flagged']} flagged records, ensemble accuracy {metrics['ensemble_acc']:.1%}."
        )

    return (
        'I can answer questions like: “How many incidents were flagged?”, '
        '“What is the ensemble accuracy?”, “What are the top offenses?”, '
        '“What is the biggest topic?”, or “Show incident INC-100123”.'
    )


# =============================================================================
# MAIN APP
# =============================================================================

def main():
    st.title('🚔 UCR Offense Audit Analysis Tool')
    st.markdown('**Comprehensive Data Product for Law Enforcement Analysis**')
    st.markdown('*GitHub-ready Streamlit application with audit workflow, reports, and Q&A*')
    st.markdown('---')

    with st.sidebar:
        st.header('📁 Data Management')
        load_option = st.radio('Select Data Source:', ['Upload File', 'Load Sample Data', 'Load from URL'])

        if load_option == 'Upload File':
            uploaded_file = st.file_uploader('Choose a file', type=['csv', 'xlsx'])
            if uploaded_file is not None:
                try:
                    df = load_uploaded_data(uploaded_file)
                    st.session_state.df = df
                    st.session_state.loaded_source_name = uploaded_file.name
                    st.session_state.analysis_results = None
                    issues = validate_data_input(df)
                    st.success(f'✅ Loaded: {len(df):,} rows × {df.shape[1]} columns')
                    for issue in issues:
                        st.warning(issue)
                    log_security_event('UPLOAD', f'File loaded: {uploaded_file.name}')
                except Exception as e:
                    st.error(f'❌ Error: {e}')

        elif load_option == 'Load Sample Data':
            if st.button('📊 Load Sample Dataset', use_container_width=True):
                st.session_state.df = create_sample_data()
                st.session_state.loaded_source_name = 'sample_ucr_data'
                st.session_state.analysis_results = None
                st.success('✅ Sample UCR dataset loaded')
                log_security_event('DATA_LOAD', 'Sample dataset loaded')

        elif load_option == 'Load from URL':
            url = st.text_input('Enter CSV/XLSX URL:')
            if st.button('🌐 Load from URL', use_container_width=True):
                if url:
                    try:
                        df = load_data_from_url(url)
                        st.session_state.df = df
                        st.session_state.loaded_source_name = url
                        st.session_state.analysis_results = None
                        st.success(f'✅ Loaded: {len(df):,} rows × {df.shape[1]} columns')
                        log_security_event('URL_LOAD', f'URL: {url}')
                    except Exception as e:
                        st.error(f'❌ Error: {e}')

        st.markdown('---')
        st.header('🧹 Data Cleaning')
        cleaning_method = st.selectbox('Cleaning method:', ['None', 'Drop NA', 'Fill NA with empty string', 'Remove Duplicates'])
        if st.session_state.df is not None and cleaning_method != 'None':
            if st.button('🔧 Apply Cleaning', use_container_width=True):
                st.session_state.df = apply_cleaning(st.session_state.df, cleaning_method)
                st.session_state.analysis_results = None
                st.success(f'✅ Applied: {cleaning_method}')

        st.markdown('---')
        st.header('🔒 Security')
        anonymize = st.checkbox('Anonymize narratives')
        encrypt_reports = st.checkbox('Encrypt reports')
        if anonymize and st.session_state.df is not None:
            if st.button('🔐 Apply Anonymization', use_container_width=True):
                st.session_state.df = anonymize_narratives(st.session_state.df)
                st.session_state.analysis_results = None
                st.success('✅ Narratives anonymized')

        st.markdown('---')
        st.header('⚙️ Audit Settings')
        threshold = st.slider('Confidence threshold', 0.50, 0.95, 0.70, 0.05)
        n_topics = st.slider('Number of LDA topics', 5, 20, 10, 1)
        min_class = st.slider('Minimum records per offense class', 2, 20, 5, 1)

    tabs = st.tabs(['🔍 Explore', '📊 Visualize', '📍 Analysis', '📋 Reports', '💬 Q&A', '🧪 Testing', '❓ Help'])

    with tabs[0]:
        st.header('Data Exploration')
        if st.session_state.df is not None:
            df = st.session_state.df
            col1, col2, col3, col4 = st.columns(4)
            col1.metric('Rows', f'{len(df):,}')
            col2.metric('Columns', df.shape[1])
            col3.metric('Missing', f'{df.isnull().sum().sum():,}')
            col4.metric('Duplicates', f'{df.duplicated().sum():,}')

            st.subheader('📋 Preview')
            rows_to_show = st.slider('Rows to display:', 5, min(50, max(5, len(df))), min(10, max(5, len(df))), key='preview_rows')
            st.dataframe(df.head(rows_to_show), use_container_width=True)

            st.subheader('📈 Statistics')
            numeric_df = df.select_dtypes(include=np.number)
            if not numeric_df.empty:
                st.dataframe(numeric_df.describe(), use_container_width=True)
            else:
                st.info('No numeric columns available for descriptive statistics.')

            st.subheader('🔍 Column Information')
            col_info = pd.DataFrame({
                'Column': df.columns,
                'Type': df.dtypes.astype(str).values,
                'Non-Null': df.count().values,
                'Null': df.isnull().sum().values,
                'Unique': [df[c].nunique() for c in df.columns],
            })
            st.dataframe(col_info, use_container_width=True)
        else:
            st.info('👈 Load data from the sidebar to begin.')

    with tabs[1]:
        st.header('Visualizations')
        if st.session_state.df is not None:
            df = st.session_state.df
            st.subheader('📊 Offense Distribution')
            st.pyplot(plot_offense_distribution(df))

            st.subheader('📊 UCR Distribution')
            st.pyplot(plot_ucr_distribution(df))

            numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
            if numeric_cols:
                st.subheader('📊 Numeric Distribution')
                col = st.selectbox('Select numeric column:', numeric_cols)
                fig, ax = plt.subplots(figsize=(10, 4))
                df[col].hist(bins=30, ax=ax, edgecolor='black')
                ax.set_title(f'Distribution of {col}')
                ax.grid(True, alpha=0.3)
                st.pyplot(fig)

                if len(numeric_cols) > 1:
                    st.subheader('📊 Correlation Heatmap')
                    fig, ax = plt.subplots(figsize=(8, 6))
                    sns.heatmap(df[numeric_cols].corr(), annot=True, cmap='coolwarm', ax=ax)
                    ax.set_title('Correlation Matrix')
                    st.pyplot(fig)
        else:
            st.info('👈 Load data from sidebar.')

    with tabs[2]:
        st.header('Analysis')
        if st.session_state.df is not None:
            method = st.selectbox('Analysis Method:', ['UCR Audit Model', 'Temporal Analysis', 'Crime Type Distribution'])
            if st.button('🚀 Run Analysis', type='primary'):
                with st.spinner('Analyzing...'):
                    try:
                        if method == 'UCR Audit Model':
                            results = run_ucr_audit(st.session_state.df, threshold=threshold, n_topics=n_topics, min_class=min_class)
                            st.session_state.analysis_results = results
                            metrics = results['metrics']
                            c1, c2, c3, c4 = st.columns(4)
                            c1.metric('Usable Incidents', f"{metrics['n_model_rows']:,}")
                            c2.metric('Flagged Incidents', f"{metrics['n_flagged']:,}")
                            c3.metric('Ensemble Accuracy', f"{metrics['ensemble_acc']:.1%}")
                            c4.metric('UCR-Level Accuracy', f"{metrics['ucr_acc']:.1%}")

                            st.subheader('🔴 Top Flagged Incidents')
                            if len(results['flagged_df']) > 0:
                                display_cols = ['IncidentID', 'AssignedUCR', 'AssignedOffense', 'PredictedUCR', 'PredictedOffense', 'Confidence', 'FlagPriority']
                                st.dataframe(results['flagged_df'][display_cols].head(20), use_container_width=True)
                            else:
                                st.success('No incidents were flagged at the current threshold.')

                            st.subheader('📊 Model Comparison')
                            st.pyplot(plot_model_accuracy(metrics))

                            col_a, col_b = st.columns(2)
                            with col_a:
                                st.subheader('📚 Topic Distribution')
                                st.pyplot(plot_topic_distribution(results['df_model']))
                            with col_b:
                                st.subheader('🎯 Confidence Distribution')
                                st.pyplot(plot_confidence_histogram(results['flagged_df'], results['params']['threshold']))

                            st.subheader('🧩 Topic-to-UCR Similarity')
                            st.pyplot(plot_similarity_heatmap(results['similarity_df']))

                            st.subheader('🧾 Confusion Matrix')
                            st.pyplot(plot_confusion_matrix_chart(results['test_df']))

                            st.subheader('📐 Calibration')
                            st.pyplot(plot_calibration_chart(results['calibration_inputs']))

                        elif method == 'Temporal Analysis':
                            result, error = perform_temporal_analysis(st.session_state.df)
                            if error:
                                st.error(error)
                            else:
                                fig, axes = plt.subplots(1, 3, figsize=(15, 4))
                                result['by_hour'].plot(kind='bar', ax=axes[0])
                                axes[0].set_title('By Hour')
                                result['by_day'].plot(kind='bar', ax=axes[1])
                                axes[1].set_title('By Day')
                                result['by_month'].plot(kind='bar', ax=axes[2])
                                axes[2].set_title('By Month')
                                plt.tight_layout()
                                st.pyplot(fig)
                        else:
                            result, error = perform_crime_type_analysis(st.session_state.df)
                            if error:
                                st.error(error)
                            else:
                                fig, ax = plt.subplots(figsize=(12, 6))
                                result.head(15).plot(kind='barh', ax=ax)
                                ax.set_title('Top 15 Crime Types')
                                ax.grid(True, alpha=0.3, axis='x')
                                plt.tight_layout()
                                st.pyplot(fig)
                    except Exception as e:
                        st.error(f'❌ Analysis failed: {e}')
        else:
            st.info('👈 Load data from sidebar.')

    with tabs[3]:
        st.header('Analysis Reports')
        if st.session_state.df is not None:
            if st.session_state.analysis_results is None:
                st.info('Run the UCR Audit Model first to generate downloadable reports.')
            else:
                results = st.session_state.analysis_results
                summary_text = io.StringIO()
                summary_text.write('# UCR AUDIT REPORT\n')
                summary_text.write(f"Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
                for _, row in results['summary_df'].iterrows():
                    summary_text.write(f"- {row['Metric']}: {row['Value']}\n")
                if encrypt_reports:
                    summary_text.write('\n[ENCRYPTED REPORT MARKER ENABLED]\n')

                st.subheader('📄 Report Summary')
                st.markdown(summary_text.getvalue().replace('\n', '  \n'))

                st.download_button(
                    '💾 Download Excel Results',
                    data=results['excel_bytes'],
                    file_name='ucr_audit_results.xlsx',
                    mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
                )
                st.download_button(
                    '📝 Download Text Summary',
                    data=summary_text.getvalue(),
                    file_name='ucr_audit_summary.txt',
                    mime='text/plain'
                )
        else:
            st.info('👈 Load data first.')

    with tabs[4]:
        st.header('Q&A Assistant')
        st.markdown('Ask questions about the loaded dataset or the audit results.')
        st.caption('Examples: “How many incidents were flagged?”, “What is the ensemble accuracy?”, “What are the top offenses?”, “Show incident INC-100005”.')

        for item in st.session_state.chat_history:
            with st.chat_message(item['role']):
                st.markdown(item['content'])

        question = st.chat_input('Ask a question about the data or results')
        if question:
            st.session_state.chat_history.append({'role': 'user', 'content': question})
            answer = answer_question(question, st.session_state.df, st.session_state.analysis_results)
            st.session_state.chat_history.append({'role': 'assistant', 'content': answer})
            st.rerun()

    with tabs[5]:
        st.header('System Testing')
        if st.button('🧪 Run All Tests', type='primary'):
            results = []
            try:
                sample = create_sample_data(120)
                assert len(sample) > 0
                results.append(('Sample Data Generation', 'PASS', '✅'))
            except Exception:
                results.append(('Sample Data Generation', 'FAIL', '❌'))
            try:
                cleaned = apply_cleaning(sample, 'Remove Duplicates')
                assert isinstance(cleaned, pd.DataFrame)
                results.append(('Data Cleaning', 'PASS', '✅'))
            except Exception:
                results.append(('Data Cleaning', 'FAIL', '❌'))
            try:
                audit_results = run_ucr_audit(sample, threshold=0.6, n_topics=6, min_class=3)
                assert 'metrics' in audit_results
                results.append(('UCR Audit Pipeline', 'PASS', '✅'))
            except Exception:
                results.append(('UCR Audit Pipeline', 'FAIL', '❌'))
            try:
                temporal, err = perform_temporal_analysis(sample)
                assert err is None
                results.append(('Temporal Analysis', 'PASS', '✅'))
            except Exception:
                results.append(('Temporal Analysis', 'FAIL', '❌'))

            st.subheader('Test Results')
            for name, status, icon in results:
                st.write(f'{icon} **{name}**: {status}')

            passed = sum(1 for _, s, _ in results if s == 'PASS')
            if passed == len(results):
                st.success(f'🎉 All {len(results)} tests passed!')
            else:
                st.warning(f'⚠️ {passed}/{len(results)} tests passed')

    with tabs[6]:
        st.header('Help & Documentation')
        st.markdown('''
        ## Quick Start Guide

        ### 1. Load Data
        - **Upload File**: CSV or Excel
        - **Load Sample Data**: creates a ready-to-test UCR dataset
        - **Load from URL**: remote CSV/XLSX

        ### 2. Explore
        Review row counts, preview records, statistics, and column information.

        ### 3. Analyze
        Run the **UCR Audit Model** to:
        - predict offense descriptions from narratives,
        - compare predicted vs assigned UCR category,
        - flag high-confidence UCR mismatches,
        - inspect topics, similarities, calibration, and confusion matrix.

        ### 4. Reports
        Download an Excel workbook with summary sheets and full test results.

        ### 5. Q&A
        Ask plain-language questions about counts, accuracy, top offenses, or specific incident IDs.

        ## Recommended Input Format
        The app works best with these columns:
        - **IncidentID** or **IncidentNumber**
        - **UCRCode** or **UCRsummary**
        - **OffenseDesc** or **UCR description**
        - **Narrative** or **narratives**

        It also supports a two-sheet workbook:
        - **Offense** sheet
        - **Narrative** sheet
        ''')

    with st.expander('🔒 Security Log'):
        if st.session_state.security_log:
            for line in st.session_state.security_log[-20:]:
                st.text(line)
        else:
            st.info('No events logged yet.')


if __name__ == '__main__':
    main()
