"""
tesis_utils.py — Shared Utility Functions untuk Hybrid BERT-SVR Pipeline

Digunakan oleh:
  - colab_gpu_pipeline.ipynb (Stage 1 MLM + Stage 2 Silver Path)
  - pipeline_B2_main.ipynb (Path B2: fine-tune head + SVR)
  - ablation_B1_freeze.ipynb (Path B1: BERT freeze + SVR)
  - ablation_B3_fullfinetune.ipynb (Path B3: full fine-tune + SVR)
  - comparison_B1_vs_B2_vs_B3.ipynb (tabel perbandingan)
"""

import os, re, json, warnings, gc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from scipy.stats import pearsonr
from sklearn.metrics import (
    r2_score, mean_squared_error, mean_absolute_error,
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
from sklearn.model_selection import StratifiedKFold
import joblib

warnings.filterwarnings('ignore')

CATEGORIES = ['Intrusive', 'Avoidance', 'Arousal', 'NegCogMood']
CAT_SHORT = ['I', 'A', 'Ar', 'NCM']
CAT_COLORS = ['#7F77DD', '#378ADD', '#1D9E75', '#D85A30']
TARGET_COLS = ['intrusive', 'avoidance', 'arousal', 'neg_cog_mood']
TARGET_FINAL_V2 = ['intrusive_final_v2', 'avoidance_final_v2', 'arousal_final_v2', 'neg_cog_mood_final_v2']
PSYCH_FEATURE_COLS = [
    'intrusive_keyword_count', 'intrusive_weighted_score',
    'avoidance_keyword_count', 'avoidance_weighted_score',
    'arousal_keyword_count', 'arousal_weighted_score',
    'neg_cog_mood_keyword_count', 'neg_cog_mood_weighted_score'
]
SVR_GRID = {
    'kernel': ['linear', 'rbf'],
    'C': [0.1, 1, 10],
    'epsilon': [0.01, 0.1],
    'gamma': ['auto', 0.01]
}
SEED = 42


# =============================================================================
# 1b. PREPROCESSING LANJUTAN (opsional): slang + URL/emoji/mention + dedup/filter
# =============================================================================

URL_PATTERN = re.compile(r'https?://\S+|www\.\S+', re.IGNORECASE)
MENTION_PATTERN = re.compile(r'@\w+')
HASHTAG_PATTERN = re.compile(r'#\w+')
EMOJI_PATTERN = re.compile(
    '['
    '\U0001F600-\U0001F64F'   # emoticons
    '\U0001F300-\U0001F5FF'   # symbols & pictographs
    '\U0001F680-\U0001F6FF'   # transport & map
    '\U0001F1E0-\U0001F1FF'   # flags
    '\U0001F900-\U0001F9FF'   # supplemental symbols
    '\U0001FA70-\U0001FAFF'   # symbols extended
    '\U00002600-\U000026FF'   # misc symbols (☀☂)
    '\U00002702-\U000027B0'   # dingbats (✂✈)
    '\U0000FE00-\U0000FE0F'   # variation selectors
    '\u200d\uFE0F'
    ']+', flags=re.UNICODE)

SLANG_MAP = {
    # negasi
    'ga': 'tidak', 'gak': 'tidak', 'gk': 'tidak', 'ngga': 'tidak',
    'nggak': 'tidak', 'nggk': 'tidak', 'engga': 'tidak', 'enggak': 'tidak',
    'kagak': 'tidak', 'gaa': 'tidak', 'g': 'tidak',
    # waktu
    'udah': 'sudah', 'uda': 'sudah', 'udh': 'sudah', 'dah': 'sudah', 'ud': 'sudah',
    'skrg': 'sekarang', 'skrng': 'sekarang',
    # intensitas
    'bgt': 'sangat', 'bget': 'sangat', 'banget': 'sangat', 'bngt': 'sangat',
    # konjungsi/preposisi
    'karna': 'karena', 'krn': 'karena', 'krna': 'karena',
    'kalo': 'kalau', 'klau': 'kalau', 'klw': 'kalau',
    'jd': 'jadi', 'jdi': 'jadi', 'tp': 'tapi', 'tpi': 'tapi',
    'yg': 'yang', 'yng': 'yang', 'jgn': 'jangan', 'dgn': 'dengan',
    'utk': 'untuk', 'bwt': 'buat', 'gpp': 'tidak apa apa',
    'gapapa': 'tidak apa apa', 'gitu': 'begitu', 'gt': 'begitu',
    'gini': 'begini', 'trs': 'terus', 'trus': 'terus',
    'dri': 'dari', 'dr': 'dari', 'msh': 'masih', 'pls': 'tolong',
    'plis': 'tolong', 'btw': 'omong-omong', 'omg': 'astaga',
    # pronomina
    'sy': 'saya', 'gw': 'saya', 'gue': 'saya',
    'lo': 'kamu', 'lu': 'kamu', 'elu': 'kamu', 'km': 'kamu', 'kmu': 'kamu',
    # lainnya
    'org': 'orang', 'tmn': 'teman', 'mls': 'malas', 'bkin': 'membuat',
    'bikin': 'membuat', 'ntap': 'mantap', 'mantab': 'mantap', 'krj': 'kerja',
}


def normalize_slang(text, slang_map=None):
    """Ganti kata slang Indonesia dgn bentuk baku (per-token, case-insensitive).
    Contoh: 'ga udah bgt' -> 'tidak sudah sangat'."""
    if slang_map is None:
        slang_map = SLANG_MAP
    words = str(text).split()
    return ' '.join(slang_map.get(w.lower(), w) for w in words)


def handle_noise_tokens(text):
    """Handling khusus token kebisingan:
    URL -> ' ', mention @user -> ' ', hashtag #kata -> 'kata', emoji -> ' '."""
    text = str(text)
    text = URL_PATTERN.sub(' ', text)
    text = MENTION_PATTERN.sub(' ', text)
    text = HASHTAG_PATTERN.sub(lambda m: m.group(0)[1:], text)
    text = EMOJI_PATTERN.sub(' ', text)
    return text


def filter_short_texts(df, min_words=5, text_col='Segmen_teks'):
    """Buang baris dgn teks < min_words kata. Return (df_bersih, jumlah_dibuang)."""
    wc = df[text_col].astype(str).str.split().str.len()
    n_drop = int((wc < min_words).sum())
    return df[wc >= min_words].reset_index(drop=True), n_drop


def dedupe_texts(df, text_col='Segmen_teks'):
    """Buang duplikat teks (pertahankan baris pertama). Return (df_bersih, jumlah_dibuang)."""
    before = len(df)
    df2 = df.drop_duplicates(subset=text_col).reset_index(drop=True)
    return df2, before - len(df2)


# =============================================================================
# 1. LOAD DATA
# =============================================================================

def load_data(data_dir, kaggle_dir):
    df_final = pd.read_csv(f'{data_dir}/data_final_labeled_FIXED.csv', encoding='utf-8-sig')
    df_mentah = pd.read_csv(f'{data_dir}/data_mentah_FIXED.csv', encoding='utf-8-sig')
    df_ahli = pd.read_csv(f'{data_dir}/data_ahli_FIXED.csv', encoding='utf-8-sig')
    df_param = pd.read_csv(f'{data_dir}/parameter_psikolog_FIXED.csv', encoding='utf-8-sig')
    y_final_v2 = df_final[TARGET_FINAL_V2].values.astype(float)
    y_ahli = df_ahli[CATEGORIES].values.astype(float)
    emb_mentah = None
    emb_ahli = None
    if kaggle_dir and os.path.exists(f'{kaggle_dir}/emb_mentah.npy'):
        emb_mentah = np.load(f'{kaggle_dir}/emb_mentah.npy')
        emb_ahli = np.load(f'{kaggle_dir}/emb_ahli.npy')
    return {
        'df_final': df_final, 'df_mentah': df_mentah,
        'df_ahli': df_ahli, 'df_param': df_param,
        'y_final_v2': y_final_v2, 'y_ahli': y_ahli,
        'emb_mentah': emb_mentah, 'emb_ahli': emb_ahli
    }


# =============================================================================
# 2. CLEAN TEXT — Jalur A (BERT)
# =============================================================================

def clean_text_bert(text, apply_slang=False):
    text = str(text).lower().strip()
    text = handle_noise_tokens(text)
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\d+', ' ', text)
    if apply_slang:
        text = normalize_slang(text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


# =============================================================================
# 3. CLEAN TEXT — Jalur B (Keyword)
# =============================================================================

STOPWORDS = set([
    'dan', 'di', 'ke', 'dari', 'yang', 'ini', 'itu', 'dengan', 'untuk',
    'pada', 'adalah', 'akan', 'telah', 'sudah', 'bisa', 'dapat', 'tidak',
    'ada', 'juga', 'atau', 'saat', 'oleh', 'sebagai', 'saya', 'aku',
    'kamu', 'dia', 'kami', 'kita', 'mereka', 'ia', 'anda', 'kau',
    'ku', 'mu', 'nya', 'lah', 'kah', 'pun', 'si', 'sang', 'para',
    'si', 'se', 'ter', 'per', 'ber', 'me', 'men', 'meng', 'mem',
    'menge', 'meny', 'diper', ' diper', 'ke', 'se', 'dalam', 'secara',
    'setelah', 'sebelum', 'ketika', 'sementara', 'karena', 'maka',
    'sehingga', 'namun', 'tetapi', 'sedangkan', 'melainkan', 'hingga',
    'sampai', 'tentang', 'mengenai', 'antar', 'antara', 'tanpa',
    'beserta', 'bagi', 'buat', 'all', 'the', 'and', 'for', 'are',
    'but', 'not', 'you', 'all', 'can', 'had', 'her', 'was', 'one',
    'our', 'out', 'has', 'have', 'been', 'some', 'very', 'too',
    'just', 'also', 'than', 'then', 'that', 'this', 'with', 'what',
    'when', 'where', 'which', 'who', 'whom', 'why', 'how', 'if',
    'while', 'because', 'so', 'do', 'does', 'did', 'doing', 'done',
    'get', 'got', 'getting', 'make', 'made', 'making', 'use', 'used',
    'using', 'say', 'said', 'saying', 'go', 'went', 'going', 'gone',
    'come', 'came', 'coming', 'take', 'took', 'taking', 'know',
    'knew', 'knowing', 'think', 'thought', 'thinking', 'give',
    'gave', 'given', 'giving', 'see', 'saw', 'seeing', 'seen'
])

def clean_text_for_keyword(text):
    """Bersihkan text: lower, hapus punctuation/digits, tapi TIDAK hapus stopwords.
    Stopwords tidak dihapus karena banyak keyword adalah multi-word phrase yang mengandung stopwords
    (contoh: \"tidak mau bicara\", \"sampai sekarang\", \"kesalahan saya\")."""
    text = str(text).lower().strip()
    text = handle_noise_tokens(text)
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\d+', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def clean_text_keyword(text, stopwords=None):
    """Legacy: bersihkan text + hapus stopwords.
    Hanya untuk analisis/EDA, JANGAN dipakai untuk keyword matching."""
    text = clean_text_for_keyword(text)
    if stopwords is None:
        stopwords = STOPWORDS
    words = [w for w in text.split() if w not in stopwords and len(w) > 1]
    return ' '.join(words)


# =============================================================================
# 4. BUILD KEYWORD DICTIONARY
# =============================================================================

def build_keyword_dict(df_param):
    kamus = {}
    kategori_map = {
        'intrusive': 'intrusive', 'avoidance': 'avoidance',
        'arousal': 'arousal', 'neg_cog_mood': 'neg_cog_mood'
    }
    keyword_col = None
    kategori_col = None
    for col in df_param.columns:
        col_lower = col.lower()
        if 'kata' in col_lower or 'keyword' in col_lower or 'parameter' in col_lower:
            keyword_col = col
        if col_lower == 'klaster':
            kategori_col = col
        elif kategori_col is None and ('kategori' in col_lower or 'category' in col_lower or 'cluster' in col_lower):
            kategori_col = col
    if keyword_col is None:
        keyword_col = df_param.columns[0]
    if kategori_col is None:
        kategori_col = df_param.columns[1]
    for _, row in df_param.iterrows():
        kat = str(row[kategori_col]).lower().strip()
        kw = str(row[keyword_col]).lower().strip()
        if kat in kategori_map:
            if kat not in kamus:
                kamus[kat] = []
            kamus[kat].append(kw)
    for k in kamus:
        kamus[k] = sorted(set(kamus[k]))
    return kamus


# =============================================================================
# 5. EXTRACT PSYCH FEATURES (8 fitur dari keyword)
# =============================================================================

def _match_keywords(text, keywords):
    """Match keywords against text. Handles single words and multi-word phrases."""
    text_lower = text.lower()
    matches = []
    for kw in keywords:
        if kw in text_lower:
            matches.append(kw)
    return matches

def extract_psych_features(df, kamus, text_col='Segmen_teks'):
    """Ekstrak keyword features dari teks.
    text_col: nama kolom yang berisi teks (mentah, tanpa stopword removal)."""
    rows = []
    for _, row in df.iterrows():
        text = clean_text_for_keyword(str(row.get(text_col, '')))
        feat = {}
        for kat, keywords in kamus.items():
            matches = _match_keywords(text, keywords)
            count = len(matches)
            score = count / len(keywords) if len(keywords) > 0 else 0.0
            feat[f'{kat}_keyword_count'] = count
            feat[f'{kat}_weighted_score'] = round(score, 4)
        rows.append(feat)
    return pd.DataFrame(rows)


# =============================================================================
# 6. COMPUTE PSYCH FEATURES — Single Text
# =============================================================================

def compute_psych_features_single(text, kamus):
    feat = {}
    for kat, keywords in kamus.items():
        matches = _match_keywords(text, keywords)
        count = len(matches)
        score = count / len(keywords) if len(keywords) > 0 else 0.0
        feat[f'{kat}_keyword_count'] = count
        feat[f'{kat}_weighted_score'] = round(score, 4)
    return feat


# =============================================================================
# 7. EVALUASI REGRESI
# =============================================================================

def evaluate_regression(y_true, y_pred):
    res = {'per_category': [], 'avg_r2': 0.0, 'avg_rmse': 0.0, 'avg_mae': 0.0}
    r2s, rmses, maes = [], [], []
    for i, cat in enumerate(CATEGORIES):
        r2 = r2_score(y_true[:, i], y_pred[:, i])
        rmse = np.sqrt(mean_squared_error(y_true[:, i], y_pred[:, i]))
        mae = mean_absolute_error(y_true[:, i], y_pred[:, i])
        r_val = pearsonr(y_true[:, i], y_pred[:, i])[0] if len(y_true) > 2 else 0.0
        res['per_category'].append({
            'Kategori': cat, 'R2': round(r2, 4), 'RMSE': round(rmse, 4),
            'MAE': round(mae, 4), 'Pearson_r': round(r_val, 4)
        })
        r2s.append(r2); rmses.append(rmse); maes.append(mae)
    res['avg_r2'] = round(np.mean(r2s), 4)
    res['avg_rmse'] = round(np.mean(rmses), 4)
    res['avg_mae'] = round(np.mean(maes), 4)
    return res


# =============================================================================
# 8. EVALUASI KLASIFIKASI (dominant category)
# =============================================================================

def evaluate_classification(y_true, y_pred):
    y_true_dom = np.argmax(y_true, axis=1)
    y_pred_dom = np.argmax(y_pred, axis=1)
    cm = confusion_matrix(y_true_dom, y_pred_dom, labels=range(4))
    return {
        'accuracy': round(accuracy_score(y_true_dom, y_pred_dom), 4),
        'precision': round(precision_score(y_true_dom, y_pred_dom, average='weighted', zero_division=0), 4),
        'recall': round(recall_score(y_true_dom, y_pred_dom, average='weighted', zero_division=0), 4),
        'f1': round(f1_score(y_true_dom, y_pred_dom, average='weighted', zero_division=0), 4),
        'confusion_matrix': cm.tolist()
    }


# =============================================================================
# 9. PLOT REGRESI
# =============================================================================

def plot_regression_results(y_true, y_pred, save_path=None):
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    for i, cat in enumerate(CATEGORIES):
        ax = axes[i // 2, i % 2]
        ax.scatter(y_true[:, i], y_pred[:, i], alpha=0.5, c=CAT_COLORS[i], edgecolors='black', linewidth=0.5)
        ax.plot([0, 1], [0, 1], 'r--', alpha=0.7)
        r2 = r2_score(y_true[:, i], y_pred[:, i])
        rmse = np.sqrt(mean_squared_error(y_true[:, i], y_pred[:, i]))
        ax.set_title(f'{cat} (R²={r2:.4f}, RMSE={rmse:.4f})', fontweight='bold')
        ax.set_xlabel('Actual'); ax.set_ylabel('Predicted'); ax.grid(True, alpha=0.3)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


# =============================================================================
# 10. SAVE / LOAD SPLIT INDICES
# =============================================================================

def save_split_indices(output_dir, idx_train_val, idx_holdout):
    os.makedirs(f'{output_dir}/splits', exist_ok=True)
    np.save(f'{output_dir}/splits/gold_idx_train_val.npy', idx_train_val)
    np.save(f'{output_dir}/splits/gold_idx_holdout.npy', idx_holdout)
    with open(f'{output_dir}/splits/split_info.json', 'w') as f:
        json.dump({'n_train_val': len(idx_train_val), 'n_holdout': len(idx_holdout), 'seed': SEED}, f, indent=2)
    print(f'Split saved: {len(idx_train_val)} train-val, {len(idx_holdout)} holdout')


def load_split_indices(output_dir):
    idx_train_val = np.load(f'{output_dir}/splits/gold_idx_train_val.npy')
    idx_holdout = np.load(f'{output_dir}/splits/gold_idx_holdout.npy')
    return idx_train_val, idx_holdout


# =============================================================================
# 11. K-FOLD CROSS VALIDATION
# =============================================================================

def run_kfold_cv(X, y, n_splits=5, random_state=SEED):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    y_dominant = np.argmax(y, axis=1)
    fold_metrics = []
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y_dominant)):
        fold_metrics.append({'fold': fold + 1, 'n_train': len(train_idx), 'n_val': len(val_idx)})
    return fold_metrics


# =============================================================================
# 12. COMPARISON TABLE
# =============================================================================

def create_comparison_table(results_dict):
    rows = []
    for method_name, res in results_dict.items():
        reg = res['regression']
        cls = res['classification']
        row = {'Metode': method_name}
        for p in reg['per_category']:
            row[f'{p["Kategori"]}_R2'] = p['R2']
            row[f'{p["Kategori"]}_RMSE'] = p['RMSE']
        row['Avg_R2'] = reg['avg_r2']
        row['Avg_RMSE'] = reg['avg_rmse']
        row['Accuracy'] = cls['accuracy']
        row['F1'] = cls['f1']
        rows.append(row)
    return pd.DataFrame(rows)


# =============================================================================
# 13. PREDIKSI SINGLE TEXT
# =============================================================================

def predict_single_text(text, model_bert, tokenizer, scaler, pca, svr_models, kamus, device='cpu', max_length=256):
    text_bert = clean_text_bert(text)
    text_kw = clean_text_for_keyword(text)
    enc = tokenizer(text_bert, truncation=True, padding='max_length', max_length=max_length, return_tensors='pt')
    enc = {k: v.to(device) for k, v in enc.items()}
    model_bert.eval()
    with torch.no_grad():
        scores, emb = model_bert(enc['input_ids'], enc['attention_mask'])
    emb_np = emb.cpu().numpy()
    psych = compute_psych_features_single(text_kw, kamus)
    psych_arr = np.array([[psych[c] for c in PSYCH_FEATURE_COLS]])
    X = np.hstack([emb_np, psych_arr])
    X_sc = scaler.transform(X)
    X_pca = pca.transform(X_sc)
    preds = np.array([np.clip(svr.predict(X_pca), 0, 1)[0] for svr in svr_models])
    return preds
