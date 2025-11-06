# Anomaly Hunter Pro — NiceGUI (Production-Ready)
# ------------------------------------------------
# Fully working NiceGUI implementation of your Streamlit app.
# Single-file for easy deployment on Render/Railway/Fly/Azure.
#
# HOW TO RUN LOCALLY
#   pip install -r requirements.txt
#   python app.py
#
# RENDER/Railway HOSTING
#   Render uses $PORT; this app binds to 0.0.0.0:$PORT automatically.
#
# REQUIREMENTS (requirements.txt)
#   nicegui
#   pandas
#   numpy
#   duckdb
#   pyarrow
#   scikit-learn
#   plotly
#   reportlab
#   openpyxl
#
# NOTES
# - Uses per-client in-memory store for DataFrame and config.
# - Parquet conversion via pyarrow (saved to temp dir) for DuckDB parquet_scan performance.
# - ML: Isolation Forest, LOF, One-Class SVM.
# - Statistical: Z-Score, IQR.
# - Plotly visualizations.
# - PDF report via ReportLab.

from nicegui import ui, app
import os
import io
import tempfile
import time
from datetime import datetime

import pandas as pd
import numpy as np
import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler

import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch

# ------------------------------------------------
# Per-client session storage
# ------------------------------------------------
CLIENT_STATE: dict[str, dict] = {}

def state():
    cid = ui.context.client.id
    if cid not in CLIENT_STATE:
        tmpdir = tempfile.mkdtemp(prefix='ahp_')
        CLIENT_STATE[cid] = {
            'tmp_dir': tmpdir,
            'df': None,
            'parquet_path': None,
            'duck': duckdb.connect(':memory:'),
            'column_info': {},
            'results_df': None,
            'selected_numeric': [],
            'selected_categorical': [],
            'selected_date': None,
            'method_used': None,
        }
    return CLIENT_STATE[cid]

# ------------------------------------------------
# Utility functions
# ------------------------------------------------

def detect_file_type(filename: str) -> str | None:
    fn = filename.lower()
    for ext in ('csv', 'xlsx', 'xls', 'txt', 'parquet'):
        if fn.endswith('.' + ext):
            return ext
    return None


def convert_to_parquet(file_bytes: bytes, filename: str, st: dict) -> tuple[str | None, int, int]:
    try:
        ext = detect_file_type(filename)
        if not ext:
            ui.notify(f'Unsupported file type: {filename}', color='negative')
            return None, 0, 0

        # Read to DataFrame
        if ext == 'csv':
            df = pd.read_csv(io.BytesIO(file_bytes), low_memory=False, encoding='utf-8', encoding_errors='replace')
        elif ext in ('xlsx', 'xls'):
            df = pd.read_excel(io.BytesIO(file_bytes), engine='openpyxl' if ext == 'xlsx' else None)
        elif ext == 'txt':
            sample = file_bytes[:2048].decode('utf-8', errors='replace')
            delimiter = ',' if ',' in sample else ('\t' if '\t' in sample else None)
            df = pd.read_csv(io.BytesIO(file_bytes), delimiter=delimiter, low_memory=False, encoding='utf-8', encoding_errors='replace')
        elif ext == 'parquet':
            df = pd.read_parquet(io.BytesIO(file_bytes))
        else:
            ui.notify('Unsupported format', color='negative')
            return None, 0, 0

        # Optimize dtypes
        for col in df.select_dtypes(include=['float64']).columns:
            df[col] = pd.to_numeric(df[col], downcast='float', errors='coerce')
        for col in df.select_dtypes(include=['int64']).columns:
            df[col] = pd.to_numeric(df[col], downcast='integer', errors='coerce')
        # Try parse dates for object-like columns with numbers
        for col in df.select_dtypes(include=['object']).columns:
            try:
                s = df[col].dropna()
                if not s.empty and any(ch.isdigit() for ch in str(s.iloc[0])):
                    parsed = pd.to_datetime(df[col], errors='ignore')
                    if not pd.api.types.is_object_dtype(parsed):
                        df[col] = parsed
            except Exception:
                pass

        # Save as Parquet to temp path
        parquet_path = os.path.join(st['tmp_dir'], 'data.parquet')
        table = pa.Table.from_pandas(df)
        pq.write_table(table, parquet_path, compression='snappy')

        st['df'] = df
        st['parquet_path'] = parquet_path
        return parquet_path, df.shape[0], df.shape[1]
    except Exception as e:
        ui.notify(f'Error converting file: {e}', color='negative')
        return None, 0, 0


def get_column_stats(st: dict) -> dict:
    con = st['duck']
    path = st['parquet_path']
    info = {}
    try:
        schema = con.execute(f"SELECT * FROM parquet_scan('{path}') LIMIT 0").description
        for col_name, col_type, *_ in schema:
            stats = con.execute(f"""
                SELECT COUNT(*) AS total,
                       COUNT(DISTINCT "{col_name}") AS distinct_count,
                       COUNT(*) - COUNT("{col_name}") AS null_count
                FROM parquet_scan('{path}')
            """).fetchone()
            total, distinct_count, null_count = stats
            info[col_name] = {
                'type': str(col_type),
                'total': total,
                'distinct': distinct_count,
                'nulls': null_count,
                'null_pct': (null_count / total * 100) if total else 0.0,
            }
        return info
    except Exception as e:
        ui.notify(f'Error reading schema: {e}', color='negative')
        return {}


def sample_df(st: dict, limit: int = 1000) -> pd.DataFrame:
    return st['duck'].execute(f"SELECT * FROM parquet_scan('{st['parquet_path']}') LIMIT {limit}").df()

# ------------------------------------------------
# Anomaly detection engines
# ------------------------------------------------

def detect_statistical(st: dict, numeric_cols: list[str], method: str = 'zscore', threshold: float = 3.0) -> pd.DataFrame:
    con = st['duck']
    path = st['parquet_path']
    if method == 'zscore':
        parts = [f"ABS((\"{c}\" - AVG(\"{c}\") OVER ()) / NULLIF(STDDEV(\"{c}\") OVER (), 0)) AS z_{c}" for c in numeric_cols]
        query = f"""
            SELECT *, {', '.join(parts)},
                   GREATEST({', '.join([f'z_{c}' for c in numeric_cols])}) AS max_z
            FROM parquet_scan('{path}')
        """
        df = con.execute(query).df()
        df['anomaly'] = (df['max_z'] > threshold).astype(int)
        df['anomaly_score'] = df['max_z']
        return df
    else:  # IQR
        bounds = {}
        for c in numeric_cols:
            q1, q3 = con.execute(f"""
                SELECT percentile_cont(0.25) WITHIN GROUP (ORDER BY "{c}"),
                       percentile_cont(0.75) WITHIN GROUP (ORDER BY "{c}")
                FROM parquet_scan('{path}') WHERE "{c}" IS NOT NULL
            """).fetchone()
            iqr = q3 - q1
            bounds[c] = (q1 - 1.5 * iqr, q3 + 1.5 * iqr)
        conds = [f'("{c}" < {lo} OR "{c}" > {hi})' for c, (lo, hi) in bounds.items()]
        df = con.execute(f"SELECT *, CASE WHEN {' OR '.join(conds)} THEN 1 ELSE 0 END AS anomaly FROM parquet_scan('{path}')").df()
        # score = max deviation from bounds
        scores = []
        for c, (lo, hi) in bounds.items():
            s = np.maximum(np.maximum(lo - df[c], 0), np.maximum(df[c] - hi, 0))
            scores.append(s)
        df['anomaly_score'] = np.max(scores, axis=0) if scores else 0
        return df


def detect_ml(df: pd.DataFrame, numeric_cols: list[str], method: str, contamination: float) -> pd.DataFrame:
    X = df[numeric_cols].copy()
    for c in numeric_cols:
        X[c] = X[c].fillna(X[c].median())
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X.values)

    if method == 'isolation_forest':
        model = IsolationForest(contamination=contamination, random_state=42, n_jobs=-1)
        preds = model.fit_predict(Xs)
        scores = -model.score_samples(Xs)  # higher = more anomalous
    elif method == 'lof':
        n_neighbors = min(20, len(Xs) - 1) if len(Xs) > 1 else 1
        model = LocalOutlierFactor(n_neighbors=n_neighbors, contamination=contamination, n_jobs=-1)
        preds = model.fit_predict(Xs)
        scores = -model.negative_outlier_factor_
    else:  # one_class_svm
        model = OneClassSVM(nu=contamination, kernel='rbf', gamma='auto')
        preds = model.fit_predict(Xs)
        scores = -model.score_samples(Xs)

    out = df.copy()
    out['anomaly'] = (preds == -1).astype(int)
    out['anomaly_score'] = scores
    return out

# ------------------------------------------------
# Insights and visuals
# ------------------------------------------------

def generate_insights(df: pd.DataFrame, cat_cols: list[str], num_cols: list[str], method_label: str) -> dict:
    total = len(df)
    anomalies = int(df['anomaly'].sum()) if 'anomaly' in df.columns else 0
    pct = (anomalies / total * 100) if total else 0
    insights = {
        'total_records': total,
        'anomalies': anomalies,
        'anomaly_rate': pct,
        'method': method_label,
        'categorical_insights': {},
        'feature_importance': {},
        'top_anomalies': [],
    }
    if cat_cols:
        for c in cat_cols:
            if c in df.columns:
                grp = df.groupby(c)['anomaly'].agg(['sum', 'count']).reset_index().rename(columns={'sum': 'anomaly_count', 'count': 'total_count'})
                grp['anomaly_rate'] = grp['anomaly_count'] / grp['total_count'] * 100
                grp = grp.sort_values('anomaly_rate', ascending=False)
                insights['categorical_insights'][c] = {
                    'top_categories': grp.head(10).to_dict('records'),
                    'highest_rate': (grp.iloc[0].to_dict() if len(grp) else None),
                }
    if num_cols:
        anom = df[df['anomaly'] == 1] if 'anomaly' in df.columns else pd.DataFrame()
        norm = df[df['anomaly'] == 0] if 'anomaly' in df.columns else pd.DataFrame()
        for c in num_cols:
            if c in df.columns and len(anom) and len(norm):
                insights['feature_importance'][c] = {
                    'anomaly_mean': float(anom[c].mean()),
                    'normal_mean': float(norm[c].mean()),
                    'difference': float(abs(anom[c].mean() - norm[c].mean())),
                }
    if 'anomaly_score' in df.columns:
        insights['top_anomalies'] = df.nlargest(5, 'anomaly_score').to_dict('records')
    return insights


def figures(df: pd.DataFrame, numeric_cols: list[str], cat_cols: list[str], date_col: str | None):
    figs = {}
    # Pie
    if 'anomaly' in df.columns:
        vc = df['anomaly'].value_counts()
        figs['pie'] = go.Figure(data=[go.Pie(labels=['Normal', 'Anomaly'], values=[int(vc.get(0, 0)), int(vc.get(1, 0))], hole=0.4)])
        figs['pie'].update_layout(title='Anomaly Distribution')
    # Histogram
    if 'anomaly_score' in df.columns:
        figs['hist'] = px.histogram(df, x='anomaly_score', color='anomaly', nbins=50, title='Anomaly Score Distribution')
    # Time series
    if date_col and date_col in df.columns:
        try:
            if not pd.api.types.is_datetime64_any_dtype(df[date_col]):
                df = df.copy()
                df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
            d = df.sort_values(date_col).groupby(pd.Grouper(key=date_col, freq='D')).agg({'anomaly': ['sum', 'count']}).reset_index()
            d.columns = [date_col, 'anomalies', 'total']
            d['anomaly_rate'] = (d['anomalies'] / d['total'] * 100).fillna(0)
            f = make_subplots(specs=[[{"secondary_y": True}]])
            f.add_trace(go.Scatter(x=d[date_col], y=d['anomalies'], name='Anomaly Count', fill='tozeroy'), secondary_y=False)
            f.add_trace(go.Scatter(x=d[date_col], y=d['anomaly_rate'], name='Anomaly Rate (%)', line=dict(dash='dash')), secondary_y=True)
            f.update_layout(title='Anomalies Over Time', hovermode='x unified')
            f.update_xaxes(title='Date')
            f.update_yaxes(title_text='Anomaly Count', secondary_y=False)
            f.update_yaxes(title_text='Anomaly Rate (%)', secondary_y=True)
            figs['time'] = f
        except Exception:
            pass
    # Scatter
    if len(numeric_cols) >= 2:
        sample = df.sample(min(10000, len(df))) if len(df) > 10000 else df
        figs['scatter'] = px.scatter(sample, x=numeric_cols[0], y=numeric_cols[1], color=('anomaly' if 'anomaly' in df.columns else None), opacity=0.7, title=f'{numeric_cols[0]} vs {numeric_cols[1]}')
    # Category bars
    if cat_cols:
        for i, c in enumerate(cat_cols[:3]):
            if c in df.columns and 'anomaly' in df.columns:
                g = df.groupby(c)['anomaly'].agg(['sum', 'count']).reset_index().rename(columns={'sum':'anomaly_count','count':'total_count'})
                g['anomaly_rate'] = g['anomaly_count']/g['total_count']*100
                g = g.sort_values('anomaly_rate', ascending=False).head(15)
                figs[f'cat_{i}'] = px.bar(g, x=c, y='anomaly_rate', title=f'Top 15 {c} by Anomaly Rate')
    # Boxplot
    if len(numeric_cols) > 0 and 'anomaly' in df.columns:
        from math import ceil
        cols = min(3, len(numeric_cols))
        f = make_subplots(rows=1, cols=cols, subplot_titles=numeric_cols[:cols])
        for i, c in enumerate(numeric_cols[:cols], start=1):
            for val, name in [(0, 'Normal'), (1, 'Anomaly')]:
                y = df[df['anomaly'] == val][c]
                f.add_trace(go.Box(y=y, name=name, showlegend=(i == 1)), row=1, col=i)
        f.update_layout(title='Feature Distribution by Anomaly Status')
        figs['box'] = f
    return figs

# ------------------------------------------------
# PDF report
# ------------------------------------------------

def pdf_report(ins: dict, cat_cols: list[str], num_cols: list[str]) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter, topMargin=0.5*inch, bottomMargin=0.5*inch)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle('T', parent=styles['Heading1'], fontSize=22, textColor=colors.HexColor('#667eea'), alignment=1, spaceAfter=18)
    h_style = ParagraphStyle('H', parent=styles['Heading2'], fontSize=15, textColor=colors.HexColor('#764ba2'), spaceAfter=8)
    elems = []
    elems.append(Paragraph('Anomaly Hunter Pro — Analysis Report', title_style))
    elems.append(Spacer(1, 10))
    elems.append(Paragraph(f"Total Records: {ins['total_records']:,}", styles['Normal']))
    elems.append(Paragraph(f"Anomalies: {ins['anomalies']:,} ({ins['anomaly_rate']:.2f}%)", styles['Normal']))
    elems.append(Paragraph(f"Method: {ins['method']}", styles['Normal']))
    elems.append(Paragraph(f"Generated: {datetime.now():%Y-%m-%d %H:%M:%S}", styles['Normal']))

    # Categorical
    if ins.get('categorical_insights'):
        for c, data in ins['categorical_insights'].items():
            top = data.get('top_categories') or []
            if top:
                elems.append(Spacer(1, 8))
                elems.append(Paragraph(f'Top Categories by Anomaly Rate — {c}', h_style))
                tbl = [['Category', 'Anomaly Count', 'Total Count', 'Anomaly Rate (%)']]
                for row in top[:10]:
                    tbl.append([
                        str(row.get(c, ''))[:30],
                        str(row.get('anomaly_count', 0)),
                        str(row.get('total_count', 0)),
                        f"{row.get('anomaly_rate', 0):.2f}",
                    ])
                t = Table(tbl, colWidths=[2.5*inch, 1.3*inch, 1.3*inch, 1.5*inch])
                t.setStyle(TableStyle([
                    ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#667eea')),
                    ('TEXTCOLOR', (0,0), (-1,0), colors.whitesmoke),
                    ('ALIGN', (0,0), (-1,-1), 'CENTER'),
                    ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
                    ('GRID', (0,0), (-1,-1), 0.5, colors.grey),
                ]))
                elems.append(t)

    # Feature importance
    fi = ins.get('feature_importance') or {}
    if fi:
        elems.append(Spacer(1, 8))
        elems.append(Paragraph('Feature Analysis', h_style))
        tbl = [['Feature', 'Anomaly Mean', 'Normal Mean', 'Δ']]
        for k, v in fi.items():
            tbl.append([k, f"{v['anomaly_mean']:.2f}", f"{v['normal_mean']:.2f}", f"{v['difference']:.2f}"])
        t = Table(tbl, colWidths=[2.0*inch, 1.4*inch, 1.4*inch, 1.0*inch])
        t.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#764ba2')),
            ('TEXTCOLOR', (0,0), (-1,0), colors.whitesmoke),
            ('ALIGN', (0,0), (-1,-1), 'CENTER'),
            ('GRID', (0,0), (-1,-1), 0.5, colors.grey),
        ]))
        elems.append(t)

    doc.build(elems)
    buf.seek(0)
    return buf.getvalue()

# ------------------------------------------------
# UI Components
# ------------------------------------------------

def header():
    with ui.card().classes('w-full bg-gradient-to-r from-indigo-500 to-purple-600 text-white p-6 rounded-2xl shadow-md'):
        ui.label('🎯 Anomaly Hunter Pro').classes('text-2xl font-bold')
        ui.label('Enterprise-Grade Anomaly Detection | DuckDB • PyArrow • scikit-learn • Plotly').classes('opacity-90')


def upload_section(st: dict):
    with ui.card().classes('w-full p-4'):
        ui.label('📤 Upload Your Data').classes('text-lg font-semibold')
        status = ui.label('').classes('text-sm')

        def on_upload(e):
            status.text = 'Processing file...'
            with ui.loading_indicator():
                content = e.content.read()
                path, rows, cols = convert_to_parquet(content, e.name, st)
                if path:
                    st['column_info'] = get_column_stats(st)
                    status.text = f'✅ Processed: {rows:,} rows, {cols} columns (Parquet optimized)'
                else:
                    status.text = '❌ Failed to process file'

        ui.upload(on_upload=on_upload, auto_upload=True, max_file_size=1024*1024*1024).classes('border rounded p-4')

        with ui.row():
            def load_sample():
                np.random.seed(42)
                n = 10000
                f1 = np.random.normal(100, 15, n)
                f2 = np.random.normal(200, 30, n)
                f3 = np.random.normal(50, 10, n)
                idx = np.random.choice(n, size=int(n*0.05), replace=False)
                f1[idx] *= np.random.uniform(2,4, len(idx))
                f2[idx] *= np.random.uniform(0.2,0.5, len(idx))
                cats = np.random.choice(list('ABCDE'), n)
                depts = np.random.choice(['Sales','Marketing','Engineering','Support'], n)
                df = pd.DataFrame({'Category':cats,'Department':depts,'Feature_1':f1,'Feature_2':f2,'Feature_3':f3,'Date':pd.date_range('2024-01-01', periods=n, freq='H')})
                # Save parquet
                table = pa.Table.from_pandas(df)
                path = os.path.join(st['tmp_dir'], 'sample.parquet')
                pq.write_table(table, path, compression='snappy')
                st['df'] = df
                st['parquet_path'] = path
                st['column_info'] = get_column_stats(st)
                ui.notify('Sample data loaded', color='positive')

            ui.button('Use Sample Data', on_click=load_sample, color='primary').props('unelevated')

        # Overview (if loaded)
        def draw_overview():
            if st['parquet_path']:
                info = st['column_info']
                rows = st['duck'].execute(f"SELECT COUNT(*) FROM parquet_scan('{st['parquet_path']}')").fetchone()[0]
                with ui.row().classes('gap-4 mt-3'):
                    metric('Total Rows', f"{rows:,}")
                    metric('Total Columns', f"{len(info)}")
                    numeric_types = ['INTEGER','BIGINT','SMALLINT','TINYINT','DOUBLE','FLOAT','DECIMAL','NUMERIC','REAL','INT','NUMBER']
                    num_count = sum(1 for v in info.values() if any(t in v['type'].upper() for t in numeric_types))
                    metric('Numeric Columns', str(num_count))
                    cat_count = sum(1 for v in info.values() if 'VARCHAR' in v['type'].upper() or 'STRING' in v['type'].upper())
                    metric('Categorical Columns', str(cat_count))

                with ui.expansion('🔍 View Column Details').classes('mt-2 w-full'):
                    df_cols = pd.DataFrame([{ 'Column': c, 'Type': i['type'], 'Distinct': i['distinct'], 'Nulls': i['nulls'], 'Null %': f"{i['null_pct']:.2f}%" } for c,i in info.items()])
                    ui.aggrid.from_pandas(df_cols).classes('w-full h-64')

                with ui.expansion('👀 Data Preview (First 1000 rows)'):
                    ui.aggrid.from_pandas(sample_df(st, 1000)).classes('w-full h-64')

        draw_overview()


def metric(label: str, value: str):
    with ui.card().classes('p-3 min-w-[180px] bg-gradient-to-r from-indigo-500 to-purple-500 text-white rounded-xl'):
        ui.label(label).classes('text-xs opacity-90')
        ui.label(value).classes('text-2xl font-bold')


def analysis_section(st: dict):
    with ui.card().classes('w-full p-4'):
        ui.label('🔍 Analysis Configuration').classes('text-lg font-semibold')
        if not st['parquet_path']:
            ui.label('Load data first in the Upload section.').classes('text-negative')
            return

        info = st['column_info']
        numeric_types = ['INTEGER','BIGINT','SMALLINT','TINYINT','DOUBLE','FLOAT','DECIMAL','NUMERIC','REAL','INT','NUMBER']
        numeric_cols_available = [c for c,i in info.items() if any(t in i['type'].upper() for t in numeric_types)]
        categorical_cols_available = [c for c,i in info.items() if ('VARCHAR' in i['type'].upper() or 'STRING' in i['type'].upper())]
        date_cols_available = [c for c,i in info.items() if ('DATE' in i['type'].upper() or 'TIMESTAMP' in i['type'].upper())]

        with ui.grid(columns=3).classes('w-full gap-4'):
            sel_cat = ui.select(options=categorical_cols_available, multiple=True, label='Categorical Columns').classes('w-full')
            sel_num = ui.select(options=numeric_cols_available, multiple=True, label='Numeric Columns', value=numeric_cols_available[:3]).classes('w-full')
            sel_date = ui.select(options=['None'] + date_cols_available, label='Date Column (optional)', value='None').classes('w-full')

        ui.separator()
        method_group = ui.toggle(['Statistical (Fast)', 'Machine Learning (Advanced)'], value='Statistical (Fast)')

        # Statistical settings
        with ui.row().classes('items-center gap-4') as stat_row:
            stat_algo = ui.select(['Z-Score', 'IQR Method'], label='Algorithm', value='Z-Score')
            z_thresh = ui.number(label='Z-Score Threshold', value=3.0, format='%.1f', step=0.5)

        # ML settings
        with ui.row().classes('items-center gap-4') as ml_row:
            ml_algo = ui.select(['Isolation Forest', 'Local Outlier Factor', 'One-Class SVM'], label='Algorithm', value='Isolation Forest')
            contamination = ui.number(label='Expected Anomaly Rate', value=0.1, step=0.01, format='%.2f', min=0.01, max=0.5)
            use_sampling = ui.checkbox('Use Sampling', value=False)
            sample_size = ui.number(label='Sample Size (if sampling)', value=50000, step=1000)

        def toggle_rows():
            if method_group.value.startswith('Statistical'):
                stat_row.visible = True
                ml_row.visible = False
            else:
                stat_row.visible = False
                ml_row.visible = True
        method_group.on_value_change(lambda e: toggle_rows())
        toggle_rows()

        run_btn = ui.button('🚀 Run Anomaly Detection', color='primary').props('unelevated')
        status = ui.label('')

        @run_btn.on('click')
        def _run():
            if not sel_num.value:
                ui.notify('Select at least one numeric column', color='negative')
                return
            numeric_cols = sel_num.value
            categorical_cols = sel_cat.value or []
            date_col = None if (sel_date.value in (None, 'None')) else sel_date.value
            t0 = time.time()
            with ui.loading_indicator():
                try:
                    if method_group.value.startswith('Statistical'):
                        method = 'zscore' if stat_algo.value == 'Z-Score' else 'iqr'
                        df_res = detect_statistical(st, numeric_cols, method, float(z_thresh.value) if method=='zscore' else 3.0)
                        st['method_used'] = stat_algo.value
                    else:
                        # Materialize pandas from parquet for ML
                        total_rows = st['duck'].execute(f"SELECT COUNT(*) FROM parquet_scan('{st['parquet_path']}')").fetchone()[0]
                        if use_sampling.value and sample_size.value and int(sample_size.value) < total_rows:
                            dfp = st['duck'].execute(f"SELECT * FROM parquet_scan('{st['parquet_path']}') USING SAMPLE {int(sample_size.value)} ROWS").df()
                            ui.notify(f'Using sample of {len(dfp):,} rows for ML')
                        else:
                            dfp = st['duck'].execute(f"SELECT * FROM parquet_scan('{st['parquet_path']}')").df()
                        method_map = {
                            'Isolation Forest': 'isolation_forest',
                            'Local Outlier Factor': 'lof',
                            'One-Class SVM': 'one_class_svm',
                        }
                        df_res = detect_ml(dfp, numeric_cols, method_map[ml_algo.value], float(contamination.value))
                        st['method_used'] = ml_algo.value
                    st['results_df'] = df_res
                    st['selected_numeric'] = numeric_cols
                    st['selected_categorical'] = categorical_cols
                    st['selected_date'] = date_col
                    dt = time.time() - t0
                    status.text = f'✅ Analysis complete in {dt:.2f} seconds'
                    ui.run_javascript('window.scrollTo({top: document.body.scrollHeight, behavior: "smooth"});')
                except Exception as e:
                    ui.notify(f'Error during analysis: {e}', color='negative')


def results_section(st: dict):
    with ui.card().classes('w-full p-4'):
        ui.label('📊 Results').classes('text-lg font-semibold')
        if st['results_df'] is None:
            ui.label('No results yet. Run analysis first.').classes('text-warning')
            return
        df = st['results_df']
        num_cols = st['selected_numeric']
        cat_cols = st['selected_categorical']
        date_col = st['selected_date']
        method = st['method_used'] or 'N/A'

        ins = generate_insights(df, cat_cols, num_cols, method)

        with ui.row().classes('gap-4'):
            metric('Total Records', f"{ins['total_records']:,}")
            metric('Anomalies', f"{ins['anomalies']:,}")
            metric('Anomaly Rate', f"{ins['anomaly_rate']:.2f}%")
            metric('Method Used', method)

        ui.separator()
        ui.label('📈 Visualizations').classes('font-semibold')
        figs = figures(df, num_cols, cat_cols, date_col)
        grid_keys = ['pie','hist','time','scatter','box'] + [k for k in figs.keys() if k.startswith('cat_')]
        for k in grid_keys:
            if k in figs:
                ui.plotly(figs[k]).classes('w-full')

        ui.separator()
        ui.label('💡 Key Insights').classes('font-semibold')
        with ui.grid(columns=2).classes('gap-4'):
            with ui.card().classes('p-3'):
                ui.label('🎯 Overall Summary').classes('font-semibold')
                ui.markdown(f"- Analyzed **{ins['total_records']:,}** records using **{method}**\n- Detected **{ins['anomalies']:,}** anomalies (**{ins['anomaly_rate']:.2f}%**)\n- Features analyzed: **{', '.join(num_cols)}" + (f"\n- Categorical groupings: **{', '.join(cat_cols)}**" if cat_cols else '') + (f"\n- Time analysis: **{date_col}**" if date_col else ''))
            with ui.card().classes('p-3'):
                ui.label('📊 Feature Contributions').classes('font-semibold')
                fi = ins.get('feature_importance') or {}
                if fi:
                    items = sorted(fi.items(), key=lambda x: x[1]['difference'], reverse=True)[:5]
                    for name, vals in items:
                        ui.label(f"• {name}: Anomaly avg={vals['anomaly_mean']:.2f}, Normal avg={vals['normal_mean']:.2f}, Δ={vals['difference']:.2f}")
                else:
                    ui.label('N/A')

        if ins.get('categorical_insights'):
            ui.separator()
            ui.label('📋 Categorical Analysis').classes('font-semibold')
            for c, data in ins['categorical_insights'].items():
                with ui.expansion(f'Top Categories by Anomaly Rate — {c}', value=True):
                    top = pd.DataFrame(data.get('top_categories') or [])
                    if not top.empty:
                        cols = [col for col in [c, 'anomaly_count','total_count','anomaly_rate'] if col in top.columns]
                        T = top[cols].head(10)
                        if 'anomaly_rate' in T.columns:
                            T['anomaly_rate'] = T['anomaly_rate'].round(2)
                        ui.aggrid.from_pandas(T).classes('w-full h-64')

        # Top anomalies table
        if ins.get('top_anomalies'):
            with ui.expansion('🔝 Top 5 Anomalies by Score'):
                T = pd.DataFrame(ins['top_anomalies'])
                show_cols = (cat_cols or []) + num_cols + ['anomaly_score']
                show_cols = [c for c in show_cols if c in T.columns]
                ui.aggrid.from_pandas(T[show_cols] if show_cols else T).classes('w-full h-64')

        with ui.expansion('📋 Full Results Table'):
            ui.aggrid.from_pandas(df).classes('w-full h-80')

        ui.separator()
        ui.label('💾 Export').classes('font-semibold')
        with ui.row().classes('gap-4'):
            def download_csv():
                b = io.BytesIO()
                df.to_csv(b, index=False)
                b.seek(0)
                ui.download(b.getvalue(), filename=f"anomaly_results_{datetime.now():%Y%m%d_%H%M%S}.csv")
            def download_parquet():
                b = io.BytesIO()
                df.to_parquet(b, compression='snappy', index=False)
                b.seek(0)
                ui.download(b.getvalue(), filename=f"anomaly_results_{datetime.now():%Y%m%d_%H%M%S}.parquet")
            def download_pdf():
                b = pdf_report(ins, cat_cols, num_cols)
                ui.download(b, filename=f"anomaly_report_{datetime.now():%Y%m%d_%H%M%S}.pdf")
            ui.button('📥 CSV', on_click=download_csv)
            ui.button('📥 Parquet', on_click=download_parquet)
            ui.button('📥 PDF Report', on_click=download_pdf)


# ------------------------------------------------
# Page assembly
# ------------------------------------------------
@ui.page('/')
def main():
    st = state()
    header()
    with ui.tabs().classes('mt-4') as tabs:
        tab1 = ui.tab('📂 Data Upload')
        tab2 = ui.tab('🔍 Analysis')
        tab3 = ui.tab('📊 Results')
    with ui.tab_panels(tabs, value=tab1).classes('w-full'):
        with ui.tab_panel(tab1):
            upload_section(st)
        with ui.tab_panel(tab2):
            analysis_section(st)
        with ui.tab_panel(tab3):
            results_section(st)


if __name__ in ('__main__', '__mp_main__'):
    PORT = int(os.environ.get('PORT', 8080))
    ui.run(host='0.0.0.0', port=PORT, title='Anomaly Hunter Pro — NiceGUI', reload=False)
