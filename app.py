import os
import sqlite3
import pandas as pd
from flask import Flask, render_template, request
from anomaly_detector import detect_anomalies
from invoice_ocr import extract_invoice_data

app = Flask(__name__, template_folder='.')
UPLOAD_FOLDER = 'uploads'
DB_PATH = 'auditai.db'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        'CREATE TABLE IF NOT EXISTS audit_logs '
        '(id INTEGER PRIMARY KEY AUTOINCREMENT, filename TEXT, total_rows INTEGER, flagged_rows INTEGER)'
    )
    conn.commit()
    conn.close()


@app.route('/', methods=['GET', 'POST'])
def index():
    results = ocr_result = summary = error = None
    if request.method == 'POST':
        action = request.form.get('action')
        if action == 'audit_csv':
            f = request.files.get('csv_file')
            if f and f.filename.endswith('.csv'):
                df = pd.read_csv(f)
                cols = df.select_dtypes(include='number').columns.tolist()
                if not cols:
                    error = 'CSV needs at least one numeric column.'
                else:
                    aud = detect_anomalies(df, cols)
                    fl = int(aud['final_flag'].sum())
                    summary = {'total': len(aud), 'flagged': fl}
                    results = aud.head(50).to_dict(orient='records')
                    conn = sqlite3.connect(DB_PATH)
                    conn.execute(
                        'INSERT INTO audit_logs (filename, total_rows, flagged_rows) VALUES (?, ?, ?)',
                        (f.filename, len(aud), fl),
                    )
                    conn.commit()
                    conn.close()
            else:
                error = 'Upload a valid .csv file.'
        elif action == 'scan_invoice':
            img = request.files.get('invoice_file')
            if img:
                p = os.path.join(UPLOAD_FOLDER, img.filename)
                img.save(p)
                try:
                    ocr_result = extract_invoice_data(p)
                except Exception as e:
                    error = str(e)
    return render_template('index.html', results=results, ocr_result=ocr_result, summary=summary, error=error)


if __name__ == '__main__':
    init_db()
    app.run(debug=True)
