# Deployment guide

## Streamlit Community Cloud (recommended, free)
1. Create a **public** GitHub repository and push this project:
   ```bash
   git remote add origin https://github.com/boudy2005/DM_project.git
   git push -u origin main
   ```
2. Open <https://share.streamlit.io>, sign in with GitHub, then **Create app → Deploy a public app from GitHub**.
3. Repository `boudy2005/DM_project`, branch `main`, main file path **`streamlit_app.py`**.
4. **Advanced settings → Python version: 3.12.** The pinned versions in `requirements.txt` must match the ones used
   for training, because scikit-learn pipelines are pickled.
5. *(Optional)* **Advanced settings → Secrets**:
   ```toml
   ANTHROPIC_API_KEY = "sk-ant-..."
   ```
   Without it, the assistant uses its grounded (deterministic) engine, which needs no key.
6. Click **Deploy**. The first build takes a few minutes.
7. Paste the public URL into `README.md` and `docs/project_info.json`, then run
   `python scripts/build_report.py && python scripts/build_slides.py` and push again.

### Before the discussion
* Open the app 10-15 minutes early: free Streamlit apps sleep after inactivity and need about 30 s to wake up.
* Run the *AI assistant → Verify answers* tab once, so the result is on screen during the demo.

## Troubleshooting
| Symptom | Fix |
|---|---|
| `Missing trained artifacts` | `models/`, `artifacts/` and `data/processed/` must be committed (they are small); or run `python -m studentrisk.train` |
| `InconsistentVersionWarning` or unpickling error | the cloud Python/scikit-learn differs from training: choose Python 3.12 and keep `requirements.txt` pins, or retrain with the cloud versions |
| Assistant says "AI service unavailable" | invalid or absent API key: check Secrets; the grounded engine still answers |
| Upload rejected | the file must be CSV (`;` or `,`) and under 5 MB; required columns are listed in the page's *File format* panel |

## Running with Docker (optional alternative)
```bash
docker run -p 8501:8501 -v "$PWD":/app -w /app python:3.12-slim \
  sh -c "pip install -r requirements.txt && streamlit run streamlit_app.py --server.address 0.0.0.0"
```
