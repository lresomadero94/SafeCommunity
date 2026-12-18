# SafeCommunity — Capstone 1 prototype
Lawrence C. Resomadero | BSIS | Agusan del Sur State University

## Deployment
Extract this ZIP, upload its contents including data/ to the root of your GitHub repository (e.g. safecommunity), then go to https://share.streamlit.io/ and create an app from that repository. Select branch main and main file app.py. Deploy; use the live URL assigned by Streamlit.
Local run: Python 3.11 or 3.12; pip install -r requirements.txt; streamlit run app.py.
Official deployment guide: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy

## Data and analysis
The included 1,500 incidents and 432 area-month summaries are entirely synthetic. The twelve AREA codes are fictional. See data/README.txt. K-Means analyzes standardized counts for six categories, not people. Candidate k values 2–6 are evaluated using silhouette, Davies–Bouldin, inertia and seed stability ARI; metrics apply to filtered observations. No real crime risk predictions. Synthetic aggregate CSV uploads only. Public dashboard intentionally omits exact locations, personal identifiers, patrol plans and individual enforcement recommendations. Authorized real data require a separate restricted environment, appropriate privacy review, coverage validation and stakeholder evaluation.
