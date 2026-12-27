# AI-Powered Resume Classifier

Suggests a job category for a resume (pasted text, PDF, Word or text file).

## Run on your computer

    pip install -r requirements.txt
    streamlit run app.py

## Publish free on Streamlit Community Cloud

1. Create a repository on github.com.
2. Upload `app.py`, `text_utils.py`, `train.py`, `model.joblib`, `metrics.json`,
   `requirements.txt` and `README.md` to its top level. Do not upload the dataset.
3. Go to share.streamlit.io, sign in with GitHub and click **Create app**.
4. Choose the repository, set the main file to `app.py`, then under
   **Advanced settings** choose Python 3.12 or 3.13 and click **Deploy**.

## Retrain

    python train.py path/to/Resume.csv

Upload the new `model.joblib` and `metrics.json`. Keep the versions in
`requirements.txt` the same as the ones used for training.

## Limits

- Scanned (image-only) files are not read.
- Some categories have only a few training resumes and are often missed.
- The model can reflect bias in its training data. A person should make hiring decisions.
