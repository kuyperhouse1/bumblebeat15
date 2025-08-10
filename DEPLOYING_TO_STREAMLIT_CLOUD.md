# Deploying to Streamlit Cloud (Wellness Build)

## Prereqs
- A GitHub repository containing your Streamlit app file (e.g., `bumblebeat_streamlit_app_v2_3_3.py`), `requirements.txt`, and these docs.
- No secrets are required.

## Steps
1) Push this repository to GitHub.
2) Go to https://share.streamlit.io/ and create a new app.
3) Select this repo/branch, set **App file** to your script (e.g., `bumblebeat_streamlit_app_v2_3_3.py`).
4) Click **Deploy**.

## Verify after deploy
- Title shows: “Bumblebeat — Heart‑Sound Journal (Wellness)”.  
- Results use: **Consistent / Slightly changed / Changed** with explanatory subtext.  
- Footer shows the wellness disclaimer.  
- (Optional) History & Drift can be toggled in your UI if integrated.

## Troubleshooting
- If the app fails to build: confirm Python version and packages in `requirements.txt`.
- If audio devices or sample rates differ: ensure WAV files are mono 44.1/48 kHz.
