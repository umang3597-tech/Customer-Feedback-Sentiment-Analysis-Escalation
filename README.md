# SupportPulse Customer Feedback Intelligence
Independent PDS development build for Umang Shandilya (student ID pending). Distinct from the intent-classification study: it predicts binary feedback sentiment and selects a negative-review screening threshold using validation F2.

Dataset: UCI Sentiment Labelled Sentences (Kotzias et al., 2015), CC BY 4.0. Use the Amazon and Yelp portions (2,000 real review sentences; entertainment portion excluded). Reviews are proxies for customer feedback; not verified customer support ticket outcomes. Read the model card.
Original Umang Node/Ollama project is preserved in legacy/. The new sentiment role uses a trained ML classifier; other roles use explicit workflow logic, not autonomous LLM inference. No real replies are sent.
Start: Windows setup.bat then run.bat. Linux/macOS bash setup.sh then bash run.sh. Open http://127.0.0.1:8502, role manager or analyst, using private credentials in 08_Credentials/.env. Read INSTALL.md.
Before assessment: review, understand and adapt your own code and documents. Confirm this exact dataset with the lecturer. Verify Docker, two OS, public hosting and real screenshots and recording. Do not publish private ZIP or .env.

For the complete documentation, private credentials, evidence and verification requirements, consult the parent folder README, START_HERE and REQUIREMENTS_STATUS. Exact dataset approval, actual public URL, repository URL, Figma and recording URL pending. Python 3.12; exact dependency versions in requirements.txt. Rebuild the benchmark with python -m src.pipeline; tests with pytest -v --cov=app --cov=src. Reference expected metrics: 82.62% independent holdout accuracy/macro F1. Archive in legacy/ is unrelated to new runtime; omit from public deployment.
