# EMSCAD source and handling

The original project notebook downloads `dataset.csv` from <https://github.com/Erfaniaa/fake-job-posting-detection>. The local training command uses that source at run time and stores the download in a temporary file; no corpus CSV is checked in. The upstream GitHub repository is marked GPL-3.0. The individual corpus's terms should be checked at source before republication; this project does not assert that the code license automatically licenses the dataset.

Original corpus name: Employment Scam Aegean Corpus (EMSCAD), 17,880 postings, with the `fraudulent` label. The source is historical and the observed class mix is not a current estimate of the prevalence of fraudulent postings.
