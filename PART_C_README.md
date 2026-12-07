# HW7 Part C

Run from the folder containing the program and the supplied data directory:

```bash
python part_c_replay.py
```

No installation is required: the code uses only the Python standard library.
The original `data/paper-games.csv` and `data/states.csv` were copied unchanged
from the supplied starter ZIP. No games are randomly generated in Part C.

Outputs are saved in `outputs/paper-replay/`. The program prints all model
counts/probabilities/rewards, both synchronous sweeps, Monte Carlo returns,
counts and averages, every TD/Q update, final tables and numeric comparisons.
`replay.txt` preserves the complete printed output. `run_info.json` records
the Python version, parameters, input hashes and comparison summary.

`paper_reference.csv` is an independent transcription of the Part B numeric
solution supplied in the chat. It is not an automatic reading of your photos.
Check it against your handwritten original before submission. If the original
differs, keep it visible, enter its number in the reference and document the
correction separately. Do not change the paper reference to hide discrepancies.
Numerical comparison tolerance is 1e-12; full float precision is retained.

## Google Colab

Open HW7_PartC.ipynb and run its cells in order. It clones your public fork,
creates the replay files, runs the reproduction and displays each method in
a separate section. The last cell downloads HW7_PartC_results.zip. Extract
that ZIP on your computer, then upload its files and outputs folder to your
existing GitHub fork. Upload the executed notebook separately as well.
Do not delete or replace the already committed paper folder.

## Submission

Add the text in SUBMISSION_PART_C.md to the Part C section of SUBMISSION.md.
The results explanation is in outputs/paper-replay/explanation.md.
Part D remains to be completed.
