# Evaluation v1 · validation

{'planned': 539, 'recorded': 539, 'exceptions': 4, 'passed': 441, 'failed': 61, 'blocked': 5, 'skipped': 32}

Route | Strict accuracy | Macro F1 | Risk recall | False support | Coverage
---|---:|---:|---:|---:|---:
llm | 0.784 | 0.781 | 0.947 | 0.000 | 0.946
nli | 0.865 | 0.835 | 0.947 | 0.000 | 0.973
full | 0.811 | 0.830 | 0.947 | 0.000 | 0.919
selective | 0.811 | 0.830 | 0.947 | 0.000 | 0.919
adaptive | 0.919 | 0.895 | 0.947 | 0.000 | 0.973

Route | Correctness agreement | Faithfulness agreement | Relevance agreement | False full
---|---:|---:|---:|---:
llm | 0.906 | 0.839 | 1.000 | 0
nli | 0.906 | 0.935 | 1.000 | 0
full | 0.906 | 0.839 | 1.000 | 0
selective | 0.906 | 0.839 | 1.000 | 0
adaptive | 0.906 | 0.935 | 1.000 | 0

Reference alignment agreement 0.906. The table above uses the prior independent correctness judge.
