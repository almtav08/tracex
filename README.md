# TraceX Experiments

## Prerequisites

Before running this project, you need to set up a Google Cloud project to obtain a project ID:

1. Go to [Google Cloud Console](https://console.cloud.google.com/)
2. Create a new project or select an existing one
3. Enable the necessary APIs (such as Vertex AI, if applicable)
4. Create a service account and download the credentials file
5. Note your **Project ID** - you'll need it to configure the application

## Installation

1. Clone or download this repository
2. Install required dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Configure your Google Cloud credentials:
   - Set the `GOOGLE_CLOUD_PROJECT` environment variable with your project ID
   - Set the `GOOGLE_APPLICATION_CREDENTIALS` environment variable with the path to your credentials JSON file

## Usage

### 1. Quantitative Experiments
To run quantitative experiments, execute one of the `quant_testing_*` scripts, replacing `*` with the model you want to evaluate.

```bash
python quant_testing_caser.py
```

Examples:
- `python quant_testing_caser.py`
- `python quant_testing_grurec.py`
- `python quant_testing_sasrec.py`

### 2. Hyperparameter Effect Analysis
The `taguchi.py` script is used to analyze how the model hyperparameters affect the final metric.

### 3. Qualitative Experiments

Execute `main.py` to run the complete pipeline for qualitative experiments, which includes generating recommendations and evaluating them. Please take into account that we can not share the students interactions data, so a base example is provided in the file: `scenario_generation.py` to test the pipeline.

```bash
python main.py
```
