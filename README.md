# MAIT — Medical Artificial Intelligence Toolbox

<p align="center"><img src="assets/MAITlogo-cropped.png" alt="MAIT logo" width="180" /></p>

[![PyPI](https://img.shields.io/pypi/v/mait-pipeline)](https://pypi.org/project/mait-pipeline/)
[![Package downloads per month](https://img.shields.io/pypi/dm/mait-pipeline?label=package%20downloads%2Fmonth)](https://pypistats.org/packages/mait-pipeline)
[![Hugging Face Space](https://img.shields.io/badge/Hugging%20Face-MAIT-ffd21e)](https://huggingface.co/spaces/ramtinzm/MAIT)
[![Run on Kaggle](https://img.shields.io/badge/Kaggle-Full%20notebook-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/code/remyz5/mait-full-notebook-mixed-clinical-data)
[![Google Scholar citations: 3](https://img.shields.io/badge/Google%20Scholar%20citations-3-3986bc)](https://scholar.google.com/scholar?cites=8130668980657492766&hl=en)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

MAIT is an open-source Python toolbox for building, evaluating, and interpreting models on tabular research data. Use it for binary classification, numeric prediction with regression, or time-to-event analysis with censoring. Its classification workflow includes SHAP plots that display continuous measurements and categorical findings together.

## Choose how to start

| What you want to do | Where to start |
| --- | --- |
| Run a short example in the browser | [Quick Kaggle demonstration](https://www.kaggle.com/code/remyz5/mait-explainable-ai-with-mixed-clinical-data) |
| Run classification, regression, or survival analysis on your own data | [Local Streamlit app](LOCAL_APP.md) |
| Configure an analysis or open a saved results archive online | [Hosted configuration app](https://maitconfig.streamlit.app/) |
| Work through the four tutorials on breast cancer, dementia, azithromycin, and ciprofloxacin | [MAIT book](https://persimune.github.io/MAIT/intro.html) · [Tutorial notebooks](Tutorials/) |
| Explore the original, editable analysis cells | [Full Kaggle notebook](https://www.kaggle.com/code/remyz5/mait-full-notebook-mixed-clinical-data) |
| See how mixed clinical predictors appear in a SHAP plot | [Worked example with the UCI Cleveland heart disease dataset](examples/cleveland-heart-disease.md) |

## Run your first analysis

### 1. Create a separate Python environment

With Python 3.11 installed, open a terminal and run:

```bash
python3.11 -m venv .venv-mait
```

Activate it on macOS or Linux:

```bash
source .venv-mait/bin/activate
```

On Windows PowerShell, use `.venv-mait\Scripts\Activate.ps1` instead. This activation command is provided for convenience; the complete Windows workflow has not yet been tested.

### 2. Install MAIT and its analysis dependencies

```bash
python -m pip install "mait-pipeline[analysis]==0.1.0a4"
```

The base `mait-pipeline` install provides the export tools. The `[analysis]` extra installs the analysis dependencies, including **CatBoost** and **Feyn** (used by QLattice). The local Streamlit setup installs this extra too.

For an exported script that uses **LightGBM**, install both extras in the environment where you will run it:

```bash
python -m pip install "mait-pipeline[analysis,lightgbm]==0.1.0a4"
```

In Streamlit, CatBoost can run directly through the local app. LightGBM and QLattice are available through script export. The hosted app prepares scripts and displays saved results.

### 3. Run the bundled demo

```bash
mait demo ./my-mait-demo
```

Choose a folder that does not already exist. MAIT copies the example dataset and configured script there, runs the analysis locally, and saves outputs in `my-mait-demo/results/`.

### 4. Inspect the results

A successful validated demo produced 35 files, including:

- `pipeline_report.txt`: runtime and environment information.
- `summary_table_devset.xlsx` and `summary_table_testset.xlsx`: evaluation summaries.
- `selected_model.pkl`: the saved selected model.
- `.tif` figures: model evaluation and feature explanations.

The small bundled dataset demonstrates software operation. Its performance results do not establish clinical usefulness. See the [manual](MANUAL.md) to interpret the outputs.

## Use your own data

**Check and document your dataset first:** [DAIMS—Datasheets for AI and Medical Datasets](https://github.com/PERSIMUNE/DAIMS) provides a checklist, automated data checks, and templates for dataset documentation and data dictionaries. It can help identify preparation issues before analysis with MAIT. DAIMS is optional; passing its checks does not establish that a dataset or study design is suitable for a particular analysis.

The packaged command currently runs the bundled demo. For your own dataset, use the [Streamlit configuration interface](https://maitconfig.streamlit.app/) and [configuration walkthrough](QUICK_START_DEMO.md), or adapt the [tutorial notebooks](Tutorials/).

The public app prepares scripts and displays saved results. The [local app](LOCAL_APP.md) can also run classification, regression, and survival analyses in your Python 3.11 analysis environment. Survival, regression, other model combinations, and historical numerical equivalence are not validated by the package demo.

To export the demo without executing it:

```bash
mait export-demo ./my-mait-export
```

Python users can also call `from mait import export_demo` and `export_demo("./my-mait-export")`. This is an export API, not yet a modular model-fitting API.

## Documentation and troubleshooting

| Need | Where to go |
| --- | --- |
| Understand methods and outputs | [Manual](MANUAL.md) |
| Configure an analysis | [Configuration walkthrough](QUICK_START_DEMO.md) |
| Inspect detailed workflow diagrams or legacy Docker/notebook setup | [Advanced usage](ADVANCED_USAGE.md) |
| Read published applications | [Research using MAIT](RESEARCH_USING_MAIT.md) |
| Read the online documentation | [Documentation site](https://persimune.github.io/MAIT/) |
| Report a problem | [GitHub issues](https://github.com/PERSIMUNE/MAIT/issues) |

If `mait` is not found, activate the environment where you installed it. If analysis dependencies are missing, check that you installed the `[analysis]` extra. If the destination already exists, choose a new folder; the demo does not overwrite it.

The local app runs analyses on your computer. When opening a public GitHub issue, share your operating system, Python and MAIT versions, and a redacted error message. Use synthetic or public data for any example you attach.

## Research using MAIT

**[Cited by 3 papers on Google Scholar](https://scholar.google.com/scholar?cites=8130668980657492766&hl=en)** · As of 3 November 2026.

| Research area | Publication |
| --- | --- |
| Gut microbiome and chronic lymphocytic leukemia | [Microbiology Spectrum](https://doi.org/10.1128/spectrum.00944-25) |
| Testicular cancer relapse prediction | [Andrology](https://doi.org/10.1111/andr.70195) |
| Severe COVID-19 risk factors | [JAMIA Open](https://doi.org/10.1093/jamiaopen/ooag079) |

[Explore these applications](RESEARCH_USING_MAIT.md) · [Papers citing MAIT](https://scholar.google.com/scholar?cites=8130668980657492766&hl=en)

Used MAIT in your research? [Share your work](https://github.com/PERSIMUNE/MAIT/issues/new) to be featured here.

## Cite MAIT

Zargari Marandi R, Frahm AS, Lundgren J, Murray DD, Milojevic M. *Medical artificial intelligence toolbox (MAIT): an explainable machine learning framework for binary classification, survival modelling, and regression analyses.* 2025. [doi:10.48550/arXiv.2501.04547](https://doi.org/10.48550/arXiv.2501.04547).

Developed by Ramtin Zargari Marandi.

## License, third-party components, and intended use


MAIT's own source code is distributed under the MIT License; see [LICENSE](https://github.com/PERSIMUNE/MAIT/blob/main/LICENSE) for its terms, warranty disclaimer, and limitation of liability.

Third-party libraries, datasets, and other components retain their respective licenses and notices. MAIT's MIT License does not relicense those components or override their conditions. Some dependencies impose additional requirements or restrictions, including restrictions on commercial use or redistribution. See [THIRD_PARTY_NOTICES.md](https://github.com/PERSIMUNE/MAIT/blob/main/THIRD_PARTY_NOTICES.md) and the applicable component's license. This notice does not establish that every combination or use is license-compatible.

MAIT is intended for research and methodological exploration. It has not been validated for clinical decision-making, diagnosis, or treatment. Example results and successful software execution do not establish clinical safety, effectiveness, or suitability for a particular purpose.

Users should independently assess data quality, study design, model assumptions, validation, and applicable legal and ethical requirements before relying on results. No commitment to ongoing maintenance or support is made unless separately agreed in writing.


## Example results

![Animated examples of MAIT analysis results](MAIT_results_examples.gif)
