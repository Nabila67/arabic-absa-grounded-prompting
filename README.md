# Grounding Verification for LLM Prompting in Arabic Aspect-Based Sentiment Analysis: A Morphology-Aware Evaluation

Code, predictions and annotation material for the paper

> Khodeir, N. A. *Grounding Verification for LLM Prompting in Arabic Aspect-Based Sentiment Analysis: A Morphology-Aware Evaluation.* Submitted to *Machine Learning with Applications* (under revision).

Repository: https://github.com/Nabila67/arabic-absa-grounded-prompting

Everything needed to reproduce the tables in the paper is here, except the model weights and the SemEval-2016 data, which are downloaded from their original sources by the notebooks.

## What the study does

- **Task:** explicit-aspect TASD on the SemEval-2016 Arabic Hotels test set (1,227 sentences, 2,372 explicit gold triplets). Gold opinions with a NULL target (232) are excluded from the main evaluation; a NULL-included variant is reported in the paper (Table 6).
- **Models (prompted):** Qwen2.5-7B-Instruct, AceGPT-v2-8B-Chat, Fanar-1-9B-Instruct, at 0, 10 and 50 demonstrations (23 configurations in all).
- **Strategies:**
  - `single_order`: greedy decoding, one field order.
  - `self_consistency`: 5 samples at temperature 0.8 (top-p 0.95); a triplet is kept if it appears in more than 2 of 5 samples.
  - `multi_view_grounded`: all 6 field orderings decoded greedily, the 3 lowest mean-token-entropy outputs are majority-voted, and only triplets whose aspect term passes the CAMeL grounding check are kept.
- **Grounding verifiers:** plain whole-token matching, plain matching with punctuation stripped, and a CAMeL Tools stem-based verifier (calima-msa-r13). Lemma matching is used only as an ablation.
- **Baseline:** fine-tuned AraBERT (`aubmindlab/bert-base-arabertv02`), a two-stage tagger plus category/polarity classifier, 5 seeds.
- **Validation of the verifiers:** a negative control (terms from other sentences and near-miss words) and a human validation of 200 stratified terms by two native speakers.

Random seed 13 is used throughout (self-consistency sampling and bootstrap). Statistics are paired bootstrap over sentences (2,000 resamples) with Bonferroni correction.

## Repository layout

```
notebooks/
  01_full_rerun.ipynb            # generation: 3 models x 3 strategies x 0/10/50 shots, demonstration resampling
  02_scoring.ipynb               # scoring, grounding rates, bootstrap CIs, strategy contrasts, filter ablation,
                                 #   negative control, NULL-included variant, form-type breakdown
  03_finetuned_baseline.ipynb    # AraBERT baseline and the per-configuration comparison
raw_predictions_full/          # <model>_<strategy>_shots<N>.json, one file per configuration (23); stats/ = generation statistics
raw_predictions_demo_resample/ # extra demonstration sets (rep1-rep4; Fanar, 50 shots)
raw_predictions_finetuned/     # AraBERT predictions, one file per seed (arabert_seed<N>.json)
demonstrations/
  fewshot_10_examples.json       # the 10- and 50-shot demonstration sets used in the prompts
  fewshot_50_examples.json
results/                         # CSV outputs of the scoring notebooks (see below)
annotation/
  annotation_guidelines.docx     # guidelines given to the annotators
  annotation_sample_labelled.xlsx# the 200 sampled terms with both annotators' labels and the adjudicated label
  annotation_strata_sizes.csv    # stratum sizes used to weight the results
prompts/
  Appendix_A_prompts.docx        # prompt templates, demonstration format, the six field orderings
```

## Reproducing the results

1. **Generation (GPU).** Open `01_full_rerun.ipynb` in Google Colab on a GPU with at least 22 GB of memory (A100 or H100 recommended; the notebook checks). Run the setup cells, then the smoke test, then `run_model(...)` for each model. Finished configurations are skipped and partial ones resume from the last checkpoint (every 25 sentences). Precision is bf16. Predictions are written to `raw_predictions_full/`.
2. **Scoring (CPU).** Open `02_scoring.ipynb` on a CPU runtime. Cell A installs CAMeL Tools, mounts Drive and loads the test set; cell B scores every configuration it finds. Every table in Section 5 of the paper is produced from the saved per-sentence predictions by this one notebook. The form-type breakdown (Section 5.2) is the last cell.
3. **Baseline.** `03_finetuned_baseline.ipynb` trains AraBERT and writes the per-seed predictions; the comparison with all 23 prompted configurations is `finetuned_vs_prompting.csv`.

Set `DRIVE_DIR` in cell A to the folder that holds the predictions. The notebooks download the SemEval-2016 Arabic Hotels data from the public ABSA-Hotels release (Al-Smadi et al.); the data are not redistributed here.

## Output files (`results/`)

| File | Contents |
|---|---|
| `full_testset_results.csv` | exact-match P/R/F1 with 95% CI, normalized F1, NULL-included recall and F1, four grounding rates, number of non-NULL terms per configuration |
| `grounding_gap_ci.csv` | paired-bootstrap CIs and Bonferroni p-values for the grounding gaps |
| `strategy_contrasts.csv` | self-consistency and multi-view minus single-order, same model and shots |
| `filter_ablation.csv` | CAMeL filter applied after the fact to single-order and self-consistency; multi-view against the filtered baselines |
| `negative_control.csv`, `negative_control_camel_accepts.csv` | false-acceptance test and the reviewed accepts |
| `finetuned_vs_prompting.csv` | AraBERT against each of the 23 prompted configurations |
| `category_polarity_accuracy.csv` | category and polarity accuracy on correctly found terms, per configuration |
| `parse_statistics.csv` | parse and rejection statistics per configuration (see the note below) |
| `finetuned_baseline_results.csv`, `finetuned_baseline_full_scoring.csv` | AraBERT results per seed |
| `form_type_pairs.csv`, `form_type_breakdown.csv` | form types of the terms accepted by CAMeL but rejected by plain whole-token matching |

## Known limitations of the release

- `parse_statistics.csv` counts the generations of the last Colab session of each configuration. Runs that were resumed after a disconnect are marked `covers_full_run = False`, so their parse counts cover only part of the run.
- LLM results are single runs except where stated: Fanar self-consistency at 50 shots was repeated on five demonstration sets and single-order and multi-view at 50 shots on three.
- Fanar-1-9B-Instruct has a 4,096-token context window, so its 50-shot prompts keep only the demonstrations that fit; the number actually used is stored per sentence (`shots_used`).
- The CAMeL verifier is conservative: in the human validation it missed about 3.7% of genuinely grounded terms and had no false accepts in the sample.
- GPU generation is not bit-for-bit reproducible across hardware and library versions; greedy decoding is deterministic on a given setup, sampled strategies use the fixed seed.

## Licence

Code: MIT (see `LICENSE`). Annotations and predictions: CC BY 4.0. The SemEval-2016 data and the model weights keep their own licences; please cite the original sources.

## Citation

```
@article{khodeir2027grounding,
  author  = {Khodeir, Nabila Ahmed},
  title   = {Grounding Verification for LLM Prompting in Arabic Aspect-Based Sentiment Analysis: A Morphology-Aware Evaluation},
  journal = {Machine Learning with Applications},
  year    = {2027},
  note    = {Under revision}
}
```

## Contact

Nabila Ahmed Khodeir, Machine Intelligence and Computational Linguistics Laboratory, Department of Informatics Research, Electronics Research Institute, Cairo, Egypt. nkhodeir@eri.sci.eg. ORCID 0009-0005-8537-2464.
