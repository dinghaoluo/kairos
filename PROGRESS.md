# Progress 

## 20260605 
- properly started the coding side of the project; created the main scripts handling queries:
    - `config.py` contains the choices of papers, topics etc.
    - `api.py` is a wrapper for the API calls to OpenAlex 
    - `work.py` normalises returned work record (e.g. papers) into simple rows
    - `topics.py` is boundary checks after flattening returned topics from OpenAlex
- some chore scripts...
    - `.env` contains the API key 
    - `.gitignore` of course 
    - `pyproject.toml` for dependencies and packaging
- two test scripts that have been run successfully 
    - `test_api.py` tests the API wrapper and returned data correctly 
    - `test_topics.py`
- OpenAlex topic search seems to be quite noisy. For example, 'neural networks' gives a central topic but the related phrases produce application-heavy results that do not pertain that much to the pillar papers... We therefore need to do some landmark checking tomorrow to make sure that the main works are within bounds

## 20260608
- deciding what is meant by the 'neural-network field' has been harder than I had expected because OpenAlex topics are not following clean historical definitions of the field:
    - landmark lookup was a big problem, as loose title/year searches for things like 'AlexNet' could return low-citation record classified under really niche subfields... (e.g. brain-tumour work). Therefore we decided to curated all the 'pinned' landmark papers instead of relying purely on research results
    - also had to make a decision on category granularity. The topic `T10320` works well for Rosenblatt and backpropagation, but was too narrow for later neural-network history (AlexNet 2012 did not fall in `T10320`) and therefore we needed a union list of the main topics around neural networks, advanced neural-network applications, ML classification/algorithms, GANs etc.
- code-wise:
    - now we have a boundary-checking script (`diagnostic_check_boundary.py`). This script searches candidate topics, checks pinned landmark papers, runs negative-control searches, compares yearly counts, and prints a small top-cited sample so we can see what the boundary actually outputs
    - the helper scripts are also improved: `api.py` can now read OpenAlex grouped-count responses (see above); `work.py` keeps the topic/subfield/field hierarchy and citation count for each returned work; `search_works()` handles the actual OpenAlex lookup while `search_work()` just returns the first match for specific searches; and `topics.py` can count a topic/subfield/field boundary by year, including a union of topics (see above)
- we should still refrain from a full data pull. Maybe build with a layered approach? Like a core neural-network layer, an adjacent-ML layer, and a wider CS/science background layer on top of each other, and then we can fetch a small sample from each layer and ask whether the layers behave differently over time

## 20260609-20260610
- started the actual data incremental pull and finished the core-nn and adjacent-ml pulls
- we shoudl keep the OA returns as JSON pages since the returns contain nested topic hierarchies, source metadata, authorships, institutions, referenced works, yearly citation histories, and sometimes abstract indexes; we can always flatten them into parquet or csv later 
- the data layout is now: 
    - `data`
        - `raw`
            - `works`
                - `core_nn`
                - `adjacent_ml`
            - `abstracts`
                - `core_nn`
                - `adjacent_ml`
            - `counts`
                - `core_nn`
                - `adjacent_ml`
                - `broad_cs`
                - `ai_cv_background`
                - `logic_math_background`
- changed the boundary from one large topic union into layers. `core_nn` and `adjacent_ml` are close enough to pull as work records, because they may enter the first model; however the wider computer-science etc. layers are only yearly counts for now
- revised the time window after checking McCulloch and Pitts. The first model should start in 1933, ten years before the 1943 paper, so that there is some pre-breakthrough lookback
    - we are also pulling the older/prehistoric tail to see what was there but there are some spurious hits in that period; created a curation table for manual labelling of the prehistoric records; should be careful about pulling and trusting older works from OA in the future
- `fetch_boundary.py` pulls the boundary works incrementally into the data layout above and is resumable so that we don't re-pull everything even if budget runs out for the day
    - hit a cursor problem where if a year ends on a full page, OA may still provide another cursor, and the next request can then return an empty final page. The first version of the script saved only real pages, so it could not always know whether the previous page was genuinely exhausted. Now there is a `mark_page_exhausted()` step that checks the empty cursor and marks the previous page as exhausted
- added `fetch_abstracts.py` as a separate backfill: OA actually returns the abstract in inverted indices which can be reconstructed later so we are storing the same inverted index arrays for now
- added `inventory_works.py` which outputs to `data/processed/inventory_works.csv`
- we can start building the first zeitgeist vector from here

## 20260611
- started building the first zeitgeist vector
- the script writes into `data/processed/prelim_model/` as just a preliminary model 
- We should not use lifetime `cited_by_count` as a feature. That would leak future reception into earlier years. Any attention/concentration feature has to be based on what was visible at the time, e.g. references made by papers in year Y to earlier in-layer papers, or a later properly frozen citation window
- added `data/curation/external_signal_windows.csv`. For now this is just a small set of availability flags, e.g. MNIST and CUDA availability etc.. Problem is that a crude flag can easily become just another way of saying 'later year', so the model later needs a year baseline and blockwise comparison
- added lagged and rolling columns to the vector. The present-year columns are useful for plotting, but the model mostly uses shifted columns (`lag1` and `prior3_mean`) because a 2012 prediction should not be allowed to look at 2012 itself unless we define the prediction task that way

## 20260616
- started the label side. We have `data/curation/landmark_years.csv` from the pinned landmark papers, and `scripts/build_labels.py` turns that into `data/processed/prelim_model/field_year_labels.csv`, one row per vector year
- this immediately exposed the small-n problem: there are only ten positive anchor years between 1933 and 2025. So we added a 3-year lead-up label too, so the first predictive question can be 'is a curated landmark coming soon?' rather than 'is this exact year famous?'
- ***lifetime citation counts should not enter the feature vector, because that would leak future reception into earlier years; however they can still help define retrospective outcome labels later, as long as the model inputs stay lagged/frozen. The next label expansion should therefore be metric-derived candidate works from the saved OA records, probably field-year-normalised reception tails plus manual inspection
- ran the first curated-label model in `scripts/train_curated_model.py`: null baseline versus a balanced logistic regression, temporal one-year-ahead scoring, and only lagged/prior-window features. 
- also excluded exact curated landmark years from the default evaluation because the question is whether something is coming soon, not whether the year itself is already the event
- first result: on the 3-year lead-up target, the logistic model is much better than the null at ranking likely years, but the probability calibration is not good. The vector seems to carry some signal, but the model is overconfident; proabbly need metric-derived candidate labels and explicit post-event exclusion windows

## 20260617
- thought again about lifetime citation counts. They of course cannot enter the feature vector, but they are also awkward even on the label side because recent papers simply have had less time to be cited... So now we rank papers only against papers from the same publication year, leave the recent tail unlabelled
- started the manual review of metric candidates with live checks. For the 1933-1960 tranche I only kept McCulloch's nervous-net, von Neumann's reliability paper, and Rosenblatt's perceptron
- extended the review across the full metric-candidate file in `data/curation/metric_label_candidate_review.csv`. The first pass was too conservative in a slightly stupid way: it caught the obvious curated-style landmarks but missed the classic method papers, e.g. Kohonen's SOM, universal approximation etc. I had to go back through the high-citation ignored rows and manually fix those false negatives
- added `scripts/build_reviewed_labels.py`, which joins the curated anchors with the reviewed metric keeps, removes duplicated OpenAlex IDs, and writes `data/processed/prelim_model/field_year_reviewed_labels.csv`
- the review still misses known history because of the field boundary. McCulloch/Pitts, Hopfield, LeCun et al., Hinton et al.'s DBN paper, word2vec, and `Attention Is All You Need` are not recovered cleanly by the current metric pass. The final label layer should therefore continue to combine curated anchors with metric candidates
- trained the corrected reviewed-label preliminary model in `scripts/train_reviewed_model.py`. The target is still 'a reviewed breakthrough appears in the next three years', exact reviewed years are excluded by default, and the inputs are still the same eight lagged/prior-window vector columns. After the observed-tail fix, average precision is about 0.83; expanding historical prevalence reaches about 0.75
- added `scripts/audit_reviewed_model.py` to test period structure directly. In the first linear-year comparison, the full vector reaches AP `0.825` against `0.807` for year, while year has the better Brier score (`0.222` against `0.238`)
- tried to hit the temporal confound more directly. The audit now has a `year_plus_full_vector` model, plus detrended field-state and detrended full-vector models where the year trend is fitted only on past training years for each test year. In the main gap-year evaluation, year-only gets AP around 0.81, full vector around 0.83, year-plus-full around 0.83, and detrended full vector around 0.83. The difference from linear year is only about `0.02` AP
- also added a stricter post-event cooldown check: exact reviewed years are excluded, and test years within three years after a reviewed event are excluded too. This leaves eleven years with eight positives. The full vector reaches roughly `0.94` AP, but the later spline-year audit reaches the same value; this small check does not separate field state from historical time

## 20260726-27
- back from a long break and had to start looking at the code from a month ago and found some problems... the audit baseline was named incorrectly. `DummyClassifier(strategy='prior')` had been refitted on every expanding training window, so its changing score encoded historical time and could not be called a constant null. It is now `expanding_historical_prevalence`; the separate no-information reference is the observed outcome prevalence, `16 / 26 = 0.615`
- added more credible temporal comparators: spline-transformed year, the recent ten-year event rate, years since the previous reviewed event, and publication volume combined with spline year. Spline year alone reaches AP `0.866` and Brier `0.198`; the full vector reaches `0.825` and `0.238`; spline year plus the full vector reaches `0.869` and `0.205`. The `+0.004` AP does not support a claim that the present vector predicts beyond flexible historical time
- publication volume plus spline year is marginally highest at AP `0.871` and Brier `0.195`. CUDA and ImageNet are zero in every primary scored year, so the eight named vector columns reduce to six varying features in this evaluation. The full vector and the version without external flags are therefore identical
- tested the training-set choice by excluding exact reviewed event years from each expanding training window as well. Spline year falls to AP `0.803`, the full vector falls to `0.646`, and spline year plus the vector reaches `0.772`
- the three-year target creates overlapping labels, so adjacent rows share future years and the effective sample size is below 26. Sixteen of the 26 primary rows are positive; the present field-year problem is not a rare-event classifier, even if breakthrough papers will be rare in an eventual paper-level corpus
- added a paired stationary-block bootstrap for the increment over spline year, with 2,000 replicates and an expected three-year block; `0.004` AP with a 95% interval from `-0.044` and to `0.064`

## 20260728
- I think the problem is that even though the validation is temporally safe in terms of leakage... I am not sure 'leakage' is quite the right word but publication volume, topic entropy, new-author share etc. are all knowable at prediction time, while also encoding historical era so strongly that the vector can almost reconstruct year. Especially the volume: the volume basically tracks breakthrough precisely, where the splined year spines can learn it exactly
- the metric pass reviews the top 1% of each publication-year cohort, so an early cohort of 28 papers gives one candidate while the 2020 cohort of 19,355 papers gives 194. Turning the retained papers into 'did at least one breakthrough occur this year?' means that a larger field gets many more chances to become positive even if the per-paper breakthrough rate has not changed
- the metric-reviewed papers now supply 41 of the 42 event years. Exact event prevalence is about `0.10` in 1960-1979, `0.95` in 1980-1999, and `0.78` in 2000-2017; looks like the expanding candidate pool and a very broad definition of an important paper
- the three-year lead-up target spreads each event backwards across three rows, then the long runs of metric events make almost whole eras positive. After exact event years are excluded, there is no negative primary test year after 1976. A spline can rank this target well by learning the broad historical periods without learning anything specific about field 'ripeness'
- exact event years are also removed from testing using information which would not be known at the start of that year, even though the features stop at `t-1`. This conditions the evaluation on the later event status and removes almost all of the recent years where CUDA and ImageNet would vary
- some collinearity issues as well... Five of the six usable features have an absolute correlation with year between about `0.89` and `0.97` on the primary rows. Raw publication counts grow, entropy grows with the number and coverage of topic tags, internal-reference share grows with the collected citation network, and new-author share falls as the cumulative author pool fills up. The current vector is mostly several versions of a clock therefore...
- added `scripts/inspect_reviewed_labels.py` and manually typed all 198 metric keeps by role and episode with their labels recorded. The binary outcome currently treats all five kinds of events as the same type, so it is closer to 'important NN paper this year' than a clean paradigm-shift label
- also needed to correct the false impression of independent historical cases. Hundreds of papers belong to the 2006-2020 deep-learning expansion and some to the 1985-2000 connectionist expansion
- wrote `data/processed/prelim_model/reviewed_label_diagnostic.png`. The candidate count sits almost exactly on the annual top-1% line (`r = 1.000`)