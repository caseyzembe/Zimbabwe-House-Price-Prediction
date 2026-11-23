# Zimbabwe House Price Estimates

**Short project report — 23 November 2026**

## Summary

This project analyzes advertised residential property prices in Zimbabwe using the collected snapshot in `data/houses.csv`. The cleaned data contains 2,635 unique listing URLs; 2,618 listings have a positive numeric target and were used for modeling. The median asking price is **$198,000**, the mean is **$312,235**, the 90th percentile is **$650,000**, and the maximum is **$7.5 million**. Harare accounts for 1,930 of the 2,646 raw records (73%), so the dataset is geographically concentrated.

All prices are treated as USD for analysis. This is an assumption: the source explicitly labels 749 records as USD, while 1,897 have a blank currency field. No exchange rate was applied. This assumption should be validated before using estimates in financial decisions.

## Data and method

The collection code obtains public listings and local photos, respects `robots.txt`, and enforces a request delay. The cleaning notebook consolidates repeat captures by URL, retains the latest listing record, recovers numeric amounts where possible, and excludes nonpositive or unavailable prices from the model target. It does not remove legitimate high-priced properties. To limit the impact of implausible area values, model inputs cap numeric features using training-set bounds and log-transform area measurements.

The repository includes 2,631 local photo files; each filename prefix matches a `listing_id`, all CSV photo paths resolve, and 2,607 of the 2,618 model-eligible records have a local photo. The modeling notebook compares a Ridge regression using structured features and TF-IDF descriptions with a multimodal neural model using structured features, trainable text embeddings, and 16×16 RGB features from local photos. Data was split by price into 1,779 training, 315 validation, and 524 hold-out test records. Feature scaling, vocabularies, and category encodings were fit using training data. The test set was reserved for final evaluation.

## Hold-out results

| Model | MAE (USD) | RMSE (USD) | R² |
|---|---:|---:|---:|
| Linear Ridge | $124,714 | $244,010 | 0.500 |
| Multimodal | $125,322 | $237,788 | 0.525 |

The multimodal model has a modestly lower RMSE and higher R², while Ridge has a slightly lower MAE. The paired bootstrap difference in MAE (multimodal minus Ridge) is **+$608**, with a 95% interval of **−$4,466 to +$5,897**. Since the interval includes zero, this single test set does not show a reliable MAE advantage for either model. The metrics indicate moderate predictive signal, but errors remain large in dollar terms.

## Residual assessment

Residuals are predicted minus actual asking price. Mean residuals are **−$30,092** for Ridge and **−$15,088** for the multimodal model, indicating modest average underestimation. About 52% of predictions underpredict, and only 16% are within 10% of the listed price.

Errors increase sharply with price. The Spearman correlation between absolute residual and actual price is **0.63** for Ridge and **0.66** for the multimodal model. For the highest-priced test quartile (actual prices $400,000–$2.5 million), both models underpredict on average: mean residuals are **−$167,087** and **−$98,045**, respectively. Quartile MAE is approximately **$311,000–$313,000**. This heteroscedasticity and high-end underestimation make estimates less dependable for luxury properties; RMSE is particularly affected by large misses.

## Limitations and next steps

The evaluation is one seeded, price-stratified hold-out from the same scrape—not repeated cross-validation or an independent time- or location-based test. Listings are asking prices, not verified sale transactions; the sample is concentrated in Harare; many currency fields are blank; and listing descriptions, areas, and photos may be incomplete or noisy. The multimodal model's low-resolution RGB features are an exploratory baseline, not a pretrained or property-specialized vision model. Predictions also do not include uncertainty intervals.

Before deployment, verify the USD assumption and unusual records, collect transaction prices, improve geographic and temporal coverage, and evaluate repeated splits or a later independent sample. The generated metrics, residual tables, largest-error cases, and plots are in `reports/modeling/`.
