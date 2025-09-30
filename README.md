# weka-javaAI
Machine learing using Weka, an AI library for java

**Phase 1:**
1. Load datasets in Java (.arff / CSV)
2. Train classifiers (J48, NaiveBayes, k-NN)
3. Evaluate models (accuracy, confusion matrix, cross-validation)
4. Basic preprocessing (missing values, normalization/standardization)


**Phase 2:**
1. Handling Missing Values
   - You learned ReplaceMissingValues and confirmed it’s safe even if no missing data exists.

2. Resampling & Balancing
   - You applied resampling for class imbalance (e.g., in Glass dataset).

3. Feature Selection
   - You tried CfsSubsetEval + BestFirst and InfoGainAttributeEval + Ranker.
   - Saw improvement in performance after reducing irrelevant features.

4. Normalization/Standardization:
   - You understand the difference and when to apply them.

5. Baseline Models & Evaluation:
   - You ran J48, RandomForest, etc., and looked at accuracy and confusion matrices.

6. Hyperparameter Tuning: 
   - You successfully ran CVParameterSelection for J48 and RandomForest.
   - You now know how to auto-tune systematically.

**Phase 3:**
1. Model Comparison
   - Evaluated single classifiers (J48, RandomForest, NaiveBayes, IBk, SMO)
   - Evaluated ensembles (Bagging, AdaBoost, Stacking, Voting)

2. Metric Evaluation
   - Accuracy, Weighted Precision/Recall/F1, Macro AUC
   - Results saved to CSV

3. Best Model Selection
   - Automatically picked best model by weighted F1
   - Marked “Best” in CSV

4. Model Persistence
   - Saved best model to .model file
   - Loaded saved model for future predictions

5. Predictions
   - Generated predictions for new data
   - Saved predictions to CSV
   - Optionally included class probabilities for advanced analysis

**Phase 4:**
- Load saved model in a standalone Java app
- Predict on new input data (not just .arff files, but real-world inputs, e.g., user form, API - request)
- Automate batch predictions (periodic CSVs, pipelines)
- (Optional) Expose the model via REST API so other systems can call it
