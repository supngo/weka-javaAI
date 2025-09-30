package com.naturecode.weka.phase2;

import weka.attributeSelection.AttributeSelection;
import weka.attributeSelection.InfoGainAttributeEval;
import weka.attributeSelection.Ranker;
import weka.classifiers.Evaluation;
import weka.classifiers.meta.CVParameterSelection;
import weka.classifiers.trees.J48;
import weka.classifiers.trees.RandomForest;
import weka.core.Debug.Random;
import weka.core.Instances;
import weka.core.Utils;
import weka.core.converters.ConverterUtils.DataSource;
import weka.filters.Filter;
import weka.filters.supervised.instance.Resample;
import weka.filters.unsupervised.attribute.Normalize;
import weka.filters.unsupervised.attribute.ReplaceMissingValues;


// Preprocessing (missing values + normalization/standardization)
// Feature selection (InfoGain + BestFirst)
// Aggressive RandomForest and J48 tuning
// Optional resampling to handle class imbalance
// Evaluation with stratified 10-fold cross-validation

// Rule of Thumb
// Always check class balance → resample only if imbalance exists.
// Always evaluate model complexity → tune parameters if underfitting is likely.
// Use feature selection / preprocessing first → tuning is more effective afterward.

// If you want, I can make a checklist function in Java that looks at a dataset and gives hints like:
// “Class imbalance detected → consider resampling”
// “Small dataset → consider hyperparameter tuning”
// “High feature correlation → consider feature selection”

// Resampling / Class Imbalance
// When it helps:
// Dataset has imbalanced classes (some classes are much smaller than others).
// Example: Glass dataset, fraud detection, medical datasets.

// Aggressive hyperparameter tuning
// When it helps:
// Dataset is small, so default parameters might underfit.
// Dataset is complex / high-dimensional, so tuning can capture subtle patterns.
// How to tell if tuning is needed without trying blindly:
// Check training vs validation performance:
// If training accuracy is low, the model might be underfitting → consider deeper trees, more trees, smaller pruning.
// If training accuracy is high but validation accuracy is low → overfitting → maybe regularization or pruning needed instead.
// Check feature importance:
// If only a few features dominate, a simple model may suffice; tuning might give minimal gains.
// Algorithm sensitivity:
// Tree-based models (RandomForest, J48) are less sensitive to feature scaling, but parameters like depth, number of trees, min leaf size still matter.
// Distance-based models (k-NN, SVM) are very sensitive to feature scaling and hyperparameters.

public class Phase2Agressive {
  public static void main(String[] args) throws Exception {
    // 1 Load dataset
    DataSource source = new DataSource("data/dataset/glass.arff");
    Instances dataset = source.getDataSet();
    dataset.setClassIndex(dataset.numAttributes() - 1);

    // 2 Optional: Resample to handle class imbalance
    Resample resample = new Resample();
    resample.setBiasToUniformClass(1.0); // make classes uniform
    resample.setInputFormat(dataset);
    Instances balancedData = Filter.useFilter(dataset, resample);

    // 3 Preprocessing: replace missing values + normalize
    ReplaceMissingValues replaceMissing = new ReplaceMissingValues();
    replaceMissing.setInputFormat(balancedData);
    Instances cleanData = Filter.useFilter(balancedData, replaceMissing);

    Normalize normalize = new Normalize();
    normalize.setInputFormat(cleanData);
    Instances preprocessedData = Filter.useFilter(cleanData, normalize);

    // 4 Feature selection: InfoGain + BestFirst
    AttributeSelection selector = new AttributeSelection();
    selector.setEvaluator(new InfoGainAttributeEval());
    // selector.setSearch(new BestFirst());
    selector.setSearch(new Ranker());
    selector.SelectAttributes(preprocessedData);

    System.out.println("=== Feature Selection Results ===");
    System.out.println(selector.toResultsString());

    Instances selectedData = selector.reduceDimensionality(preprocessedData);

    // 5 Aggressive J48 tuning
    CVParameterSelection psJ48 = new CVParameterSelection();
    psJ48.setClassifier(new J48());
    psJ48.addCVParameter("C 0.05 0.25 5"); // smaller C for deeper trees
    psJ48.addCVParameter("M 2 5 4"); // smaller min leaf
    psJ48.buildClassifier(selectedData);

    String[] bestJ48Options = psJ48.getBestClassifierOptions();
    J48 tunedJ48 = new J48();
    tunedJ48.setOptions(bestJ48Options);
    tunedJ48.buildClassifier(selectedData);

    // 6 Aggressive RandomForest tuning
    CVParameterSelection psRF = new CVParameterSelection();
    psRF.setClassifier(new RandomForest());
    psRF.addCVParameter("I 200 500 4"); // more trees
    psRF.addCVParameter("K 2 6 5"); // features per split
    psRF.addCVParameter("depth 0 30 6"); // allow deeper trees
    psRF.buildClassifier(selectedData);

    String[] bestRFOptions = psRF.getBestClassifierOptions();
    RandomForest tunedRF = new RandomForest();
    tunedRF.setOptions(bestRFOptions);
    tunedRF.buildClassifier(selectedData);

    // 7 Evaluation with stratified 10-fold CV
    Evaluation evalJ48 = new Evaluation(selectedData);
    evalJ48.crossValidateModel(tunedJ48, selectedData, 10, new Random(1));

    Evaluation evalRF = new Evaluation(selectedData);
    evalRF.crossValidateModel(tunedRF, selectedData, 10, new Random(1));

    // 8️ Print results
    System.out.println("\n=== Tuned J48 ===");
    System.out.println("Best options: " + Utils.joinOptions(bestJ48Options));
    System.out.println(evalJ48.toSummaryString("\nResults (10-fold CV):\n", false));
    System.out.println(evalJ48.toMatrixString("Confusion Matrix:\n"));

    System.out.println("\n=== Tuned RandomForest ===");
    System.out.println("Best options: " + Utils.joinOptions(bestRFOptions));
    System.out.println(evalRF.toSummaryString("\nResults (10-fold CV):\n", false));
    System.out.println(evalRF.toMatrixString("Confusion Matrix:\n"));
  }
}
