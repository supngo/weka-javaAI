package com.naturecode.weka.phase2;

import weka.attributeSelection.AttributeSelection;
import weka.attributeSelection.InfoGainAttributeEval;
import weka.attributeSelection.Ranker;
import weka.classifiers.evaluation.Evaluation;
import weka.classifiers.meta.CVParameterSelection;
import weka.classifiers.trees.J48;
import weka.classifiers.trees.RandomForest;
import weka.core.Debug.Random;
import weka.core.Instances;
import weka.core.Utils;
import weka.core.converters.ConverterUtils.DataSource;
import weka.filters.Filter;
import weka.filters.unsupervised.attribute.Normalize;
import weka.filters.unsupervised.attribute.ReplaceMissingValues;

public class Phase2Complete {
  public static void main(String[] args) throws Exception {
    // 1 Load dataset
    DataSource source = new DataSource("data/dataset/glass.arff");
    Instances dataset = source.getDataSet();
    dataset.setClassIndex(dataset.numAttributes() - 1);

    // 2 Preprocessing: replace missing + normalize
    ReplaceMissingValues replaceMissing = new ReplaceMissingValues();
    replaceMissing.setInputFormat(dataset);
    Instances cleanData = Filter.useFilter(dataset, replaceMissing);

    Normalize normalize = new Normalize();
    normalize.setInputFormat(cleanData);
    Instances preprocessedData = Filter.useFilter(cleanData, normalize);

    // 3 Feature selection: InfoGain + Ranker
    AttributeSelection selector = new AttributeSelection();
    selector.setEvaluator(new InfoGainAttributeEval());
    selector.setSearch(new Ranker());
    selector.SelectAttributes(preprocessedData);

    System.out.println("=== Feature Selection Results ===");
    System.out.println(selector.toResultsString());

    // Reduce dataset to selected features
    Instances selectedData = selector.reduceDimensionality(preprocessedData);

    // 4 Auto-tuning J48
    CVParameterSelection psJ48 = new CVParameterSelection();
    psJ48.setClassifier(new J48());
    psJ48.addCVParameter("C 0.05 0.5 10"); // confidence factor
    psJ48.addCVParameter("M 2 10 5"); // min leaf size
    psJ48.buildClassifier(selectedData);

    String[] bestJ48Options = psJ48.getBestClassifierOptions();
    J48 tunedJ48 = new J48();
    tunedJ48.setOptions(bestJ48Options);
    tunedJ48.buildClassifier(selectedData);

    // 5 Auto-tuning RandomForest
    CVParameterSelection psRF = new CVParameterSelection();
    psRF.setClassifier(new RandomForest());
    psRF.addCVParameter("I 50 200 4"); // number of trees
    psRF.addCVParameter("K 0 4 5"); // features per split
    psRF.addCVParameter("depth 0 20 5"); // max depth
    psRF.buildClassifier(selectedData);

    String[] bestRFOptions = psRF.getBestClassifierOptions();
    RandomForest tunedRF = new RandomForest();
    tunedRF.setOptions(bestRFOptions);
    tunedRF.buildClassifier(selectedData);

    // 6 Evaluation using 10-fold CV
    Evaluation evalJ48 = new Evaluation(selectedData);
    evalJ48.crossValidateModel(tunedJ48, selectedData, 10, new Random(1));

    Evaluation evalRF = new Evaluation(selectedData);
    evalRF.crossValidateModel(tunedRF, selectedData, 10, new Random(1));

    // 7 Print results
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
