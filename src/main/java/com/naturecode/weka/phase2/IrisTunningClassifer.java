package com.naturecode.weka.phase2;

import weka.classifiers.Classifier;
import weka.classifiers.bayes.NaiveBayes;
import weka.classifiers.evaluation.Evaluation;
import weka.classifiers.trees.J48;
import weka.classifiers.trees.RandomForest;
import weka.core.Debug.Random;
import weka.core.Instances;
import weka.core.Utils;
import weka.core.converters.ConverterUtils.DataSource;

public class IrisTunningClassifer {
  public static void main(String[] args) throws Exception {
    // Load dataset
    DataSource source = new DataSource("data/dataset/iris.arff");
    Instances dataset = source.getDataSet();
    dataset.setClassIndex(dataset.numAttributes() - 1);

    // J48 tuned
    J48 j48 = new J48();
    // -C → confidence factor for pruning (default 0.25). Lower = more pruning.
    // -M → minimum number of instances per leaf (default 2).
    j48.setOptions(Utils.splitOptions("-C 0.15 -M 5"));

    // RandomForest tuned
    // RandomForest parameters:
    // -I → number of trees (default 100).
    // -K → number of features considered at each split (default √numAttributes).
    // -depth → maximum depth of each tree (default unlimited).
    RandomForest rf = new RandomForest();
    rf.setOptions(Utils.splitOptions("-I 200 -K 4 -depth 10"));

    // NaiveBayes (no major params)
    NaiveBayes nb = new NaiveBayes();

    Classifier[] classifiers = { j48, rf, nb };
    String[] names = { "J48 (tuned)", "RandomForest (tuned)", "NaiveBayes" };

    // Evaluate
    for (int i = 0; i < classifiers.length; i++) {
      Evaluation eval = new Evaluation(dataset);
      eval.crossValidateModel(classifiers[i], dataset, 10, new Random(1));

      System.out.println("=== " + names[i] + " ===");
      System.out.println(eval.toSummaryString("\nResults (10-fold CV)\n", false));
      System.out.println(eval.toMatrixString("Confusion Matrix\n"));
    }
  }
}
