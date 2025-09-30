package com.naturecode.weka.phase2;

import weka.classifiers.evaluation.Evaluation;
import weka.classifiers.meta.CVParameterSelection;
import weka.classifiers.trees.J48;
import weka.core.Debug.Random;
import weka.core.Instances;
import weka.core.converters.ConverterUtils.DataSource;

// We’ll tell Weka:
// Try -C values between 0.05 and 0.5
// Step by 0.05
// Pick the one with best CV accuracy
public class IrisAutoTuningTree {
  public static void main(String[] args) throws Exception {
    // Load dataset
    DataSource source = new DataSource("data/dataset/iris.arff");
    Instances dataset = source.getDataSet();
    dataset.setClassIndex(dataset.numAttributes() - 1);

    // Setup CVParameterSelection
    CVParameterSelection ps = new CVParameterSelection();
    ps.setClassifier(new J48());

    // Add parameter to tune: -C (confidence factor)
    // Format: "parameter_name lower upper step"
    ps.addCVParameter("C 0.05 0.50 10"); // will try 0.05,0.10,...,0.50
    ps.addCVParameter("M 2 10 5"); // minLeaf from 2 to 10 with 5 steps

    // Run tuning
    ps.buildClassifier(dataset);

    // Print the best options found
    System.out.println("Best options: " + weka.core.Utils.joinOptions(ps.getBestClassifierOptions()));

    // Use best options to build final J48 model
    String[] bestOpts = ps.getBestClassifierOptions();
    J48 tuned = new J48();
    tuned.setOptions(bestOpts);
    tuned.buildClassifier(dataset);

    System.out.println("Tuned tree:\n" + tuned);

    // Evaluate using 10-fold CV
    Evaluation eval = new Evaluation(dataset);
    eval.crossValidateModel(tuned, dataset, 10, new Random(1));

    // Print results
    System.out.println(eval.toSummaryString("\nResults (10-fold CV):\n", false));
    System.out.println(eval.toMatrixString("=== Confusion Matrix ===\n"));
  }
}
