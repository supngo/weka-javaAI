package com.naturecode.weka.phase2;

import weka.classifiers.evaluation.Evaluation;
import weka.classifiers.meta.CVParameterSelection;
import weka.classifiers.trees.RandomForest;
import weka.core.Debug.Random;
import weka.core.Instances;
import weka.core.Utils;
import weka.core.converters.ConverterUtils.DataSource;

// I → number of trees (default 100).
// K → number of features considered at each split (default √#attributes).
// depth → maximum depth of each tree (default unlimited, i.e. 0).
public class IrisAutoTunningForest {
  public static void main(String[] args) throws Exception {
    // Load dataset
    DataSource source = new DataSource("data/dataset/iris.arff");
    Instances dataset = source.getDataSet();
    dataset.setClassIndex(dataset.numAttributes() - 1);

    // Auto-tuning setup
    CVParameterSelection ps = new CVParameterSelection();
    ps.setClassifier(new RandomForest());

    // Tune number of trees (-I)
    ps.addCVParameter("I 50 200 4"); // try 50, 100, 150, 200

    // Tune number of features (-K)
    ps.addCVParameter("K 0 4 5"); // try 0,1,2,3,4 (0 = auto)

    // Tune maximum depth (-depth)
    ps.addCVParameter("depth 0 20 5"); // try 0,5,10,15,20 (0 = unlimited)

    // Perform parameter search
    ps.buildClassifier(dataset);

    // Get best options
    String[] bestOptions = ps.getBestClassifierOptions();
    System.out.println("Best options: " + Utils.joinOptions(bestOptions));

    // Train final RandomForest with best options
    RandomForest tunedRF = new RandomForest();
    tunedRF.setOptions(bestOptions);
    tunedRF.buildClassifier(dataset);

    // Evaluate with 10-fold CV
    Evaluation eval = new Evaluation(dataset);
    eval.crossValidateModel(tunedRF, dataset, 10, new Random(1));

    // Print results
    System.out.println(eval.toSummaryString("\nResults (10-fold CV):\n", false));
    System.out.println(eval.toMatrixString("=== Confusion Matrix ===\n"));
  }
}
