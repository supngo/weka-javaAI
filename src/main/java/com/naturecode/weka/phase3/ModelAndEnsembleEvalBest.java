package com.naturecode.weka.phase3;

import weka.classifiers.*;
import weka.classifiers.trees.*;
import weka.classifiers.bayes.*;
import weka.classifiers.lazy.*;
import weka.classifiers.functions.*;
import weka.classifiers.meta.*;
import weka.core.Instances;
import weka.core.SerializationHelper;
import weka.core.converters.ConverterUtils.DataSource;

import java.io.FileWriter;
import java.util.ArrayList;

public class ModelAndEnsembleEvalBest {
  @SuppressWarnings("null")
  public static void main(String[] args) throws Exception {
    DataSource source = new DataSource("data/dataset/glass.arff"); // replace with your dataset
    Instances data = source.getDataSet();
    if (data.classIndex() == -1)
      data.setClassIndex(data.numAttributes() - 1);

    // Base models
    Classifier[] baseModels = {
      new J48(), new RandomForest(), new NaiveBayes(), createIBk(), createSMO()
    };
    String[] baseNames = { "J48", "RandomForest", "NaiveBayes", "IBk", "SMO" };

    // Ensembles
    Classifier[] ensembles = {
        createBagging(new J48(), 25),
        createAdaBoost(new DecisionStump(), 50),
        createStacking(),
        createVoting()
    };
    String[] ensembleNames = { "Bagging(J48)", "AdaBoost(DecisionStump)", "Stacking(J48+RF+NB)", "Voting(J48+RF+NB)" };

    // Store results to find best
    ArrayList<ModelResult> results = new ArrayList<>();

    // Evaluate base models
    for (int i = 0; i < baseModels.length; i++)
      results.add(evaluate(data, baseModels[i], baseNames[i]));

    // Evaluate ensembles
    for (int i = 0; i < ensembles.length; i++)
      results.add(evaluate(data, ensembles[i], ensembleNames[i]));

    // Find best model by weighted F1
    double bestF1 = -1;
    ModelResult bestModelResult = null;
    for (ModelResult r : results)
      if (r.f1 > bestF1){
        bestF1 = r.f1;
        bestModelResult = r;
      }

    // Write CSV
    FileWriter csv = new FileWriter("data/results/glass_model_ensemble_best_results.csv");
    csv.write("Model,Accuracy,WeightedPrecision,WeightedRecall,WeightedF1,MacroAUC,Best\n");
    for (ModelResult r : results) {
      csv.write(String.format("%s,%.2f,%.3f,%.3f,%.3f,%s,%s\n",
          r.name, r.accuracy, r.precision, r.recall, r.f1,
          Double.isNaN(r.macroAuc) ? "N/A" : String.format("%.3f", r.macroAuc),
          (r.f1 == bestF1) ? "Yes" : ""));
    }
    csv.close();
    System.out.println("Results saved to model_ensemble_results_best.csv");

    // ----- Retrain best model on full dataset and save -----
    bestModelResult.classifier.buildClassifier(data);
    SerializationHelper.write("data/models/glass_best_model.model", bestModelResult.classifier);
    System.out.println("Best model saved: glass_best_model.model (" + bestModelResult.name + ")");
  }

  // ---------- Helper Methods ----------
  private static ModelResult evaluate(Instances data, Classifier cls, String name) throws Exception {
    Evaluation eval = new Evaluation(data);
    eval.crossValidateModel(cls, data, 10, new java.util.Random(1));

    double accuracy = eval.pctCorrect();
    double precision = eval.weightedPrecision();
    double recall = eval.weightedRecall();
    double f1 = eval.weightedFMeasure();

    // Macro AUC
    double aucSum = 0;
    int aucCount = 0;
    for (int c = 0; c < data.numClasses(); c++) {
      double auc = eval.areaUnderROC(c);
      if (!Double.isNaN(auc)) {
        aucSum += auc;
        aucCount++;
      }
    }
    double macroAuc = (aucCount > 0) ? aucSum / aucCount : Double.NaN;
    return new ModelResult(name, cls, accuracy, precision, recall, f1, macroAuc);
  }

  private static IBk createIBk() {
    IBk ibk = new IBk(5);
    ibk.setCrossValidate(true);
    return ibk;
  }

  private static SMO createSMO() {
    SMO smo = new SMO();
    smo.setBuildCalibrationModels(true);
    return smo;
  }

  private static Bagging createBagging(Classifier base, int iterations) {
    Bagging bag = new Bagging();
    bag.setClassifier(base);
    bag.setNumIterations(iterations);
    return bag;
  }

  private static AdaBoostM1 createAdaBoost(Classifier base, int iterations) {
    AdaBoostM1 boost = new AdaBoostM1();
    boost.setClassifier(base);
    boost.setNumIterations(iterations);
    return boost;
  }

  private static Stacking createStacking() {
    Stacking stack = new Stacking();
    stack.setClassifiers(new Classifier[] { new J48(), new RandomForest(), new NaiveBayes() });
    stack.setMetaClassifier(new Logistic());
    return stack;
  }

  private static Vote createVoting() {
    Vote vote = new Vote();
    vote.setClassifiers(new Classifier[] { new J48(), new RandomForest(), new NaiveBayes() });
    return vote;
  }

  // ---------- Result container ----------
  private static class ModelResult {
    String name;
    Classifier classifier;
    double accuracy, precision, recall, f1, macroAuc;

    ModelResult(String n, Classifier cls, double a, double p, double r, double f, double auc) {
      name = n; classifier = cls; accuracy = a; precision = p; recall = r; f1 = f; macroAuc = auc;
    }
  }
}
