package com.naturecode.weka.phase4;

import java.util.Map;

public class PredictionResponse {
  private String predictedClass;
  private Map<String, Double> probabilities;

  public PredictionResponse(String predictedClass, Map<String, Double> probabilities) {
    this.predictedClass = predictedClass;
    this.probabilities = probabilities;
  }

  public String getPredictedClass() {
    return predictedClass;
  }

  public Map<String, Double> getProbabilities() {
    return probabilities;
  }
}
