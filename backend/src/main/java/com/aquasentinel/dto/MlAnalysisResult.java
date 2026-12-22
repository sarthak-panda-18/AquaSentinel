package com.aquasentinel.dto;

import java.util.List;

/**
 * Unified ML 2.0 prediction result across Python ml-service and Java ONNX inference,
 * preserving legacy fields for backwards compatibility.
 */
public record MlAnalysisResult(
        String verificationStatus,
        double positiveProbability,
        boolean manualReviewRequired,
        String modelVersion,
        boolean supportsSeverityClassification,
        String severityModelNote,
        String embeddingVector,
        String status,
        String problemType,
        double confidence,
        String reason,
        String qualityStatus,
        List<PredictionItem> predictions
) {
    public record PredictionItem(String label, double probability) {
    }

    public MlAnalysisResult(
            String verificationStatus,
            double positiveProbability,
            boolean manualReviewRequired,
            String modelVersion,
            boolean supportsSeverityClassification,
            String severityModelNote,
            String embeddingVector
    ) {
        this(
                verificationStatus,
                positiveProbability,
                manualReviewRequired,
                modelVersion,
                supportsSeverityClassification,
                severityModelNote,
                embeddingVector,
                "POSITIVE".equals(verificationStatus) ? "DETECTED"
                        : ("NEGATIVE".equals(verificationStatus) ? "UNRELATED" : "UNCERTAIN"),
                "POSITIVE".equals(verificationStatus) ? "PIPELINE_LEAKAGE"
                        : ("NEGATIVE".equals(verificationStatus) ? "UNRELATED" : "UNCERTAIN"),
                positiveProbability,
                "POSITIVE".equals(verificationStatus)
                        ? "Water leakage detected."
                        : ("NEGATIVE".equals(verificationStatus)
                        ? "No reportable water problem detected."
                        : "Visual evidence is uncertain."),
                "ACCEPTABLE",
                List.of()
        );
    }
}
