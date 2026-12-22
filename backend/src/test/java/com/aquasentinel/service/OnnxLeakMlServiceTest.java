package com.aquasentinel.service;

import com.aquasentinel.dto.MlAnalysisResult;
import org.junit.jupiter.api.Test;

import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.io.ByteArrayOutputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.*;

class OnnxLeakMlServiceTest {

    @Test
    void runsRealOnnxInferenceForLeakVerificationAndVisualSimilarity() throws Exception {
        OnnxLeakMlService service = new OnnxLeakMlService(
                "../ML/dataset/aquasentinel_final.onnx",
                "../ML/docs/aquasentinel_mobilenetv3.onnx",
                "../ML/dataset/model_config.json",
                0.40,
                0.60
        );
        service.init();
        try {
            byte[] docImage = Files.readAllBytes(Path.of("uploads/47ce250b-b103-494f-a16b-5b515562e38a.png"));
            Path unrelatedImg = Files.list(Path.of("../ML/ml-training/dataset/raw/unrelated"))
                    .filter(p -> p.getFileName().toString().startsWith("unrelated_picsum_"))
                    .findFirst()
                    .orElseThrow();
            byte[] portraitImage = Files.readAllBytes(unrelatedImg);

            MlAnalysisResult docResult = service.analyzeImage(docImage);
            MlAnalysisResult portraitResult = service.analyzeImage(portraitImage);
            MlAnalysisResult invalidBytesResult = service.analyzeImage(new byte[]{1, 2, 3, 4});

            assertEquals("aquasentinel-mobilenetv3-binary-v2", docResult.modelVersion());
            assertFalse(docResult.supportsSeverityClassification());
            assertTrue(Set.of("POSITIVE", "NEGATIVE", "UNCERTAIN").contains(docResult.verificationStatus()));
            assertEquals("ACCEPTABLE", portraitResult.qualityStatus());
            assertNotNull(portraitResult.reason());

            assertEquals("IMAGE_QUALITY_ISSUE", invalidBytesResult.status());
            assertNotNull(docResult.embeddingVector());
            assertEquals(576, docResult.embeddingVector().split(",").length);
            assertNotNull(portraitResult.embeddingVector());
            assertEquals(1.0, service.cosineSimilarity(docResult.embeddingVector(), docResult.embeddingVector()), 0.01);

            BufferedImage dark = new BufferedImage(128, 128, BufferedImage.TYPE_INT_RGB);
            ByteArrayOutputStream baos = new ByteArrayOutputStream();
            ImageIO.write(dark, "png", baos);
            MlAnalysisResult darkResult = service.analyzeImage(baos.toByteArray());
            assertEquals("IMAGE_QUALITY_ISSUE", darkResult.status());
            assertFalse(darkResult.manualReviewRequired());
        } finally {
            service.close();
        }
    }
}
