package com.aquasentinel.service;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;
import com.aquasentinel.dto.MlAnalysisResult;
import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import jakarta.annotation.PostConstruct;
import jakarta.annotation.PreDestroy;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Service;

import javax.imageio.ImageIO;
import java.awt.Color;
import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.image.BufferedImage;
import java.io.ByteArrayInputStream;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.ByteBuffer;
import java.nio.FloatBuffer;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.UUID;

/**
 * Authoritative ML 2.0 analyzer: delegates over HTTP/1.1 to the Python FastAPI ml-service
 * when configured and reachable, with in-process ONNX Runtime + Java quality gating as fallback.
 */
@Service
public class OnnxLeakMlService implements LeakMlAnalyzer {

    private static final Logger log = LoggerFactory.getLogger(OnnxLeakMlService.class);
    private static final int TARGET_SIZE = 224;

    private final String verifierModelPath;
    private final String embeddingModelPath;
    private final String configPath;
    private final double uncertainLowThreshold;
    private final double positiveThresholdDefault;
    private String mlServiceUrl = "";

    private final ObjectMapper objectMapper = new ObjectMapper();
    private final HttpClient httpClient = HttpClient.newBuilder()
            .version(HttpClient.Version.HTTP_1_1)
            .connectTimeout(Duration.ofSeconds(3))
            .build();

    private OrtEnvironment env;
    private OrtSession verifierSession;
    private OrtSession embeddingSession;

    private String modelVersion = "aquasentinel-mobilenetv3-binary-v2";
    private String inputTensorName = "input";
    private double positiveThreshold = 0.60;
    private float[] normMean = new float[]{0.485f, 0.456f, 0.406f};
    private float[] normStd = new float[]{0.229f, 0.224f, 0.225f};
    private String embeddingInputName = "input_image";

    public OnnxLeakMlService(
            String verifierModelPath,
            String embeddingModelPath,
            String configPath,
            double uncertainLowThreshold,
            double positiveThresholdDefault) {
        this.verifierModelPath = verifierModelPath;
        this.embeddingModelPath = embeddingModelPath;
        this.configPath = configPath;
        this.uncertainLowThreshold = uncertainLowThreshold;
        this.positiveThreshold = positiveThresholdDefault;
        this.positiveThresholdDefault = positiveThresholdDefault;
    }

    @Autowired
    public OnnxLeakMlService(
            @Value("${app.ml.verifier-model-path:../ML/dataset/aquasentinel_final.onnx}") String verifierModelPath,
            @Value("${app.ml.embedding-model-path:../ML/docs/aquasentinel_mobilenetv3.onnx}") String embeddingModelPath,
            @Value("${app.ml.config-path:../ML/dataset/model_config.json}") String configPath,
            @Value("${app.ml.uncertain-low-threshold:0.40}") double uncertainLowThreshold,
            @Value("${app.ml.positive-threshold:0.60}") double positiveThresholdDefault,
            @Value("${app.ml.service-url:}") String mlServiceUrl) {
        this(verifierModelPath, embeddingModelPath, configPath, uncertainLowThreshold, positiveThresholdDefault);
        this.mlServiceUrl = mlServiceUrl != null ? mlServiceUrl.trim() : "";
    }

    @PostConstruct
    public void init() {
        loadModelConfig();
        try {
            this.env = OrtEnvironment.getEnvironment();
            Path verifier = resolveExistingPath(verifierModelPath, "ML/dataset/aquasentinel_final.onnx");
            if (verifier != null) {
                this.verifierSession = env.createSession(verifier.toAbsolutePath().toString(), new OrtSession.SessionOptions());
                log.info("Loaded leakage verification ONNX model from {}", verifier.toAbsolutePath());
            } else {
                log.warn("Leakage verification ONNX model not found at {}", verifierModelPath);
            }

            Path embedder = resolveExistingPath(embeddingModelPath, "ML/docs/aquasentinel_mobilenetv3.onnx");
            if (embedder != null) {
                this.embeddingSession = env.createSession(embedder.toAbsolutePath().toString(), new OrtSession.SessionOptions());
                if (!embeddingSession.getInputNames().isEmpty()) {
                    this.embeddingInputName = embeddingSession.getInputNames().iterator().next();
                }
                log.info("Loaded embedding ONNX model from {}", embedder.toAbsolutePath());
            } else {
                log.warn("Embedding ONNX model not found at {}", embeddingModelPath);
            }
        } catch (Exception ex) {
            log.error("Failed to initialize ONNX Runtime sessions: {}", ex.getMessage(), ex);
        }
    }

    @PreDestroy
    public void close() {
        try {
            if (verifierSession != null) verifierSession.close();
            if (embeddingSession != null) embeddingSession.close();
        } catch (Exception ignored) {
        }
    }

    @Override
    public MlAnalysisResult analyzeImage(byte[] imageBytes) {
        if (imageBytes == null || imageBytes.length == 0) {
            return new MlAnalysisResult(
                    "UNCERTAIN", 0.0, true, modelVersion, false, getSeverityModelNote(), null,
                    "IMAGE_QUALITY_ISSUE", "UNCERTAIN", 0.0,
                    "Uploaded image is empty.", "CORRUPTED", List.of()
            );
        }

        if (!mlServiceUrl.isBlank()) {
            MlAnalysisResult remote = tryRemoteAnalyze(imageBytes);
            if (remote != null) {
                return remote;
            }
        }

        if (verifierSession == null) {
            return new MlAnalysisResult(
                    "UNCERTAIN", 0.0, true, modelVersion, false, getSeverityModelNote(), null
            );
        }

        BufferedImage resized = decodeAndResize(imageBytes);
        if (resized == null) {
            return new MlAnalysisResult(
                    "UNCERTAIN", 0.0, true, modelVersion, false, getSeverityModelNote(), null,
                    "IMAGE_QUALITY_ISSUE", "UNCERTAIN", 0.0,
                    "Corrupted or unreadable image file.", "CORRUPTED", List.of()
            );
        }

        QualityCheck quality = assessQuality(resized);
        if (!"ACCEPTABLE".equals(quality.status())) {
            return new MlAnalysisResult(
                    "UNCERTAIN", 0.0, false, modelVersion, false, getSeverityModelNote(), null,
                    "IMAGE_QUALITY_ISSUE", "UNCERTAIN", 0.0,
                    quality.reason(), quality.status(), List.of()
            );
        }

        double positiveProb = runVerifier(resized);
        double roundedProb = Math.round(positiveProb * 10000.0) / 10000.0;
        String verificationStatus;
        String status;
        String problemType;
        double confidence;
        boolean manualReview;
        String reason;

        if (roundedProb >= positiveThreshold) {
            verificationStatus = "POSITIVE";
            status = "DETECTED";
            problemType = "PIPELINE_LEAKAGE";
            confidence = roundedProb;
            manualReview = false;
            reason = "Detected probable water leakage issue.";
        } else if (roundedProb >= uncertainLowThreshold) {
            verificationStatus = "UNCERTAIN";
            status = "UNCERTAIN";
            problemType = "UNCERTAIN";
            confidence = roundedProb;
            manualReview = true;
            reason = "Visual evidence is uncertain. Please upload a clearer photograph or route for coordinator review.";
        } else {
            verificationStatus = "NEGATIVE";
            status = "UNRELATED";
            problemType = "UNRELATED";
            confidence = Math.round((1.0 - roundedProb) * 10000.0) / 10000.0;
            manualReview = true;
            reason = "The uploaded image does not appear to contain a reportable water problem.";
        }

        List<MlAnalysisResult.PredictionItem> predictions = List.of(
                new MlAnalysisResult.PredictionItem("WATER_PROBLEM", roundedProb),
                new MlAnalysisResult.PredictionItem("NON_LEAK_OR_UNRELATED", Math.round((1.0 - roundedProb) * 10000.0) / 10000.0)
        );

        String embedding = embeddingSession != null ? serializeEmbedding(runEmbedding(resized)) : null;

        return new MlAnalysisResult(
                verificationStatus,
                roundedProb,
                manualReview,
                modelVersion,
                false,
                getSeverityModelNote(),
                embedding,
                status,
                problemType,
                confidence,
                reason,
                "ACCEPTABLE",
                predictions
        );
    }

    private MlAnalysisResult tryRemoteAnalyze(byte[] imageBytes) {
        try {
            String boundary = UUID.randomUUID().toString().replace("-", "");
            byte[] partHeader = ("--" + boundary + "\r\nContent-Disposition: form-data; name=\"file\"; filename=\"upload.jpg\"\r\nContent-Type: image/jpeg\r\n\r\n")
                    .getBytes(StandardCharsets.UTF_8);
            byte[] partFooter = ("\r\n--" + boundary + "--\r\n").getBytes(StandardCharsets.UTF_8);
            ByteBuffer buf = ByteBuffer.allocate(partHeader.length + imageBytes.length + partFooter.length);
            buf.put(partHeader).put(imageBytes).put(partFooter);

            HttpRequest req = HttpRequest.newBuilder()
                    .uri(URI.create(mlServiceUrl.replaceAll("/+$", "") + "/analyze"))
                    .version(HttpClient.Version.HTTP_1_1)
                    .timeout(Duration.ofSeconds(10))
                    .header("Content-Type", "multipart/form-data; boundary=" + boundary)
                    .POST(HttpRequest.BodyPublishers.ofByteArray(buf.array()))
                    .build();

            HttpResponse<String> resp = httpClient.send(req, HttpResponse.BodyHandlers.ofString());
            if (resp.statusCode() != 200 && resp.statusCode() != 400 && resp.statusCode() != 413) {
                log.warn("Remote ml-service returned HTTP {}: {}", resp.statusCode(), resp.body());
                return null;
            }
            JsonNode root = objectMapper.readTree(resp.body());
            String status = root.path("status").asText("UNCERTAIN");
            String problemType = root.path("problemType").asText("UNCERTAIN");
            double confidence = root.path("confidence").asDouble(0.0);
            boolean manualReview = root.path("manualReviewRequired").asBoolean(true);
            String reason = root.path("reason").asText("");
            String qualityStatus = root.path("qualityStatus").asText("ACCEPTABLE");
            String verStatus = root.path("verificationStatus").asText("UNCERTAIN");
            double leakProb = root.path("leakProbability").asDouble(confidence);
            String ver = root.path("modelVersion").asText(modelVersion);

            List<MlAnalysisResult.PredictionItem> preds = new ArrayList<>();
            if (root.has("predictions") && root.get("predictions").isArray()) {
                for (JsonNode p : root.get("predictions")) {
                    preds.add(new MlAnalysisResult.PredictionItem(
                            p.path("label").asText(),
                            p.path("probability").asDouble(0.0)
                    ));
                }
            }

            String embedding = null;
            if ("ACCEPTABLE".equals(qualityStatus) && embeddingSession != null) {
                BufferedImage resized = decodeAndResize(imageBytes);
                if (resized != null) {
                    embedding = serializeEmbedding(runEmbedding(resized));
                }
            }

            return new MlAnalysisResult(
                    verStatus,
                    leakProb,
                    manualReview,
                    ver,
                    false,
                    getSeverityModelNote(),
                    embedding,
                    status,
                    problemType,
                    confidence,
                    reason,
                    qualityStatus,
                    preds
            );
        } catch (Exception ex) {
            log.warn("Remote ml-service unavailable ({}), falling back to in-process ONNX: {}", mlServiceUrl, ex.getMessage());
            return null;
        }
    }

    private record QualityCheck(String status, String reason) {
    }

    private QualityCheck assessQuality(BufferedImage img) {
        double[][] gray = new double[TARGET_SIZE][TARGET_SIZE];
        double sum = 0.0;
        for (int y = 0; y < TARGET_SIZE; y++) {
            for (int x = 0; x < TARGET_SIZE; x++) {
                int rgb = img.getRGB(x, y);
                double r = (rgb >> 16) & 0xFF;
                double g = (rgb >> 8) & 0xFF;
                double b = rgb & 0xFF;
                double lum = 0.299 * r + 0.587 * g + 0.114 * b;
                gray[y][x] = lum;
                sum += lum;
            }
        }
        int n = TARGET_SIZE * TARGET_SIZE;
        double mean = sum / n;
        double varSum = 0.0;
        for (int y = 0; y < TARGET_SIZE; y++) {
            for (int x = 0; x < TARGET_SIZE; x++) {
                double d = gray[y][x] - mean;
                varSum += d * d;
            }
        }
        double std = Math.sqrt(varSum / n);
        if (std < 8.0) {
            return new QualityCheck("LOW_CONTRAST", "Image appears nearly blank or has insufficient visual detail.");
        }
        if (mean < 20.0) {
            return new QualityCheck("TOO_DARK", "Image is too dark to verify a water issue. Please upload a well-lit photograph.");
        }
        if (mean > 246.0) {
            return new QualityCheck("OVEREXPOSED", "Image is severely overexposed. Please upload a clearer photograph.");
        }

        double lapSum = 0.0;
        double lapSqSum = 0.0;
        for (int y = 0; y < TARGET_SIZE; y++) {
            int ym = Math.max(0, y - 1);
            int yp = Math.min(TARGET_SIZE - 1, y + 1);
            for (int x = 0; x < TARGET_SIZE; x++) {
                int xm = Math.max(0, x - 1);
                int xp = Math.min(TARGET_SIZE - 1, x + 1);
                double lap = gray[ym][x] + gray[yp][x] + gray[y][xm] + gray[y][xp] - 4.0 * gray[y][x];
                lapSum += lap;
                lapSqSum += lap * lap;
            }
        }
        double lapMean = lapSum / n;
        double lapVar = (lapSqSum / n) - (lapMean * lapMean);
        if (lapVar < 22.0) {
            return new QualityCheck("BLURRY", "Image is too blurry to verify details. Please upload a sharper photograph.");
        }
        return new QualityCheck("ACCEPTABLE", "Image quality is acceptable for analysis.");
    }

    @Override
    public double cosineSimilarity(String embeddingA, String embeddingB) {
        if (embeddingA == null || embeddingA.isBlank() || embeddingB == null || embeddingB.isBlank()) {
            return 0.0;
        }
        String[] partsA = embeddingA.split(",");
        String[] partsB = embeddingB.split(",");
        int len = Math.min(partsA.length, partsB.length);
        if (len == 0) return 0.0;

        double dot = 0.0;
        double normA = 0.0;
        double normB = 0.0;
        for (int i = 0; i < len; i++) {
            try {
                double a = Double.parseDouble(partsA[i]);
                double b = Double.parseDouble(partsB[i]);
                dot += a * b;
                normA += a * a;
                normB += b * b;
            } catch (NumberFormatException ignored) {
            }
        }
        if (normA <= 0.0 || normB <= 0.0) return 0.0;
        return Math.max(0.0, Math.min(1.0, dot / (Math.sqrt(normA) * Math.sqrt(normB))));
    }

    @Override
    public boolean supportsSeverityClassification() {
        return false;
    }

    @Override
    public String getModelVersion() {
        return modelVersion;
    }

    @Override
    public String getSeverityModelNote() {
        return "Dataset model (" + modelVersion + ") is trained for binary POSITIVE/NEGATIVE leakage verification only; using rule-based triage suggestion with coordinator override.";
    }

    private double runVerifier(BufferedImage image) {
        float[] nchw = new float[3 * TARGET_SIZE * TARGET_SIZE];
        int plane = TARGET_SIZE * TARGET_SIZE;
        for (int y = 0; y < TARGET_SIZE; y++) {
            for (int x = 0; x < TARGET_SIZE; x++) {
                int rgb = image.getRGB(x, y);
                float r = ((rgb >> 16) & 0xFF) / 255.0f;
                float g = ((rgb >> 8) & 0xFF) / 255.0f;
                float b = (rgb & 0xFF) / 255.0f;
                int idx = y * TARGET_SIZE + x;
                nchw[idx] = (r - normMean[0]) / normStd[0];
                nchw[plane + idx] = (g - normMean[1]) / normStd[1];
                nchw[2 * plane + idx] = (b - normMean[2]) / normStd[2];
            }
        }

        try (OnnxTensor tensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(nchw), new long[]{1, 3, TARGET_SIZE, TARGET_SIZE});
             OrtSession.Result result = verifierSession.run(Map.of(inputTensorName, tensor))) {
            float[][] logits = (float[][]) result.get(0).getValue();
            float l0 = logits[0][0];
            float l1 = logits[0][1];
            double max = Math.max(l0, l1);
            double e0 = Math.exp(l0 - max);
            double e1 = Math.exp(l1 - max);
            return e1 / (e0 + e1);
        } catch (OrtException ex) {
            throw new IllegalStateException("ONNX leakage verification failed", ex);
        }
    }

    private float[] runEmbedding(BufferedImage image) {
        float[] nhwc = new float[TARGET_SIZE * TARGET_SIZE * 3];
        int pos = 0;
        for (int y = 0; y < TARGET_SIZE; y++) {
            for (int x = 0; x < TARGET_SIZE; x++) {
                int rgb = image.getRGB(x, y);
                nhwc[pos++] = (float) ((rgb >> 16) & 0xFF);
                nhwc[pos++] = (float) ((rgb >> 8) & 0xFF);
                nhwc[pos++] = (float) (rgb & 0xFF);
            }
        }

        try (OnnxTensor tensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(nhwc), new long[]{1, TARGET_SIZE, TARGET_SIZE, 3});
             OrtSession.Result result = embeddingSession.run(Map.of(embeddingInputName, tensor))) {
            float[][] vec = (float[][]) result.get(0).getValue();
            return vec[0];
        } catch (OrtException ex) {
            throw new IllegalStateException("ONNX embedding extraction failed", ex);
        }
    }

    private String serializeEmbedding(float[] vec) {
        StringBuilder sb = new StringBuilder(vec.length * 10);
        for (int i = 0; i < vec.length; i++) {
            if (i > 0) sb.append(',');
            sb.append(String.format(Locale.ROOT, "%.5f", vec[i]));
        }
        return sb.toString();
    }

    private BufferedImage decodeAndResize(byte[] bytes) {
        try {
            BufferedImage current = ImageIO.read(new ByteArrayInputStream(bytes));
            if (current == null) return null;

            int w = current.getWidth();
            int h = current.getHeight();
            while (w > TARGET_SIZE * 2 || h > TARGET_SIZE * 2) {
                int nextW = Math.max(TARGET_SIZE, w / 2);
                int nextH = Math.max(TARGET_SIZE, h / 2);
                BufferedImage step = new BufferedImage(nextW, nextH, BufferedImage.TYPE_INT_RGB);
                Graphics2D g = step.createGraphics();
                g.setColor(Color.WHITE);
                g.fillRect(0, 0, nextW, nextH);
                g.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BILINEAR);
                g.drawImage(current, 0, 0, nextW, nextH, null);
                g.dispose();
                current = step;
                w = nextW;
                h = nextH;
            }

            BufferedImage resized = new BufferedImage(TARGET_SIZE, TARGET_SIZE, BufferedImage.TYPE_INT_RGB);
            Graphics2D g = resized.createGraphics();
            g.setColor(Color.WHITE);
            g.fillRect(0, 0, TARGET_SIZE, TARGET_SIZE);
            g.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BILINEAR);
            g.drawImage(current, 0, 0, TARGET_SIZE, TARGET_SIZE, null);
            g.dispose();
            return resized;
        } catch (Exception ex) {
            return null;
        }
    }

    private void loadModelConfig() {
        Path cfg = resolveExistingPath(configPath, "ML/dataset/model_config.json");
        if (cfg == null) return;
        try {
            JsonNode root = new ObjectMapper().readTree(Files.readString(cfg));
            if (root.hasNonNull("model_version")) modelVersion = root.get("model_version").asText();
            if (root.hasNonNull("input_tensor_name")) inputTensorName = root.get("input_tensor_name").asText();
            if (root.hasNonNull("recommended_threshold")) {
                positiveThreshold = root.get("recommended_threshold").asDouble(positiveThresholdDefault);
            }
            if (root.has("normalization_mean") && root.get("normalization_mean").size() == 3) {
                for (int i = 0; i < 3; i++) {
                    normMean[i] = (float) root.get("normalization_mean").get(i).asDouble();
                }
            }
            if (root.has("normalization_std") && root.get("normalization_std").size() == 3) {
                for (int i = 0; i < 3; i++) {
                    normStd[i] = (float) root.get("normalization_std").get(i).asDouble();
                }
            }
        } catch (Exception ex) {
            log.warn("Could not parse model_config.json at {}: {}", cfg, ex.getMessage());
        }
    }

    private Path resolveExistingPath(String configured, String repoRelativeFallback) {
        if (configured != null && !configured.isBlank()) {
            Path p = Path.of(configured);
            if (Files.isRegularFile(p)) return p;
        }
        Path direct = Path.of(repoRelativeFallback);
        if (Files.isRegularFile(direct)) return direct;
        Path parent = Path.of("..").resolve(repoRelativeFallback);
        if (Files.isRegularFile(parent)) return parent;
        return null;
    }
}
