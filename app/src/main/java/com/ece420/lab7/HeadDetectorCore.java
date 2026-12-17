package com.ece420.lab7;

import org.opencv.core.Mat;
import org.opencv.core.Scalar;
import org.opencv.core.Size;
import org.opencv.dnn.Dnn;
import org.opencv.dnn.Net;

import java.util.ArrayList;
import java.util.List;

public final class HeadDetectorCore {
    private final Net network;

    public HeadDetectorCore(String configuration, String weights) {
        network = Dnn.readNetFromCaffe(configuration, weights);
        if (network.empty()) {
            throw new IllegalArgumentException("Face model could not be loaded.");
        }
    }

    public List<HeadRegion> detect(Mat bgr, double scale) {
        long inputHeight = Math.max(160, Math.round(480.0 * bgr.rows() / bgr.cols()));
        Size inputSize = new Size(480, inputHeight);
        Mat blob = Dnn.blobFromImage(bgr, 1, inputSize, new Scalar(104, 177, 123), false, false);
        Mat output = null;
        Mat rows = null;
        List<HeadRegion> found = new ArrayList<HeadRegion>();
        try {
            network.setInput(blob);
            output = network.forward();
            rows = output.reshape(1, (int) (output.total() / 7));
            for (int i = 0; i < rows.rows(); i++) {
                double confidence = rows.get(i, 2)[0];
                if (confidence < 0.60) {
                    continue;
                }
                double x0 = Math.max(0, rows.get(i, 3)[0] * bgr.cols());
                double y0 = Math.max(0, rows.get(i, 4)[0] * bgr.rows());
                double x1 = Math.min(bgr.cols(), rows.get(i, 5)[0] * bgr.cols());
                double y1 = Math.min(bgr.rows(), rows.get(i, 6)[0] * bgr.rows());
                double w = x1 - x0;
                double h = y1 - y0;
                if (w < 12 || h < 12) {
                    continue;
                }
                double left = (x0 - 0.10 * w) * scale;
                double top = (y0 - 0.25 * h) * scale;
                double width = w * 1.20 * scale;
                double height = h * 1.35 * scale;
                found.add(new HeadRegion(left, top, width, height));
            }
            return found;
        } finally {
            blob.release();
            if (rows != null) {
                rows.release();
            }
            if (output != null) {
                output.release();
            }
        }
    }
}
