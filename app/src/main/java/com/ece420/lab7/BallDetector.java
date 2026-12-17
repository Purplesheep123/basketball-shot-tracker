package com.ece420.lab7;

import org.opencv.core.Core;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.core.MatOfInt;
import org.opencv.core.MatOfPoint;
import org.opencv.core.MatOfPoint2f;
import org.opencv.core.Point;
import org.opencv.core.Rect;
import org.opencv.core.RotatedRect;
import org.opencv.core.Scalar;
import org.opencv.core.Size;
import org.opencv.imgproc.Imgproc;

import java.util.ArrayList;
import java.util.List;

public class BallDetector {
    public static final int WARMUP_FRAMES = 2;

    public final double scale;
    private final int W;
    private final int H;

    private final Mat backgroundF = new Mat();
    private final Mat background = new Mat();
    private final Mat hsv = new Mat();
    private final Mat color = new Mat();
    private final Mat part = new Mat();
    private final Mat mask = new Mat();
    private final Mat difference = new Mat();
    private final Mat fg = new Mat();
    private final Mat learningMask = new Mat();
    private final Mat work = new Mat();
    private final Mat hierarchy = new Mat();
    private final Mat distances = new Mat();
    private final Mat peaks = new Mat();
    private final Mat strongColor = new Mat();
    private final Mat rimReference = new Mat();
    private final Mat kernel = Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, new Size(3, 3));
    private final List<Mat> diffChannels = new ArrayList<Mat>();

    private RotatedRect fixedRim;
    private double rimBallRadius;
    private boolean seeded = false;
    private boolean fixedBackground = false;
    private int frames = 0;
    private double[] trackingHint = null;

    public boolean debug = false;
    public final List<double[]> droppedBlobs = new ArrayList<double[]>();

    public BallDetector(int width, int height) {
        W = width;
        H = height;
        scale = Math.max(width, height) / 1920.0;
    }

    public boolean isReady() {
        return seeded;
    }

    public void setTrackingHint(double[] hint) {
        trackingHint = hint;
    }

    public void configureRim(Mat rgb, RotatedRect rim, double ballToRimRadius) {
        fixedRim = rim;
        rimBallRadius = Math.max(rim.size.width, rim.size.height) * 0.5 * ballToRimRadius;
        rgb.copyTo(rimReference);
    }

    public int warmupLeft() {
        if (seeded) {
            return 0;
        }
        return WARMUP_FRAMES;
    }

    public void setStaticBackground(Mat rgb) {
        fixedBackground = false;
        seed(rgb);
        fixedBackground = true;
    }

    public void seed(Mat rgb) {
        if (fixedBackground) {
            return;
        }
        rgb.convertTo(backgroundF, CvType.CV_32FC3);
        rgb.copyTo(background);
        seeded = true;
        frames = 0;
    }

    public void updateBackground(Mat rgb) {
        if (fixedBackground) {
            return;
        }
        if (!seeded) {
            seed(rgb);
            return;
        }
        frames++;
        if (frames % 3 != 0) {
            return;
        }
        if (!color.empty()) {
            Core.bitwise_not(color, learningMask);
            Imgproc.accumulateWeighted(rgb, backgroundF, 0.025, learningMask);
        } else {
            Imgproc.accumulateWeighted(rgb, backgroundF, 0.025);
        }
        backgroundF.convertTo(background, CvType.CV_8UC3);
    }

    public List<Detection> detect(Mat rgb, DetectorSettings settings) {
        List<Detection> candidates = new ArrayList<Detection>();
        if (!seeded) {
            seed(rgb);
        }

        Imgproc.cvtColor(rgb, hsv, Imgproc.COLOR_RGB2HSV);
        color.create(H, W, CvType.CV_8UC1);
        color.setTo(new Scalar(0));
        strongColor.create(H, W, CvType.CV_8UC1);
        strongColor.setTo(new Scalar(0));
        for (double[] range : settings.maskHue.segments()) {
            Scalar low = new Scalar(Math.ceil(range[0]), settings.maskSMin, settings.maskVMin);
            Scalar high = new Scalar(Math.floor(range[1]), 255, 255);
            Core.inRange(hsv, low, high, part);
            Core.bitwise_or(color, part, color);

            double strongSMin = Math.max(75, Math.min(140, settings.sampleSaturation * 0.60));
            Scalar strongLow = new Scalar(Math.ceil(range[0]), strongSMin, 35);
            Scalar strongHigh = new Scalar(Math.floor(range[1]), 255, 255);
            Core.inRange(hsv, strongLow, strongHigh, part);
            Core.bitwise_or(strongColor, part, strongColor);
        }

        if (trackingHint != null) {
            double reach = trackingHint[3];
            int x0 = Math.max(0, (int) (trackingHint[0] - reach));
            int x1 = Math.min(W, (int) Math.ceil(trackingHint[0] + reach));
            int y0 = Math.max(0, (int) (trackingHint[1] - reach));
            int y1 = Math.min(H, (int) Math.ceil(trackingHint[1] + reach));
            if (x1 > x0 && y1 > y0) {
                Mat region = hsv.submat(y0, y1, x0, x1);
                Mat selected = color.submat(y0, y1, x0, x1);
                Mat soft = new Mat();
                for (double[] range : settings.maskHue.segments()) {
                    Scalar low = new Scalar(Math.ceil(range[0]), Math.max(25, 0.28 * settings.maskSMin), 18);
                    Scalar high = new Scalar(Math.floor(range[1]), 255, 255);
                    Core.inRange(region, low, high, soft);
                    Core.bitwise_or(selected, soft, selected);
                }
                region.release();
                selected.release();
                soft.release();
            }
        }

        Core.absdiff(rgb, background, difference);
        Core.split(difference, diffChannels);
        Core.max(diffChannels.get(0), diffChannels.get(1), fg);
        Core.max(fg, diffChannels.get(2), fg);
        Imgproc.threshold(fg, fg, 18, 255, Imgproc.THRESH_BINARY);
        for (Mat channel : diffChannels) {
            channel.release();
        }
        diffChannels.clear();

        Imgproc.morphologyEx(color, mask, Imgproc.MORPH_CLOSE, kernel);
        List<MatOfPoint> contours = new ArrayList<MatOfPoint>();
        mask.copyTo(work);
        Imgproc.findContours(work, contours, hierarchy, Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_NONE);

        Core.bitwise_and(color, fg, work);
        Imgproc.morphologyEx(work, work, Imgproc.MORPH_CLOSE, kernel);
        List<MatOfPoint> movingContours = new ArrayList<MatOfPoint>();
        Imgproc.findContours(work, movingContours, hierarchy, Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_NONE);
        contours.addAll(movingContours);

        Imgproc.morphologyEx(strongColor, strongColor, Imgproc.MORPH_CLOSE, kernel);
        strongColor.copyTo(work);
        List<MatOfPoint> strongContours = new ArrayList<MatOfPoint>();
        Imgproc.findContours(work, strongContours, hierarchy, Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_NONE);
        contours.addAll(strongContours);

        droppedBlobs.clear();
        for (MatOfPoint contour : contours) {
            try {
                double area = Imgproc.contourArea(contour);
                Rect box = Imgproc.boundingRect(contour);
                boolean badSize = area < settings.minArea() || area > settings.maxArea() || box.width < 3 || box.height < 3;
                if (badSize) {
                    if (debug && area >= 4) {
                        double centerX = box.x + box.width * 0.5;
                        double centerY = box.y + box.height * 0.5;
                        droppedBlobs.add(new double[]{centerX, centerY, area});
                    }
                    continue;
                }

                MatOfInt indices = new MatOfInt();
                MatOfPoint hull = new MatOfPoint();
                MatOfPoint2f points = new MatOfPoint2f(contour.toArray());
                try {
                    Imgproc.convexHull(contour, indices);
                    Point[] all = contour.toArray();
                    Point[] outer = new Point[(int) indices.total()];
                    int[] ids = indices.toArray();
                    for (int k = 0; k < ids.length; k++) {
                        outer[k] = all[ids[k]];
                    }
                    hull.fromArray(outer);
                    double hullArea = Math.max(1, Imgproc.contourArea(hull));

                    Point center = new Point();
                    float[] circle = new float[1];
                    Imgproc.minEnclosingCircle(points, center, circle);
                    double minor = circle[0];
                    double major = circle[0];
                    if (all.length >= 5) {
                        RotatedRect ellipse = Imgproc.fitEllipse(points);
                        double a = Math.min(ellipse.size.width, ellipse.size.height) * 0.5;
                        double b = Math.max(ellipse.size.width, ellipse.size.height) * 0.5;
                        if (Double.isFinite(a) && Double.isFinite(b) && a > 0 && b < 3 * circle[0]) {
                            center = ellipse.center;
                            minor = a;
                            major = b;
                        }
                    }
                    if (!Double.isFinite(minor) || minor < 1 || minor > settings.rMax) {
                        continue;
                    }

                    boolean local = isLocal(center.x, center.y);
                    double minS = settings.maskSMin;
                    if (local) {
                        minS = Math.max(25, 0.28 * settings.maskSMin);
                    }
                    double[] sample = sampleHsv(hsv, center.x, center.y, Math.max(1, 0.55 * minor), minS);
                    if (sample == null) {
                        continue;
                    }

                    boolean edge = box.x <= 0 || box.y <= 0 || box.x + box.width >= W || box.y + box.height >= H;
                    double solidity = area / hullArea;
                    double ellFill = hullArea / Math.max(1, Math.PI * minor * major);
                    double axisRatio = major / minor;
                    Detection detection = new Detection(center.x, center.y, minor, major,
                            solidity, ellFill, axisRatio, sample[0], sample[1], sample[2], edge);
                    detection.motionSupport = foregroundFraction(center.x, center.y, minor * 0.75);
                    detection.localHint = local;
                    detection.appearance = settings.appearance(detection);
                    detection.quality = Math.min(1, detection.solidity) * Math.min(1, detection.ellFill)
                            * detection.appearance / Math.sqrt(Math.max(1, detection.axisRatio));
                    candidates.add(detection);
                } finally {
                    indices.release();
                    hull.release();
                    points.release();
                }
            } finally {
                contour.release();
            }
        }

        Imgproc.distanceTransform(strongColor, distances, Imgproc.DIST_L2, 5);
        distances.copyTo(peaks);
        for (int k = 0; k < 10; k++) {
            Core.MinMaxLocResult peak = Core.minMaxLoc(peaks);
            double radius = peak.maxVal - 0.5;
            if (radius < Math.max(2.5, settings.rMinUsable)) {
                break;
            }
            Point center = peak.maxLoc;
            Imgproc.circle(peaks, center, (int) Math.max(5, 2 * radius), new Scalar(0), -1);
            boolean outside = radius > settings.rMax || center.x < radius || center.y < radius
                    || center.x + radius >= W || center.y + radius >= H;
            if (outside) {
                continue;
            }
            double annulus = annulusFraction(center.x, center.y, radius);
            if (annulus > 0.48) {
                continue;
            }
            boolean local = isLocal(center.x, center.y);
            double minS = settings.maskSMin;
            if (local) {
                minS = Math.max(25, 0.28 * settings.maskSMin);
            }
            double[] sample = sampleHsv(hsv, center.x, center.y, radius * 0.60, minS);
            if (sample == null) {
                continue;
            }
            Detection d = new Detection(center.x, center.y, radius, radius,
                    1 - annulus * 0.30, 0.95, 1, sample[0], sample[1], sample[2], false);
            d.motionSupport = foregroundFraction(center.x, center.y, radius * 0.75);
            d.localHint = local;
            d.appearance = settings.appearance(d);
            d.quality = d.appearance * (1 - annulus) * 0.95;
            double minQuality = 0.35;
            if (local) {
                minQuality = 0.18;
            }
            if (d.motionSupport < 0.12 || d.quality < minQuality) {
                continue;
            }
            candidates.add(d);
        }

        if (fixedRim != null) {
            for (Detection d : candidates) {
                double reach = Math.max(fixedRim.size.width, fixedRim.size.height) * 0.65 + rimBallRadius;
                boolean nearRim = Math.abs(d.u - fixedRim.center.x) < reach
                        && Math.abs(d.v - fixedRim.center.y) < 2 * rimBallRadius;
                if (!nearRim) {
                    continue;
                }
                int x0 = Math.max(0, (int) (d.u - d.r));
                int y0 = Math.max(0, (int) (d.v - d.r));
                int x1 = Math.min(W, (int) Math.ceil(d.u + d.r + 1));
                int y1 = Math.min(H, (int) Math.ceil(d.v + d.r + 1));
                Mat ref = rimReference.submat(y0, y1, x0, x1);
                Mat current = rgb.submat(y0, y1, x0, x1);
                byte[] a = new byte[(x1 - x0) * (y1 - y0) * 3];
                byte[] b = new byte[a.length];
                ref.get(0, 0, a);
                current.get(0, 0, b);
                ref.release();
                current.release();

                int total = 0;
                int novel = 0;
                for (int y = y0; y < y1; y++) {
                    for (int x = x0; x < x1; x++) {
                        double distance2 = (x - d.u) * (x - d.u) + (y - d.v) * (y - d.v);
                        if (distance2 < 0.64 * d.r * d.r) {
                            int k = ((y - y0) * (x1 - x0) + x - x0) * 3;
                            total++;
                            int change0 = Math.abs((a[k] & 255) - (b[k] & 255));
                            int change1 = Math.abs((a[k + 1] & 255) - (b[k + 1] & 255));
                            int change2 = Math.abs((a[k + 2] & 255) - (b[k + 2] & 255));
                            int delta = Math.max(change0, Math.max(change1, change2));
                            if (delta > 35) {
                                novel++;
                            }
                        }
                    }
                }
                if (total == 0) {
                    d.rimBlocked = true;
                } else {
                    d.rimBlocked = novel / (double) total < 0.25;
                }
            }
        }
        return candidates;
    }

    private boolean isLocal(double u, double v) {
        if (trackingHint == null) {
            return false;
        }
        return Math.hypot(u - trackingHint[0], v - trackingHint[1]) < trackingHint[3];
    }

    private double annulusFraction(double u, double v, double radius) {
        int x0 = Math.max(0, (int) (u - 1.7 * radius));
        int x1 = Math.min(W, (int) Math.ceil(u + 1.7 * radius + 1));
        int y0 = Math.max(0, (int) (v - 1.7 * radius));
        int y1 = Math.min(H, (int) Math.ceil(v + 1.7 * radius + 1));
        Mat roi = strongColor.submat(y0, y1, x0, x1);
        byte[] pixels = new byte[(x1 - x0) * (y1 - y0)];
        roi.get(0, 0, pixels);
        roi.release();

        int count = 0;
        int coloured = 0;
        for (int y = y0; y < y1; y++) {
            for (int x = x0; x < x1; x++) {
                double distance = (x - u) * (x - u) + (y - v) * (y - v);
                if (distance < 1.45 * radius * radius || distance > 2.89 * radius * radius) {
                    continue;
                }
                count++;
                if (pixels[(y - y0) * (x1 - x0) + x - x0] != 0) {
                    coloured++;
                }
            }
        }
        if (count == 0) {
            return 1;
        }
        return coloured / (double) count;
    }

    private double foregroundFraction(double u, double v, double radius) {
        int x0 = Math.max(0, (int) (u - radius));
        int x1 = Math.min(W, (int) Math.ceil(u + radius + 1));
        int y0 = Math.max(0, (int) (v - radius));
        int y1 = Math.min(H, (int) Math.ceil(v + radius + 1));
        if (x1 <= x0 || y1 <= y0 || fg.empty()) {
            return 0;
        }
        Mat roi = fg.submat(y0, y1, x0, x1);
        byte[] values = new byte[(x1 - x0) * (y1 - y0)];
        roi.get(0, 0, values);
        roi.release();

        int total = 0;
        int moved = 0;
        for (int y = y0; y < y1; y++) {
            for (int x = x0; x < x1; x++) {
                if ((x - u) * (x - u) + (y - v) * (y - v) > radius * radius) {
                    continue;
                }
                total++;
                if (values[(y - y0) * (x1 - x0) + x - x0] != 0) {
                    moved++;
                }
            }
        }
        if (total == 0) {
            return 0;
        }
        return moved / (double) total;
    }

    private static double[] sampleHsv(Mat image, double u, double v, double radius, double minS) {
        int x0 = Math.max(0, (int) (u - radius));
        int x1 = Math.min(image.cols(), (int) Math.ceil(u + radius + 1));
        int y0 = Math.max(0, (int) (v - radius));
        int y1 = Math.min(image.rows(), (int) Math.ceil(v + radius + 1));
        if (x1 <= x0 || y1 <= y0) {
            return null;
        }
        Mat roi = image.submat(y0, y1, x0, x1);
        byte[] values = new byte[(x1 - x0) * (y1 - y0) * 3];
        roi.get(0, 0, values);
        roi.release();

        int[] sats = new int[256];
        int[] vals = new int[256];
        int count = 0;
        double cosine = 0;
        double sine = 0;
        for (int y = y0; y < y1; y++) {
            for (int x = x0; x < x1; x++) {
                if ((x - u) * (x - u) + (y - v) * (y - v) > radius * radius) {
                    continue;
                }
                int i = ((y - y0) * (x1 - x0) + x - x0) * 3;
                int s = values[i + 1] & 255;
                if (s < minS) {
                    continue;
                }
                double angle = (values[i] & 255) * Math.PI / 90;
                cosine += s * Math.cos(angle);
                sine += s * Math.sin(angle);
                sats[s]++;
                vals[values[i + 2] & 255]++;
                count++;
            }
        }
        if (count < 3) {
            return null;
        }
        double h = Math.atan2(sine, cosine) * 90 / Math.PI;
        if (h < 0) {
            h += 180;
        }
        return new double[]{h, median(sats, count), median(vals, count)};
    }

    private static double median(int[] histogram, int count) {
        int sum = 0;
        for (int i = 0; i < histogram.length; i++) {
            sum += histogram[i];
            if (sum * 2 >= count) {
                return i;
            }
        }
        return 0;
    }

    public double[] sampleColor(Mat rgb, double u, double v, int radius) {
        Mat sample = new Mat();
        Imgproc.cvtColor(rgb, sample, Imgproc.COLOR_RGB2HSV);
        try {
            return sampleHsv(sample, u, v, radius, 30);
        } finally {
            sample.release();
        }
    }

    public double[] sampleBall(Mat rgb, double u, double v) {
        double[] seed = sampleColor(rgb, u, v, 3);
        if (seed == null || seed[1] < 40) {
            return null;
        }
        DetectorSettings settings = DetectorSettings.fromBallSample(seed[0], seed[1], seed[2], scale);
        List<Detection> found = detect(rgb, settings);
        Detection best = null;
        double distance = Double.POSITIVE_INFINITY;
        for (Detection d : found) {
            double center = Math.hypot(d.u - u, d.v - v);
            if (center < Math.max(8, d.major * 1.1) && d.axisRatio < 2.4 && center < distance) {
                best = d;
                distance = center;
            }
        }
        double radius = Double.NaN;
        if (best != null) {
            radius = best.r;
        }
        return new double[]{seed[0], seed[1], seed[2], radius};
    }

    public Mat foregroundMask() {
        return fg;
    }

    public Mat colorMask() {
        return color;
    }

    public Mat ballMask() {
        return mask;
    }

    public void release() {
        Mat[] mats = {backgroundF, background, hsv, color, part, mask, difference, fg, learningMask,
                work, hierarchy, kernel, distances, peaks, strongColor, rimReference};
        for (Mat mat : mats) {
            mat.release();
        }
        for (Mat mat : diffChannels) {
            mat.release();
        }
        diffChannels.clear();
    }
}
