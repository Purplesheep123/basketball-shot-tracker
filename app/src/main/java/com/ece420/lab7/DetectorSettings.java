package com.ece420.lab7;

public final class DetectorSettings {
    public final HueRange maskHue;
    public final HueRange usableHue;
    public final HueRange strictHue;
    public final double maskSMin;
    public final double usableSMin;
    public final double strictSMin;
    public final double maskVMin = 18;
    public final double scale;
    public final double rMinUsable;
    public final double rMinStrict;
    public final double rMax;
    public final double areaMin;
    public final double areaMax;
    public final double ballRadiusPx;
    public final double sampleHue;
    public final double sampleSaturation;
    public final boolean fromSample;

    private DetectorSettings(double hue, double saturation, double scale, double radius, boolean sampled) {
        this.scale = scale;
        fromSample = sampled;
        sampleHue = hue;
        sampleSaturation = saturation;
        ballRadiusPx = radius;

        if (sampled) {
            maskHue = new HueRange(hue - 9, hue + 9);
            usableHue = new HueRange(hue - 12, hue + 12);
            strictHue = new HueRange(hue - 9, hue + 9);
            maskSMin = clamp(saturation * 0.42, 35, 115);
            usableSMin = clamp(saturation * 0.36, 40, 110);
            strictSMin = clamp(saturation * 0.55, 65, 150);
        } else {
            maskHue = new HueRange(-12, 23);
            usableHue = new HueRange(-12, 23);
            strictHue = new HueRange(-10, 20);
            maskSMin = 48;
            usableSMin = 70;
            strictSMin = 95;
        }

        if (Double.isFinite(radius)) {
            rMinUsable = Math.max(2.0, radius * 0.17);
            rMax = Math.max(16, radius * 3.5);
        } else {
            rMinUsable = Math.max(2, 5 * scale);
            rMax = Math.max(22, 150 * scale);
        }
        rMinStrict = Math.max(2.2, rMinUsable);
        areaMin = Math.max(7, 0.40 * Math.PI * rMinUsable * rMinUsable);
        areaMax = 2.4 * Math.PI * rMax * rMax;
    }

    public static DetectorSettings defaults(double scale) {
        return new DetectorSettings(5, 160, scale, Double.NaN, false);
    }

    public static DetectorSettings fromBallSample(double h, double s, double v, double scale) {
        return fromBallSample(h, s, v, scale, Double.NaN);
    }

    public static DetectorSettings fromBallSample(double h, double s, double v, double scale, double r) {
        return new DetectorSettings(h, s, scale, r, true);
    }

    public DetectorSettings withScale(double nextScale) {
        double newRadius = ballRadiusPx * nextScale / scale;
        return new DetectorSettings(sampleHue, sampleSaturation, nextScale, newRadius, fromSample);
    }

    public double minArea() {
        return areaMin;
    }

    public double maxArea() {
        return areaMax;
    }

    public boolean usable(Detection d) {
        if (d == null) {
            return false;
        }
        if (d.headBlocked || d.rimBlocked || d.touchesEdge) {
            return false;
        }
        boolean sizeOk = d.r >= rMinUsable && d.r <= rMax;
        if (!sizeOk) {
            return false;
        }
        boolean shapeOk = d.ellFill > 0.48 && d.solidity > 0.64 && d.axisRatio < 3.0;
        if (!shapeOk) {
            return false;
        }
        if (!usableHue.contains(d.H)) {
            return false;
        }
        double minS = usableSMin;
        if (d.localHint) {
            minS = 0.65 * usableSMin;
        }
        boolean colourOk = d.S >= minS && d.V >= 30;
        if (!colourOk) {
            return false;
        }
        double minQuality = 0.28;
        if (d.localHint) {
            minQuality = 0.20;
        }
        boolean qualityOk = d.quality >= minQuality;
        return qualityOk;
    }

    public boolean strict(Detection d) {
        if (!usable(d)) {
            return false;
        }
        boolean shapeOk = d.r >= rMinStrict && d.ellFill > 0.63 && d.solidity > 0.76 && d.axisRatio < 2.4;
        if (!shapeOk) {
            return false;
        }
        boolean colourOk = strictHue.contains(d.H) && d.S >= strictSMin;
        if (!colourOk) {
            return false;
        }
        boolean qualityOk = d.quality >= 0.30;
        return qualityOk;
    }

    public double appearance(Detection d) {
        double delta = Math.abs(d.H - sampleHue);
        delta = Math.min(delta, 180 - delta);
        double hue = 0.8;
        double saturation = 1;
        if (fromSample) {
            hue = Math.exp(-0.5 * delta * delta / 64);
            saturation = Math.min(1, d.S / Math.max(60, sampleSaturation * 0.8));
        }
        return hue * saturation;
    }

    public String rejectReason(Detection d) {
        if (d.headBlocked) {
            return "head";
        }
        if (d.rimBlocked) {
            return "static rim";
        }
        if (d.touchesEdge) {
            return "edge";
        }
        if (d.r < rMinUsable) {
            return "small";
        }
        if (d.r > rMax) {
            return "big";
        }
        if (!usableHue.contains(d.H)) {
            return "colour";
        }
        double minS = usableSMin;
        if (d.localHint) {
            minS = 0.65 * usableSMin;
        }
        if (d.S < minS) {
            return "pale";
        }
        if (d.V < 30) {
            return "dark";
        }
        double minQuality = 0.28;
        if (d.localHint) {
            minQuality = 0.20;
        }
        if (d.quality < minQuality) {
            return "weak";
        }
        if (d.axisRatio >= 3) {
            return "elongated";
        }
        if (d.solidity <= 0.64 || d.ellFill <= 0.48) {
            return "shape";
        }
        return null;
    }

    public String describe() {
        return String.format("H %s  S>=%.0f  V 30-255  r %.1f-%.0f px", usableHue, usableSMin, rMinUsable, rMax);
    }

    private static double clamp(double v, double low, double high) {
        return Math.max(low, Math.min(high, v));
    }
}
