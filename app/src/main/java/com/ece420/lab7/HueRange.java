package com.ece420.lab7;

public final class HueRange {
    public final double lo;
    public final double hi;

    public HueRange(double lo, double hi) {
        this.lo = lo;
        this.hi = hi;
    }

    public boolean contains(double h) {
        if (h >= lo && h <= hi) {
            return true;
        }
        if (lo < 0 && h >= lo + 180) {
            return true;
        }
        if (hi > 179 && h <= hi - 180) {
            return true;
        }
        return false;
    }

    public double[][] segments() {
        double a = Math.max(lo, 0);
        double b = Math.min(hi, 179);
        if (lo < 0) {
            return new double[][]{{a, b}, {lo + 180, 179}};
        }
        if (hi > 179) {
            return new double[][]{{a, b}, {0, hi - 180}};
        }
        return new double[][]{{a, b}};
    }

    @Override
    public String toString() {
        double l = lo;
        if (lo < 0) {
            l = lo + 180;
        }
        double h = hi;
        if (hi > 179) {
            h = hi - 180;
        }
        return String.format("%.0f-%.0f", l, h);
    }
}
