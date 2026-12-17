package com.ece420.lab7;

public final class HeadRegion {
    public final double x;
    public final double y;
    public final double width;
    public final double height;

    public HeadRegion(double x, double y, double width, double height) {
        this.x = x;
        this.y = y;
        this.width = width;
        this.height = height;
    }

    public boolean contains(double u, double v) {
        double dx = (u - x - width * 0.5) / (width * 0.5);
        double dy = (v - y - height * 0.5) / (height * 0.5);
        return dx * dx + dy * dy <= 1;
    }
}
