package com.ece420.lab7;

public class Detection {
    public boolean localHint = false;
    public boolean headBlocked = false;
    public boolean rimBlocked = false;
    public double motionSupport = 1;
    public double appearance = 1;
    public double quality = 1;
    public final double u;
    public final double v;
    public final double r;
    public final double major;
    public final double solidity;
    public final double ellFill;
    public final double axisRatio;
    public final double H;
    public final double S;
    public final double V;
    public final boolean touchesEdge;

    public Detection(double u, double v, double r, double major, double solidity,
                     double ellFill, double axisRatio, double H, double S, double V, boolean touchesEdge) {
        this.u = u;
        this.v = v;
        this.r = r;
        this.major = major;
        this.solidity = solidity;
        this.ellFill = ellFill;
        this.axisRatio = axisRatio;
        this.H = H;
        this.S = S;
        this.V = V;
        this.touchesEdge = touchesEdge;
    }

    public double[] uvr() {
        return new double[]{u, v, r};
    }
}
