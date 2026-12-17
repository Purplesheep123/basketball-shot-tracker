package com.ece420.lab7;

import android.content.Context;
import android.hardware.Camera;
import android.util.AttributeSet;
import android.util.Log;

import org.opencv.android.JavaCameraView;

import java.util.List;

public class FixedCameraView extends JavaCameraView {

    public FixedCameraView(Context context, AttributeSet attrs) {
        super(context, attrs);
    }

    @Override
    protected boolean connectCamera(int width, int height) {
        boolean connected = super.connectCamera(width, height);
        if (connected && mCamera != null) {
            try {
                Camera.Parameters p = mCamera.getParameters();
                if (p.isVideoStabilizationSupported()) {
                    p.setVideoStabilization(false);
                }

                int[] selected = null;
                List<int[]> ranges = p.getSupportedPreviewFpsRange();
                if (ranges != null) {
                    for (int[] range : ranges) {
                        if (range[1] == 30000 && (selected == null || range[0] > selected[0])) {
                            selected = range;
                        }
                    }
                }
                if (selected != null) {
                    p.setPreviewFpsRange(selected[0], selected[1]);
                }

                List<String> modes = p.getSupportedFocusModes();
                if (modes != null && modes.contains(Camera.Parameters.FOCUS_MODE_CONTINUOUS_VIDEO)) {
                    p.setFocusMode(Camera.Parameters.FOCUS_MODE_CONTINUOUS_VIDEO);
                }
                mCamera.setParameters(p);
            } catch (RuntimeException e) {
                Log.w("FixedCameraView", "Camera options not supported", e);
            }
        }
        return connected;
    }

    public void lockLighting(boolean lock) {
        if (mCamera == null) {
            return;
        }
        try {
            Camera.Parameters p = mCamera.getParameters();
            if (p.isAutoExposureLockSupported()) {
                p.setAutoExposureLock(lock);
            }
            if (p.isAutoWhiteBalanceLockSupported()) {
                p.setAutoWhiteBalanceLock(lock);
            }
            mCamera.setParameters(p);
        } catch (RuntimeException e) {
            Log.w("FixedCameraView", "Could not lock lighting", e);
        }
    }

    public double[] focalLengths(int width, int height) {
        if (mCamera == null) {
            return null;
        }
        try {
            Camera.Parameters p = mCamera.getParameters();
            double h = p.getHorizontalViewAngle() * Math.PI / 180;
            double v = p.getVerticalViewAngle() * Math.PI / 180;
            if (h > 0.1 && h < 3 && v > 0.1 && v < 3) {
                double fx = width / (2 * Math.tan(h / 2));
                double fy = height / (2 * Math.tan(v / 2));
                return new double[]{fx, fy};
            }
        } catch (RuntimeException e) {
        }
        return null;
    }
}
