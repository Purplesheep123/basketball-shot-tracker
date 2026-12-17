package com.ece420.lab7;

import android.content.Context;
import android.util.Log;

import org.opencv.core.Mat;
import org.opencv.core.Size;
import org.opencv.imgproc.Imgproc;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.RejectedExecutionException;
import java.util.concurrent.atomic.AtomicBoolean;

public final class HeadGuard {
    private final ExecutorService worker = Executors.newSingleThreadExecutor();
    private final AtomicBoolean busy = new AtomicBoolean();
    private volatile List<HeadRegion> regions = Collections.emptyList();
    private volatile long completedAt = 0;
    private long scheduledAt = 0;
    private volatile boolean closed = false;
    private volatile int generation = 0;
    private HeadDetectorCore detector;
    private final HeadHistory history = new HeadHistory();

    public HeadGuard(final Context context) {
        worker.submit(new Runnable() {
            @Override
            public void run() {
                try {
                    String config = asset(context, "face_deploy.prototxt");
                    String weights = asset(context, "res10_300x300_ssd_iter_140000.caffemodel");
                    detector = new HeadDetectorCore(config, weights);
                    Log.i("HeadGuard", "DNN face exclusion ready");
                } catch (Exception e) {
                    Log.e("HeadGuard", "Could not initialize face exclusion", e);
                }
            }
        });
    }

    private static String asset(Context context, String name) throws IOException {
        File target = new File(context.getDir("face_models", Context.MODE_PRIVATE), name);
        InputStream in = context.getAssets().open(name);
        try {
            OutputStream out = new FileOutputStream(target);
            try {
                byte[] buffer = new byte[16384];
                int count = in.read(buffer);
                while (count != -1) {
                    out.write(buffer, 0, count);
                    count = in.read(buffer);
                }
            } finally {
                out.close();
            }
        } finally {
            in.close();
        }
        return target.getAbsolutePath();
    }

    public void update(Mat rgb, long now) {
        if (closed) {
            return;
        }
        if (now - scheduledAt < 300000000L) {
            return;
        }
        if (!busy.compareAndSet(false, true)) {
            return;
        }
        scheduledAt = now;

        double factor = Math.min(1.0, 480.0 / rgb.cols());
        Mat reduced = new Mat();
        final Mat bgr = new Mat();
        Size smallSize = new Size(Math.round(rgb.cols() * factor), Math.round(rgb.rows() * factor));
        Imgproc.resize(rgb, reduced, smallSize);
        Imgproc.cvtColor(reduced, bgr, Imgproc.COLOR_RGB2BGR);
        reduced.release();

        final double scale = 1 / factor;
        final int frameGeneration = generation;
        try {
            worker.submit(new Runnable() {
                @Override
                public void run() {
                    try {
                        if (detector != null && !closed) {
                            List<HeadRegion> found = detector.detect(bgr, scale);
                            if (frameGeneration == generation) {
                                completedAt = System.nanoTime();
                                regions = history.update(found, completedAt / 1e9);
                            }
                        }
                    } catch (RuntimeException e) {
                        Log.w("HeadGuard", "Face frame skipped", e);
                    } finally {
                        bgr.release();
                        busy.set(false);
                    }
                }
            });
        } catch (RejectedExecutionException e) {
            bgr.release();
            busy.set(false);
        }
    }

    public List<HeadRegion> current(long now) {
        if (now - completedAt < 750000000L) {
            return regions;
        }
        return Collections.emptyList();
    }

    public void apply(List<Detection> candidates, long now) {
        for (Detection d : candidates) {
            for (HeadRegion region : current(now)) {
                if (region.contains(d.u, d.v)) {
                    d.headBlocked = true;
                    break;
                }
            }
        }
    }

    public void reset() {
        generation++;
        history.reset();
        regions = Collections.emptyList();
        completedAt = 0;
    }

    public void close() {
        closed = true;
        worker.shutdown();
        regions = Collections.emptyList();
    }
}
