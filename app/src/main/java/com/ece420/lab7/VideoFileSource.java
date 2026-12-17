package com.ece420.lab7;

import android.content.Context;
import android.graphics.Bitmap;
import android.media.MediaMetadataRetriever;
import android.net.Uri;
import android.os.Build;

import androidx.annotation.RequiresApi;

import org.opencv.android.Utils;
import org.opencv.core.Core;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.core.Size;
import org.opencv.imgproc.Imgproc;

import java.util.ArrayList;
import java.util.List;

@RequiresApi(api = Build.VERSION_CODES.P)
public class VideoFileSource {

    private static final int BATCH = 4;

    private final MediaMetadataRetriever mmr = new MediaMetadataRetriever();
    public final int frameCount;
    public final double fps;
    private final int rotation;
    private final int codedW;
    private final int codedH;
    private final int longSide;

    private final List<Bitmap> batch = new ArrayList<Bitmap>();
    private int batchStart = -1;

    public VideoFileSource(Context context, Uri uri, int longSide) {
        this.longSide = longSide;
        mmr.setDataSource(context, uri);
        frameCount = parseInt(mmr.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_FRAME_COUNT), 0);
        double durationS = parseInt(mmr.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION), 0) / 1000.0;
        if (durationS > 0 && frameCount > 0) {
            fps = frameCount / durationS;
        } else {
            fps = 30.0;
        }
        rotation = parseInt(mmr.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_ROTATION), 0);
        codedW = parseInt(mmr.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_WIDTH), 0);
        codedH = parseInt(mmr.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_HEIGHT), 0);
    }

    public Mat frame(int i) {
        if (i < 0 || i >= frameCount) {
            return null;
        }
        int k = i - batchStart;
        boolean needNewBatch = batchStart < 0 || k < 0 || k >= batch.size() || batch.get(k) == null;
        if (needNewBatch) {
            recycleBatch();
            MediaMetadataRetriever.BitmapParams params = new MediaMetadataRetriever.BitmapParams();
            params.setPreferredConfig(Bitmap.Config.ARGB_8888);
            int howMany = Math.min(BATCH, frameCount - i);
            batch.addAll(mmr.getFramesAtIndex(i, howMany, params));
            batchStart = i;
            k = 0;
        }
        Bitmap bmp = batch.get(k);
        batch.set(k, null);
        Mat m = toMat(bmp);
        bmp.recycle();
        return m;
    }

    public Mat medianBackground(int n) {
        n = Math.max(3, Math.min(n, frameCount));
        if (n % 2 == 0) {
            n = n + 1;
        }
        Mat stack = null;
        int rows = 0;
        int cols = 0;
        for (int s = 0; s < n; s++) {
            int index = (int) Math.round(s * (frameCount - 1) / (double) (n - 1));
            Bitmap bmp = mmr.getFrameAtIndex(index);
            if (bmp == null) {
                continue;
            }
            Mat rgba = toMat(bmp);
            bmp.recycle();
            Mat rgb = new Mat();
            Imgproc.cvtColor(rgba, rgb, Imgproc.COLOR_RGBA2RGB);
            rgba.release();
            if (stack == null) {
                rows = rgb.rows();
                cols = rgb.cols();
                stack = new Mat(n, rows * cols * 3, CvType.CV_8U);
            }
            rgb.reshape(1, 1).copyTo(stack.row(s));
            rgb.release();
        }
        if (stack == null) {
            return null;
        }
        Mat sorted = new Mat();
        Core.sort(stack, sorted, Core.SORT_EVERY_COLUMN + Core.SORT_ASCENDING);
        Mat median = sorted.row(n / 2).clone().reshape(3, rows);
        stack.release();
        sorted.release();
        return median;
    }

    private Mat toMat(Bitmap bmp) {
        Mat m = new Mat();
        Utils.bitmapToMat(bmp, m);
        boolean sideways = rotation == 90 || rotation == 270;
        if (sideways && codedW != codedH && m.cols() == codedW && m.rows() == codedH) {
            if (rotation == 90) {
                Core.rotate(m, m, Core.ROTATE_90_CLOCKWISE);
            } else {
                Core.rotate(m, m, Core.ROTATE_90_COUNTERCLOCKWISE);
            }
        }
        double s = (double) longSide / Math.max(m.cols(), m.rows());
        if (s < 1) {
            Size newSize = new Size(Math.round(m.cols() * s), Math.round(m.rows() * s));
            Imgproc.resize(m, m, newSize, 0, 0, Imgproc.INTER_AREA);
        }
        return m;
    }

    private void recycleBatch() {
        for (Bitmap b : batch) {
            if (b != null) {
                b.recycle();
            }
        }
        batch.clear();
        batchStart = -1;
    }

    public void release() {
        recycleBatch();
        try {
            mmr.release();
        } catch (Exception e) {
        }
    }

    private static int parseInt(String s, int fallback) {
        if (s == null) {
            return fallback;
        }
        try {
            return (int) Math.round(Double.parseDouble(s));
        } catch (NumberFormatException e) {
            return fallback;
        }
    }
}
