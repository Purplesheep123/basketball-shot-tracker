package com.ece420.lab7;

import java.util.ArrayList;
import java.util.List;

public final class HeadHistory {
    private static final double HOLD_SECONDS = 0.75;

    private static final class Entry {
        HeadRegion region;
        double seen;
        int hits;

        Entry(HeadRegion r, double t) {
            region = r;
            seen = t;
            hits = 1;
        }
    }

    private final List<Entry> entries = new ArrayList<Entry>();

    public synchronized List<HeadRegion> update(List<HeadRegion> found, double time) {
        for (int i = entries.size() - 1; i >= 0; i--) {
            if (time - entries.get(i).seen > HOLD_SECONDS) {
                entries.remove(i);
            }
        }

        List<Entry> matched = new ArrayList<Entry>();
        for (HeadRegion region : found) {
            Entry best = null;
            double nearest = Double.POSITIVE_INFINITY;
            for (Entry e : entries) {
                if (matched.contains(e)) {
                    continue;
                }
                HeadRegion old = e.region;
                double ratio = region.width / old.width;
                double dx = region.x + region.width * 0.5 - old.x - old.width * 0.5;
                double dy = region.y + region.height * 0.5 - old.y - old.height * 0.5;
                double distance = Math.hypot(dx, dy);
                boolean similar = ratio > 0.55 && ratio < 1.8 && distance < 0.65 * Math.max(old.width, old.height);
                if (similar && distance < nearest) {
                    best = e;
                    nearest = distance;
                }
            }
            if (best == null) {
                best = new Entry(region, time);
                entries.add(best);
            } else {
                best.region = region;
                best.seen = time;
                best.hits++;
            }
            matched.add(best);
        }

        List<HeadRegion> active = new ArrayList<HeadRegion>();
        for (Entry e : entries) {
            if (e.hits >= 2) {
                active.add(e.region);
            }
        }
        return active;
    }

    public synchronized void reset() {
        entries.clear();
    }
}
