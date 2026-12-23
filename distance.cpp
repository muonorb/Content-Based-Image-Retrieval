/*
  CS 5330 Project 2 - Content-based Image Retrieval
  distance.cpp

  Distance metrics, written by hand (no OpenCV compare functions).
*/

#include "distance.h"
#include <algorithm>   // std::min, std::max
#include <cmath>       // std::sqrt

/* ------------------------------------------------------------------ */
/* Task 1: Sum of squared differences                                  */
/* ------------------------------------------------------------------ */
float ssdDistance(const std::vector<float> &a, const std::vector<float> &b) {
    float sum = 0.0f;
    for (size_t i = 0; i < a.size(); i++) {
        float d = a[i] - b[i];   // difference for this one value
        sum += d * d;            // square it: always positive, big gaps count more
    }
    return sum;                  // 0 when the two vectors are identical
}

/* ------------------------------------------------------------------ */
/* Task 2: Histogram intersection                                      */
/* ------------------------------------------------------------------ */
/*
  Intersection = sum of min(a_i, b_i) = how much the two histograms overlap.
  For normalized histograms: 1 when identical, 0 when they share no colors.
  We want a distance (small = similar), so return 1 - intersection.

  The histograms come in as raw pixel counts, so first we divide each one
  by its own total. That turns counts into fractions that sum to 1, so a
  small image and a large image can be compared fairly.
*/
float histIntersectionDistance(const std::vector<float> &a, const std::vector<float> &b,
                               int start, int len) {
    // len = -1 means "from start to the end of the vector"
    int end = (len < 0) ? (int)a.size() : start + len;

    // total pixel count of each histogram (only inside this section)
    float sumA = 0.0f, sumB = 0.0f;
    for (int i = start; i < end; i++) {
        sumA += a[i];
        sumB += b[i];
    }
    if (sumA == 0 || sumB == 0) return 1.0f;   // empty histogram: treat as no overlap

    float inter = 0.0f;
    for (int i = start; i < end; i++) {
        inter += std::min(a[i] / sumA, b[i] / sumB);   // overlap in this bin (normalized)
    }
    // adding many small fractions can give 1.0000001 instead of 1,
    // so clamp to avoid a tiny negative distance like -0.000000
    return std::max(0.0f, 1.0f - inter);
}

/* ------------------------------------------------------------------ */
/* Task 3: Multi-histogram distance                                    */
/* ------------------------------------------------------------------ */
/*
  The feature vector is [top 512 | bottom 512].
  Compare top with top and bottom with bottom, then average them with
  equal weights, so both halves of the image matter the same.
*/
float multiHistDistance(const std::vector<float> &a, const std::vector<float> &b) {
    float top    = histIntersectionDistance(a, b, 0, 512);     // positions 0..511
    float bottom = histIntersectionDistance(a, b, 512, 512);   // positions 512..1023
    return 0.5f * top + 0.5f * bottom;
    // return top + bottom;

}

/* ------------------------------------------------------------------ */
/* Task 4: Texture + color distance                                    */
/* ------------------------------------------------------------------ */
/*
  The feature vector is [color 512 | texture 16].
  Each part is normalized on its own inside histIntersectionDistance(),
  so the 16 texture bins count just as much as the 512 color bins.
*/
float textureColorDistance(const std::vector<float> &a, const std::vector<float> &b) {
    float color   = histIntersectionDistance(a, b, 0, 512);    // positions 0..511
    float texture = histIntersectionDistance(a, b, 512, 16);   // positions 512..527
    return 0.5f * color + 0.5f * texture;
}

/* ------------------------------------------------------------------ */
/* Task 5: Cosine distance (for DNN embeddings)                        */
/* ------------------------------------------------------------------ */
/*
  Treat each vector as an arrow in 512-D space. Similar images point in a
  similar direction, so we measure the angle between the two arrows:
    cos(theta) = (a . b) / (|a| * |b|)
    distance   = 1 - cos(theta)
  Dividing by the lengths means only the direction matters, not the size.
*/
float cosineDistance(const std::vector<float> &a, const std::vector<float> &b) {
    float dot = 0.0f, lenA = 0.0f, lenB = 0.0f;
    for (size_t i = 0; i < a.size(); i++) {
        dot  += a[i] * b[i];   // dot product
        lenA += a[i] * a[i];   // squared length of a
        lenB += b[i] * b[i];   // squared length of b
    }
    lenA = std::sqrt(lenA);
    lenB = std::sqrt(lenB);
    if (lenA == 0 || lenB == 0) return 1.0f;   // zero vector: no direction, treat as unrelated

    float cosTheta = dot / (lenA * lenB);
    // rounding can push cos slightly above 1, which would give -0.000000
    return std::max(0.0f, 1.0f - cosTheta);
}

/* ------------------------------------------------------------------ */
/* Extension: Combined distance (Tasks 2 + 3 + 4)                      */
/* ------------------------------------------------------------------ */
/*
  The feature vector is [Task 2: 256 | Task 3: 1024 | Task 4: 528].
  We cannot compare it as one big histogram: the parts have different sizes,
  so the bigger parts would dominate. Instead each part is compared with its
  own Task method (each gives a distance from 0 to 1), and the three
  distances are combined with a weighted average.
*/

// weights for Task 2, 3, 4 (equal by default); changed with setCombinedWeights()
static float gW2 = 1.0f, gW3 = 1.0f, gW4 = 1.0f;

void setCombinedWeights(float w2, float w3, float w4) {
    gW2 = w2;
    gW3 = w3;
    gW4 = w4;
}

float combinedDistance(const std::vector<float> &a, const std::vector<float> &b) {
    // Task 2 part: positions 0..255
    float d2 = histIntersectionDistance(a, b, 0, 256);

    // Task 3 part: top 256..767, bottom 768..1279 (same as multiHistDistance)
    float d3 = 0.5f * histIntersectionDistance(a, b, 256, 512)
             + 0.5f * histIntersectionDistance(a, b, 768, 512);

    // Task 4 part: color 1280..1791, texture 1792..1807 (same as textureColorDistance)
    float d4 = 0.5f * histIntersectionDistance(a, b, 1280, 512)
             + 0.5f * histIntersectionDistance(a, b, 1792, 16);

    // weighted average; dividing by the weight total keeps the result in 0..1
    // (so --weights 2 1 1 means the same as 0.5 0.25 0.25)
    float wSum = gW2 + gW3 + gW4;
    if (wSum <= 0) return 1.0f;
    return (gW2 * d2 + gW3 * d3 + gW4 * d4) / wSum;
}

/* ------------------------------------------------------------------ */
/* Task 7: HOG + HSV grid distance                                     */
/* ------------------------------------------------------------------ */
/*
  The feature vector is [HOG 16 cells x 9 | HSV 16 cells x 32].
  Every cell is compared only with the SAME cell of the other image
  (top-left with top-left, ...) using histogram intersection, so we
  compare what shapes and colors are WHERE. Each cell is normalized on
  its own, so a cell with few edges counts as much as a busy one.
  The 16 cell distances are averaged, and shape and color get equal weight.
*/
float hogHsvDistance(const std::vector<float> &a, const std::vector<float> &b) {
    const int cells = 16, hogBins = 9, colBins = 32;
    const int colStart = cells * hogBins;   // HSV part starts at position 144

    float shape = 0.0f, color = 0.0f;
    for (int c = 0; c < cells; c++) {
        shape += histIntersectionDistance(a, b, c * hogBins, hogBins);
        color += histIntersectionDistance(a, b, colStart + c * colBins, colBins);
    }
    shape /= cells;   // average over the 16 cells (0..1)
    color /= cells;

    return 0.5f * shape + 0.5f * color;
}

/* ------------------------------------------------------------------ */
/* Extension: random patch distance                                    */
/* ------------------------------------------------------------------ */
/*
  Each feature is a list of points (x, y, B, G, R), all in 0..1.
  With edge-guided sampling two images have DIFFERENT points, so we cannot
  compare point k with point k. Instead, for every point of image a we look
  for the most similar point of image b:
      difference = (color difference)^2 + 0.1 * (position difference)^2
  and average these best differences. Doing it from a to b AND from b to a
  makes the distance fair in both directions. Identical images give 0.

  Two choices were tuned on the hydrant images:
  - colors are compared as PROPORTIONS b = B/(B+G+R), g, r (like Task 2's
    chromaticity), so the same object in shade or in sun still matches
  - position gets a small weight (0.1), so a matching point may be found a bit
    further away, which lets objects shift position between photos
*/

// color proportions of one point: (B, G, R) / (B + G + R)
static void chroma(const float *p, float out[3]) {
    float s = p[2] + p[3] + p[4];
    if (s <= 1e-6f) { out[0] = out[1] = out[2] = 1.0f / 3.0f; return; }   // black: neutral
    out[0] = p[2] / s;
    out[1] = p[3] / s;
    out[2] = p[4] / s;
}

// average, over the points of p, of the difference to the best point of q
static float bestMatchSum(const std::vector<float> &p, const std::vector<float> &q) {
    const float posWeight = 0.1f;
    int np = (int)p.size() / 5, nq = (int)q.size() / 5;

    // convert every point's color to proportions once, before the double loop
    std::vector<float> cp(np * 3), cq(nq * 3);
    for (int i = 0; i < np; i++) chroma(&p[i * 5], &cp[i * 3]);
    for (int j = 0; j < nq; j++) chroma(&q[j * 5], &cq[j * 3]);

    float sum = 0.0f;
    for (int i = 0; i < np; i++) {
        float best = 1e30f;
        for (int j = 0; j < nq; j++) {
            float dx = p[i * 5] - q[j * 5], dy = p[i * 5 + 1] - q[j * 5 + 1];
            float d0 = cp[i * 3] - cq[j * 3], d1 = cp[i * 3 + 1] - cq[j * 3 + 1],
                  d2 = cp[i * 3 + 2] - cq[j * 3 + 2];
            float colorD = (d0 * d0 + d1 * d1 + d2 * d2) / 3.0f;   // average over 3 channels
            float posD   = dx * dx + dy * dy;
            best = std::min(best, colorD + posWeight * posD);
        }
        sum += best;
    }
    return (np > 0) ? sum / np : 0.0f;
}

float patchSetDistance(const std::vector<float> &a, const std::vector<float> &b) {
    return 0.5f * (bestMatchSum(a, b) + bestMatchSum(b, a));
}

/* ------------------------------------------------------------------ */
/* Dispatcher: feature type -> distance metric                         */
/* ------------------------------------------------------------------ */
float computeDistance(const std::string &type, const std::vector<float> &a,
                      const std::vector<float> &b) {
    if (type == "baseline") return ssdDistance(a, b);
    if (type == "hist")      return histIntersectionDistance(a, b);
    if (type == "multihist") return multiHistDistance(a, b);
    if (type == "texture")   return textureColorDistance(a, b);
    if (type == "dnn")       return cosineDistance(a, b);
    if (type == "combined")  return combinedDistance(a, b);
    if (type == "custom")    return hogHsvDistance(a, b);
    if (type == "patches" || type == "edgepatches") return patchSetDistance(a, b);
    return -1.0f;   // unknown feature type
}
