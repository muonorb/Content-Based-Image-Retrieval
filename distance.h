/*
  CS 5330 Project 2 - Content-based Image Retrieval
  distance.h

  Distance metrics. For every metric: smaller distance = more similar,
  and comparing a feature vector with itself gives 0.
  New distance metrics for later tasks get added here.
*/

#ifndef DISTANCE_H
#define DISTANCE_H

#include <string>
#include <vector>

// Task 1: sum of squared differences, sum (a_i - b_i)^2
float ssdDistance(const std::vector<float> &a, const std::vector<float> &b);

// Task 2: histogram intersection as a distance, 1 - sum min(a_i, b_i)
// Takes raw-count histograms and normalizes them (bins sum to 1) first.
// By default it uses the whole vector; 'start' and 'len' let it compare just
// one section (Task 3 uses this to compare the top and bottom halves separately).
float histIntersectionDistance(const std::vector<float> &a, const std::vector<float> &b,
                               int start = 0, int len = -1);

// Task 3: top and bottom histograms compared separately, equal weights
// distance = 0.5 * top distance + 0.5 * bottom distance
float multiHistDistance(const std::vector<float> &a, const std::vector<float> &b);

// Task 4: color histogram and texture histogram compared separately,
// equal weights: distance = 0.5 * color distance + 0.5 * texture distance
float textureColorDistance(const std::vector<float> &a, const std::vector<float> &b);

// Task 5: cosine distance, 1 - cos(angle between a and b)
// 0 = same direction (most similar), 1 = perpendicular, 2 = opposite
float cosineDistance(const std::vector<float> &a, const std::vector<float> &b);

// Extension: combined feature [Task 2 | Task 3 | Task 4]
// distance = (w2 * d_task2 + w3 * d_task3 + w4 * d_task4) / (w2 + w3 + w4)
// The weights are set with setCombinedWeights() (default: equal, 1 / 1 / 1).
float combinedDistance(const std::vector<float> &a, const std::vector<float> &b);

// Sets the weights used by combinedDistance(), e.g. from the --weights option
void setCombinedWeights(float w2, float w3, float w4);

// Task 7: HOG + HSV grid feature, compared cell by cell
// distance = 0.5 * (average HOG cell distance) + 0.5 * (average HSV cell distance)
float hogHsvDistance(const std::vector<float> &a, const std::vector<float> &b);

// Extension: random patch sampling, features are lists of (x, y, B, G, R)
// For every point of a, find the most similar point of b (color + position),
// average those best differences, and do the same from b to a.
float patchSetDistance(const std::vector<float> &a, const std::vector<float> &b);

// Picks the distance metric that goes with each feature type
float computeDistance(const std::string &type, const std::vector<float> &a,
                      const std::vector<float> &b);

#endif
