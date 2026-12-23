# CS 5330 Project 2 - build both programs with:  make
# Needs OpenCV (pkg-config name opencv5 or opencv4).

CXX      = clang++
OPENCV  := $(shell pkg-config --exists opencv5 && echo opencv5 || echo opencv4)
CXXFLAGS = -std=c++17 -O2 $(shell pkg-config --cflags $(OPENCV))
LDLIBS   = $(shell pkg-config --libs $(OPENCV))

# code shared by both programs
COMMON   = features.cpp distance.cpp csv_util/csv_util.cpp
HEADERS  = features.h distance.h csv_util/csv_util.h

all: buildDB query compare

buildDB: buildDB.cpp $(COMMON) $(HEADERS)
	$(CXX) $(CXXFLAGS) buildDB.cpp $(COMMON) -o $@ $(LDLIBS)

query: query.cpp $(COMMON) $(HEADERS)
	$(CXX) $(CXXFLAGS) query.cpp $(COMMON) -o $@ $(LDLIBS)

# Task 6 helper: all methods for one target in one window
compare: compare.cpp $(COMMON) $(HEADERS)
	$(CXX) $(CXXFLAGS) compare.cpp $(COMMON) -o $@ $(LDLIBS)

clean:
	rm -rf buildDB query compare *.dSYM

.PHONY: all clean
