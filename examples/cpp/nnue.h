// Reference NNUE implementation in C++17 for the format in docs/nnue_format.md
// (architecture rationale in docs/architecture.md). Header-only,
// dependency-free, scalar (deliberately: get this conformant in your engine
// first, vectorise after). Hidden size is read from the file at runtime;
// engines that embed one net typically fix H at compile time instead.
#pragma once

#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace nnue {

constexpr int NUM_FEATURES = 768;
constexpr int OUTPUT_BUCKETS = 8;
constexpr int QA = 255;
constexpr int QB = 64;
constexpr int SCALE = 400;

enum Color : int { WHITE = 0, BLACK = 1 };
// piece types, matching the spec
enum PieceType : int { PAWN = 0, KNIGHT, BISHOP, ROOK, QUEEN, KING };

// Feature index of one piece from one perspective. Square 0 = a1 .. 63 = h8.
inline int feature_index(Color perspective, Color piece_color, int piece_type, int square) {
    const int rel_color = piece_color == perspective ? 0 : 1;
    const int rel_sq = perspective == WHITE ? square : square ^ 56;
    return rel_color * 384 + piece_type * 64 + rel_sq;
}

// Output bucket from the total piece count (kings included): 2..32 -> 0..7.
inline int output_bucket(int piece_count) { return (piece_count - 2) / 4; }

struct Network {
    int hidden = 0;
    std::vector<int16_t> l0w;  // NUM_FEATURES * hidden, feature-major columns
    std::vector<int16_t> l0b;  // hidden
    std::vector<int16_t> l1w;  // OUTPUT_BUCKETS * 2 * hidden, bucket-major
    std::vector<int16_t> l1b;  // OUTPUT_BUCKETS

    static Network load(const std::string& path) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) throw std::runtime_error("cannot open " + path);
        const auto filesize = static_cast<size_t>(f.tellg());
        f.seekg(0);

        // payload = 2 * (785*H + 8) bytes, then padding to a 64-byte multiple
        const size_t hidden = (filesize / 2 - 8) / 785;
        const size_t payload = 2 * (785 * hidden + 8);
        if (hidden == 0 || payload > filesize || filesize >= payload + 64)
            throw std::runtime_error("file size does not match a (768->H)x2->1x8 net");

        Network net;
        net.hidden = static_cast<int>(hidden);
        net.l0w.resize(NUM_FEATURES * hidden);
        net.l0b.resize(hidden);
        net.l1w.resize(OUTPUT_BUCKETS * 2 * hidden);
        net.l1b.resize(OUTPUT_BUCKETS);
        auto read = [&f](int16_t* dst, size_t count) {
            f.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(count * 2));
            if (!f) throw std::runtime_error("truncated network file");
        };
        read(net.l0w.data(), net.l0w.size());
        read(net.l0b.data(), net.l0b.size());
        read(net.l1w.data(), net.l1w.size());
        read(net.l1b.data(), net.l1b.size());
        return net;
    }
};

// One perspective's accumulator. In an engine, keep two of these (WHITE and
// BLACK perspective) in the search stack and update them on make/unmake.
struct Accumulator {
    std::vector<int16_t> v;

    explicit Accumulator(const Network& net) : v(net.l0b) {}

    void add(const Network& net, int feature) {
        const int16_t* col = &net.l0w[static_cast<size_t>(feature) * net.hidden];
        for (int i = 0; i < net.hidden; ++i)
            v[i] = static_cast<int16_t>(v[i] + col[i]);
    }

    void sub(const Network& net, int feature) {
        const int16_t* col = &net.l0w[static_cast<size_t>(feature) * net.hidden];
        for (int i = 0; i < net.hidden; ++i)
            v[i] = static_cast<int16_t>(v[i] - col[i]);
    }
};

inline int32_t screlu(int16_t x) {
    const int32_t y = x < 0 ? 0 : (x > QA ? QA : x);
    return y * y;
}

// Centipawns from the side to move's POV. `us` = accumulator of the side to
// move; `piece_count` = all pieces on the board, kings included. C++ integer
// division truncates toward zero, as the spec requires. int64 accumulation
// is unconditionally safe (int32 works for real nets and is what SIMD
// versions use — verify against the conformance vectors).
inline int evaluate(const Network& net, const Accumulator& us, const Accumulator& them,
                    int piece_count) {
    const int16_t* w = &net.l1w[static_cast<size_t>(output_bucket(piece_count)) * 2 * net.hidden];
    int64_t s = 0;
    for (int i = 0; i < net.hidden; ++i) {
        s += static_cast<int64_t>(screlu(us.v[i])) * w[i];
        s += static_cast<int64_t>(screlu(them.v[i])) * w[net.hidden + i];
    }
    return static_cast<int>((s / QA + net.l1b[output_bucket(piece_count)]) * SCALE / (QA * QB));
}

}  // namespace nnue
