// Conformance check: load a net, evaluate every position in a vectors file,
// require integer-exact agreement (docs/engine_integration.md).
//
// Each position is evaluated twice:
//   1. from scratch  — accumulators rebuilt from the FEN
//   2. incrementally — accumulators carried over from the previous test
//      position by add()/sub() of the differing features, exactly like an
//      engine updates on make/unmake
// Both must produce the expected eval. This proves add and sub are exact
// inverses and that the incremental path an engine relies on is sound.
//
//   g++ -O2 -std=c++17 conformance.cpp -o conformance
//   ./conformance <net.bin> <test_vectors.json>
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "nnue.h"

struct Position {
    std::vector<int> white_features;  // WHITE-perspective feature indices, sorted
    std::vector<int> black_features;  // BLACK-perspective feature indices, sorted
    bool white_to_move = true;
    int piece_count = 0;
};

// Feature sets from the piece-placement and side-to-move fields of a FEN.
// This doubles as the reference for wiring feature_index() to a real board:
// every piece feeds BOTH perspectives, with a different index in each.
static Position parse_fen(const std::string& fen) {
    Position pos;
    std::istringstream ss(fen);
    std::string placement, stm;
    ss >> placement >> stm;

    int rank = 7, file = 0;
    for (const char c : placement) {
        if (c == '/') { --rank; file = 0; continue; }
        if (c >= '1' && c <= '8') { file += c - '0'; continue; }
        const auto color = (c >= 'a' && c <= 'z') ? nnue::BLACK : nnue::WHITE;
        int type;
        switch (c | 32) {  // lowercase
            case 'p': type = nnue::PAWN;   break;
            case 'n': type = nnue::KNIGHT; break;
            case 'b': type = nnue::BISHOP; break;
            case 'r': type = nnue::ROOK;   break;
            case 'q': type = nnue::QUEEN;  break;
            case 'k': type = nnue::KING;   break;
            default: throw std::runtime_error("bad FEN piece");
        }
        const int square = rank * 8 + file;
        pos.white_features.push_back(nnue::feature_index(nnue::WHITE, color, type, square));
        pos.black_features.push_back(nnue::feature_index(nnue::BLACK, color, type, square));
        ++file;
        ++pos.piece_count;
    }
    std::sort(pos.white_features.begin(), pos.white_features.end());
    std::sort(pos.black_features.begin(), pos.black_features.end());
    pos.white_to_move = stm == "w";
    return pos;
}

static int eval(const nnue::Network& net, const Position& pos, const nnue::Accumulator& white_acc,
                const nnue::Accumulator& black_acc) {
    const auto& us = pos.white_to_move ? white_acc : black_acc;
    const auto& them = pos.white_to_move ? black_acc : white_acc;
    return nnue::evaluate(net, us, them, pos.piece_count);
}

// Apply the difference between two sorted feature lists to an accumulator:
// sub what disappeared, add what appeared — an engine's make/unmake in bulk.
static void apply_diff(const nnue::Network& net, nnue::Accumulator& acc,
                       const std::vector<int>& from, const std::vector<int>& to) {
    std::vector<int> removed, added;
    std::set_difference(from.begin(), from.end(), to.begin(), to.end(),
                        std::back_inserter(removed));
    std::set_difference(to.begin(), to.end(), from.begin(), from.end(), std::back_inserter(added));
    for (const int f : removed) acc.sub(net, f);
    for (const int f : added) acc.add(net, f);
}

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s <net.bin> <test_vectors.json>\n", argv[0]);
        return 2;
    }
    const nnue::Network net = nnue::Network::load(argv[1]);

    std::ifstream jf(argv[2]);
    if (!jf) { std::fprintf(stderr, "cannot open %s\n", argv[2]); return 2; }
    std::stringstream buf;
    buf << jf.rdbuf();
    const std::string json = buf.str();

    // running accumulators for the incremental path
    nnue::Accumulator inc_white(net), inc_black(net);
    Position prev;  // empty board

    // Minimal extraction of "fen": "..." / "eval_stm_cp": N pairs, in order.
    int checked = 0, failed = 0;
    size_t at = 0;
    while (true) {
        const size_t fk = json.find("\"fen\"", at);
        if (fk == std::string::npos) break;
        const size_t f0 = json.find('"', json.find(':', fk)) + 1;
        const size_t f1 = json.find('"', f0);
        const std::string fen = json.substr(f0, f1 - f0);

        const size_t ek = json.find("\"eval_stm_cp\"", f1);
        const int expected = std::stoi(json.substr(json.find(':', ek) + 1));
        at = ek;

        const Position pos = parse_fen(fen);
        ++checked;

        // 1. from scratch
        nnue::Accumulator white_acc(net), black_acc(net);
        for (const int f : pos.white_features) white_acc.add(net, f);
        for (const int f : pos.black_features) black_acc.add(net, f);
        const int got = eval(net, pos, white_acc, black_acc);
        if (got != expected) {
            ++failed;
            std::printf("MISMATCH (scratch) %s: expected %d, got %d\n", fen.c_str(), expected, got);
        }

        // 2. incrementally, from the previous test position
        apply_diff(net, inc_white, prev.white_features, pos.white_features);
        apply_diff(net, inc_black, prev.black_features, pos.black_features);
        const int got_inc = eval(net, pos, inc_white, inc_black);
        if (got_inc != expected) {
            ++failed;
            std::printf("MISMATCH (incremental) %s: expected %d, got %d\n", fen.c_str(), expected,
                        got_inc);
        }
        prev = pos;
    }

    if (failed || checked == 0) {
        std::printf("FAILED: %d mismatches over %d vectors (hidden=%d)\n", failed, checked,
                    net.hidden);
        return 1;
    }
    std::printf("OK: all %d vectors match, scratch and incremental (hidden=%d)\n", checked,
                net.hidden);
    return 0;
}
