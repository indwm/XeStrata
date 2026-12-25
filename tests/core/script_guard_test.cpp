// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// ScriptGuard table loading with padded model vocabularies (e.g. MIX1/MIX2 n_tok < padded lm_head n_vocab).
#undef NDEBUG
#include "strata/core/script_guard.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

std::string hex_encode(const std::string& s) {
    static const char* kHex = "0123456789abcdef";
    std::string out;
    out.reserve(s.size() * 2);
    for (unsigned char c : s) {
        out.push_back(kHex[static_cast<unsigned>(c) >> 4u]);
        out.push_back(kHex[static_cast<unsigned>(c) & 0x0Fu]);
    }
    return out;
}

struct TempFile {
    std::filesystem::path path;
    explicit TempFile(const std::string& name, const std::string& body)
        : path(std::filesystem::temp_directory_path() / name) {
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        assert(f.good());
        f << body;
        f.close();
    }
    ~TempFile() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
    TempFile(const TempFile&) = delete;
    TempFile& operator=(const TempFile&) = delete;
};

}  // namespace

int main() {
    using strata::core::ScriptGuard;

    // 1. Padded model vocabulary (realistic Qwen4-35B-A3B MIX1/MIX2: 248077 tokenizer tokens vs 248320 lm_head rows)
    //    using a v3 table with hard ban, byte-split mask, soft bias, code fence tracking, and alt context bias.
    {
        const int tok_vocab = 248077;
        const int model_vocab = 248320;
        const TempFile tf(
            "xestrata_script_guard_padded_v3.txt",
            "xestrata-script-table 3 248077\n"
            "k 5 8fd9\n"
            "t 10 e8\n"
            "t 11 bf99\n"
            "b e8 8fd9 11\n"
            "s -1.3 20,248076\n"
            "s 0.5 21\n"
            "q 30 606060\n"
            "a -0.9 20\n"
            "c 21\n");

        ScriptGuard g;
        std::string err;
        const std::string hex_path = hex_encode(tf.path.string());
        assert(g.start(hex_path, "", "", model_vocab, err));
        assert(err.empty());
        assert(g.active());
        assert(g.has_soft_bias());
        assert(g.has_alt_soft_bias());
        assert(g.words() == (model_vocab + 31) / 32);

        // Fast path (empty bias & allow): vectors sized to model_vocab; padded rows stay 0.0f.
        std::vector<float> bias;
        std::vector<float> alt_bias;
        g.apply_bans(bias, model_vocab, &alt_bias);
        assert(static_cast<int>(bias.size()) == model_vocab);
        assert(static_cast<int>(alt_bias.size()) == model_vocab);
        assert(std::isinf(bias[5]) && bias[5] < 0.0f);
        assert(std::fabs(bias[20] - (-1.3f)) < 1e-5f);
        assert(std::fabs(bias[21] - 0.5f) < 1e-5f);
        assert(std::fabs(bias[248076] - (-1.3f)) < 1e-5f);
        assert(std::fabs(alt_bias[20] - (-2.2f)) < 1e-5f);
        for (int i = tok_vocab; i < model_vocab; ++i) {
            assert(bias[static_cast<size_t>(i)] == 0.0f);
            assert(alt_bias[static_cast<size_t>(i)] == 0.0f);
        }

        // Byte-split ban mask row for begun 0xe8 -> bans token 11.
        std::vector<uint32_t> rows(static_cast<size_t>(2 * g.words()), ~0u);
        const int32_t win[2] = {0, 10};
        assert(g.fill(win, 2, rows.data(), false));
        assert((rows[static_cast<size_t>(g.words()) + (11u >> 5u)] & (1u << (11u & 31u))) == 0u);

        // Context trigger and fenced code block toggling.
        const int32_t ctx_tok = 21;
        g.commit(&ctx_tok, 1);
        assert(g.alt_mask_single() == 1ull);
        const int32_t fence_tok = 30;
        g.commit(&fence_tok, 1);
        assert(g.in_code());
        assert(g.consume_code_toggle());
        assert(g.alt_mask_single() == 0ull);
    }

    // 2. Soft-only v2 table with padded vocabulary (matches `auto` mode `ja-strong-dic-soft-*`) and CRLF endings.
    {
        const int model_vocab = 248320;
        const TempFile tf(
            "xestrata_script_guard_soft_v2.txt",
            "xestrata-script-table 2 248077\r\n"
            "s -1.3 100\r\n"
            "s 0.5 101\r\n"
            "q 102 60\r\n");

        ScriptGuard g;
        std::string err;
        assert(g.start(hex_encode(tf.path.string()), "", "", model_vocab, err));
        std::vector<float> bias;
        g.apply_bans(bias, model_vocab);
        assert(static_cast<int>(bias.size()) == model_vocab);
        assert(std::fabs(bias[100] - (-1.3f)) < 1e-5f);
        assert(std::fabs(bias[101] - 0.5f) < 1e-5f);
        assert(bias[248077] == 0.0f);
    }

    // 3. Slow path (with allow_context lifting hard ban) on padded vocabulary.
    {
        const TempFile tf(
            "xestrata_script_guard_allow.txt",
            "xestrata-script-table 2 64\n"
            "k 5 8fd9\n"
            "s 0.5 6\n");

        ScriptGuard g;
        std::string err;
        assert(g.start(hex_encode(tf.path.string()), "8fd9", "", 96, err));
        std::vector<float> bias;
        g.apply_bans(bias, 96);
        assert(static_cast<int>(bias.size()) == 96);
        assert(bias[5] == 0.0f);
        assert(std::fabs(bias[6] - 0.5f) < 1e-5f);
        assert(bias[95] == 0.0f);
    }

    // 4. Rejections: vocab > n_vocab, vocab <= 0, and token id in [vocab, n_vocab).
    {
        const TempFile tf_big(
            "xestrata_script_guard_too_big.txt",
            "xestrata-script-table 2 100\n"
            "s 0.5 1\n");
        ScriptGuard g;
        std::string err;
        assert(!g.start(hex_encode(tf_big.path.string()), "", "", 64, err));
        assert(err.find("is not a table") != std::string::npos);

        const TempFile tf_zero(
            "xestrata_script_guard_zero.txt",
            "xestrata-script-table 2 0\n");
        err.clear();
        assert(!g.start(hex_encode(tf_zero.path.string()), "", "", 64, err));
        assert(err.find("is not a table") != std::string::npos);

        const TempFile tf_oob(
            "xestrata_script_guard_id_oob.txt",
            "xestrata-script-table 2 64\n"
            "s 0.5 64\n");
        err.clear();
        assert(!g.start(hex_encode(tf_oob.path.string()), "", "", 96, err));
        assert(err.find("not an entry") != std::string::npos);
    }

    // 5. Cache respects n_vocab changes for the same table path.
    {
        const TempFile tf(
            "xestrata_script_guard_cache.txt",
            "xestrata-script-table 2 64\n"
            "s 0.5 10\n");
        const std::string hex_path = hex_encode(tf.path.string());

        ScriptGuard g;
        std::string err;
        assert(g.start(hex_path, "", "", 64, err));
        std::vector<float> bias;
        g.apply_bans(bias, 64);
        assert(bias.size() == 64u);

        assert(g.start(hex_path, "", "", 96, err));
        bias.clear();
        g.apply_bans(bias, 96);
        assert(bias.size() == 96u);
        assert(std::fabs(bias[10] - 0.5f) < 1e-5f);
        assert(bias[95] == 0.0f);

        err.clear();
        assert(!g.start(hex_path, "", "", 32, err));
        assert(err.find("is not a table") != std::string::npos);
    }

    std::cout << "SUMMARY script_guard_test passed\n";
    return 0;
}
