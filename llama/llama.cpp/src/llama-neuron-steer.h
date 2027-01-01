#pragma once

#include <cstdint>
#include <vector>

// Host-side residual vectors and pre-down mul factors for centralized neuron steer.
// Dense layers[il] empty means zeros for that layer.
// MoE expert_tables[il] is n_embd * n_expert (column-major per expert); empty means zeros.
// shared[il] is the shared-expert residual (n_embd); empty means zeros.
// mul_dense[il] is F32[n_ff] factors (empty → ones at set_input time).
// mul_moe[il] holds up to MUL_MOE_SLOTS (expert, channel, factor) triples per layer.
struct llama_neuron_steer {
    int32_t n_embd = 0;
    std::vector<std::vector<float>> layers;
    std::vector<std::vector<float>> expert_tables;
    std::vector<int32_t>            expert_counts;
    std::vector<std::vector<float>> shared;

    // Dense mul: per-layer F32[n_ff] factors (empty → ones at set_input time).
    int32_t n_ff = 0;
    std::vector<std::vector<float>> mul_dense;

    // MoE mul: up to 8 (expert, channel, factor) triples per layer.
    static constexpr int MUL_MOE_SLOTS = 8;
    struct mul_moe_slot { int32_t expert; int32_t channel; float factor; };
    std::vector<std::vector<mul_moe_slot>> mul_moe;

    void clear() {
        for (auto & l : layers) {
            l.clear();
        }
        for (auto & l : expert_tables) {
            l.clear();
        }
        for (auto & l : shared) {
            l.clear();
        }
        for (auto & l : mul_dense) {
            l.clear();
        }
        for (auto & l : mul_moe) {
            l.clear();
        }
    }

    void ensure(int32_t n_layer, int32_t n_embd_in) {
        n_embd = n_embd_in;
        if ((int32_t) layers.size() != n_layer) {
            layers.assign((size_t) n_layer, {});
        }
        if ((int32_t) expert_tables.size() != n_layer) {
            expert_tables.assign((size_t) n_layer, {});
            expert_counts.assign((size_t) n_layer, 0);
        }
        if ((int32_t) shared.size() != n_layer) {
            shared.assign((size_t) n_layer, {});
        }
        if ((int32_t) mul_dense.size() != n_layer) {
            mul_dense.assign((size_t) n_layer, {});
        }
        if ((int32_t) mul_moe.size() != n_layer) {
            mul_moe.assign((size_t) n_layer, {});
        }
    }

    void set(int32_t il, const float * data, int32_t n) {
        if (il < 0 || il >= (int32_t) layers.size() || n != n_embd || data == nullptr) {
            return;
        }
        layers[(size_t) il].assign(data, data + n);
    }

    void set_expert(int32_t il, int32_t expert, const float * data, int32_t n, int32_t n_expert) {
        if (il < 0 || il >= (int32_t) expert_tables.size() || n != n_embd || data == nullptr || n_expert <= 0) {
            return;
        }
        if (expert < 0 || expert >= n_expert) {
            return;
        }
        auto & table = expert_tables[(size_t) il];
        if ((int32_t) table.size() != n_embd * n_expert) {
            table.assign((size_t) n_embd * (size_t) n_expert, 0.0f);
            expert_counts[(size_t) il] = n_expert;
        }
        float * dst = table.data() + (size_t) expert * (size_t) n_embd;
        for (int32_t i = 0; i < n; ++i) {
            dst[i] += data[i];
        }
    }

    void set_shared(int32_t il, const float * data, int32_t n) {
        if (il < 0 || il >= (int32_t) shared.size() || n != n_embd || data == nullptr) {
            return;
        }
        auto & row = shared[(size_t) il];
        if (row.empty()) {
            row.assign(data, data + n);
            return;
        }
        for (int32_t i = 0; i < n; ++i) {
            row[(size_t) i] += data[i];
        }
    }

    const float * get(int32_t il) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[(size_t) il].empty()) {
            return nullptr;
        }
        return layers[(size_t) il].data();
    }

    const float * get_expert_table(int32_t il, int32_t * n_expert_out) const {
        if (n_expert_out) {
            *n_expert_out = 0;
        }
        if (il < 0 || il >= (int32_t) expert_tables.size() || expert_tables[(size_t) il].empty()) {
            return nullptr;
        }
        if (n_expert_out) {
            *n_expert_out = expert_counts[(size_t) il];
        }
        return expert_tables[(size_t) il].data();
    }

    const float * get_shared(int32_t il) const {
        if (il < 0 || il >= (int32_t) shared.size() || shared[(size_t) il].empty()) {
            return nullptr;
        }
        return shared[(size_t) il].data();
    }

    void set_mul_dense(int32_t il, const float * data, int32_t n) {
        if (il < 0 || il >= (int32_t) mul_dense.size() || data == nullptr || n <= 0) {
            return;
        }
        n_ff = n;
        mul_dense[(size_t) il].assign(data, data + n);
    }

    const float * get_mul_dense(int32_t il, int32_t * n_ff_out) const {
        if (n_ff_out) {
            *n_ff_out = 0;
        }
        if (il < 0 || il >= (int32_t) mul_dense.size() || mul_dense[(size_t) il].empty()) {
            return nullptr;
        }
        if (n_ff_out) {
            *n_ff_out = (int32_t) mul_dense[(size_t) il].size();
        }
        return mul_dense[(size_t) il].data();
    }

    void set_mul_moe(int32_t il, int32_t expert, int32_t channel, float factor) {
        if (il < 0 || il >= (int32_t) mul_moe.size()) {
            return;
        }
        auto & slots = mul_moe[(size_t) il];
        for (auto & s : slots) {
            if (s.expert == expert && s.channel == channel) {
                s.factor *= factor;
                return;
            }
        }
        if ((int) slots.size() >= MUL_MOE_SLOTS) {
            return;
        }
        slots.push_back({expert, channel, factor});
    }

    const std::vector<mul_moe_slot> * get_mul_moe(int32_t il) const {
        if (il < 0 || il >= (int32_t) mul_moe.size() || mul_moe[(size_t) il].empty()) {
            return nullptr;
        }
        return &mul_moe[(size_t) il];
    }
};
