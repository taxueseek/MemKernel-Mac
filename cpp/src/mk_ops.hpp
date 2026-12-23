#pragma once

#include "mk_llm.hpp"
#include "mk_store.hpp"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace mk {

struct Turn { int32_t day = 1; std::string user, assistant, tool; int32_t ref = 0; };

struct OpsConfig {
    int32_t evict_chunk = 6, k_ctx = 28;
    bool include_core_in_ctx = true;
    int32_t extract_max_tokens = 1024;
    bool tool_extract_enabled = true;
    int32_t tool_extract_max_tokens = 512;
    bool tool_fallback_raw = true, sleep_enabled = true;
    int32_t sleep_max_clusters = 12, sleep_max_tokens = 768;
    bool update_style_focus = true, provenance_check = true, provenance_fallback_episodic = true, residual_audit_enabled = true;
    double residual_cov_threshold = 0.65, residual_uncovered_ratio = 0.55;
    std::string model;
};

extern const char * const kExtractSys;
extern const char * const kToolExtractSys;
extern const char * const kSleepSys;
extern const char * const kStyleSys;

const nlohmann::json & micro_batch_schema();
const nlohmann::json & tool_schema();
const nlohmann::json & sleep_schema();
std::pair<bool, std::vector<std::string>> check_hard_literal_provenance(const std::string & fact, const std::vector<std::string> & source_texts);

struct ToolIngestResult { std::vector<uint16_t> chunk_ids, fact_ids; int32_t fabricated_rejected = 0; };

struct MicroBatchResult {
    std::vector<std::vector<uint16_t>> per_turn_ids;
    int32_t n_ops = 0, fabricated_rejected = 0, lock_blocked = 0, audit_triggered = 0, audit_ops_added = 0;
    bool parse_ok = true;
};

struct SleepResult {
    int32_t day = 1;
    double pressure_before = 0.0, pressure_after = 0.0;
    bool reached_low_water = true;
    int32_t n_clusters = 0, commits = 0, rollbacks = 0, ops_applied = 0, ops_rejected = 0, evicted = 0;
    std::vector<std::pair<uint16_t, std::vector<uint16_t>>> lineage;
};

class ToolChannelIngestor {
public:
    ToolChannelIngestor(std::shared_ptr<LLMClient> llm, const OpsConfig & cfg = {});
    ToolIngestResult ingest(Store & store, const Turn & turn, const std::string & session_id = "", const std::vector<Turn> & prior_context = {});
private:
    std::shared_ptr<LLMClient> llm_;
    OpsConfig cfg_;
};

class MicroBatchUpdater {
public:
    MicroBatchUpdater(std::shared_ptr<LLMClient> llm, const OpsConfig & cfg = {});
    const OpsConfig & config() const { return cfg_; }
    ToolChannelIngestor & tool_ingestor() { return tool_ingestor_; }
    MicroBatchResult process(Store & store, const std::vector<Turn> & turns, const std::string & session_id = "", const std::vector<Turn> & prev_turns = {});
private:
    std::shared_ptr<LLMClient> llm_;
    OpsConfig cfg_;
    ToolChannelIngestor tool_ingestor_;
};

class NightlyConsolidator {
public:
    NightlyConsolidator(std::shared_ptr<LLMClient> llm, const OpsConfig & cfg = {});
    const OpsConfig & config() const { return cfg_; }
    SleepResult sleep(Store & store, std::optional<int32_t> day = std::nullopt, const std::vector<std::string> & recent_user_notes = {}, const std::string & session_id = "");
private:
    std::shared_ptr<LLMClient> llm_;
    OpsConfig cfg_;
};

}  // namespace mk
