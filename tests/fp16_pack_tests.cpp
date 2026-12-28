// The FP16 pack loader and the planning that needs no GPU.

#include "provider/cuda/fp16_pack.hpp"

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

using namespace nvcr::cuda;

void require(bool condition, const std::string& what) {
    if (condition) return;
    std::cerr << "FAILED: " << what << '\n';
    std::exit(1);
}

// input a [4] -> unshuffle 2 -> [16] * q -> conv with b [2] -> [8] = middle -> shuffle 2 -> [2] = out
const std::string valid = R"({"format":"nvcr.fp16-pack.v3","data_bytes":512,
"kernels":[{"entry":"conv","code":[0,4],"shared_bytes":64,"warps":4,"block_rows":128,"block_columns":128}],
"programs":[{"name":"stage",
"tensors":[{"name":"a","channels":4},{"name":"q","channels":16},{"name":"b","channels":2},{"name":"cells","channels":16},
{"name":"scaled","channels":16},{"name":"middle","channels":8},{"name":"out","channels":2}],
"inputs":[0,1,2],"outputs":[5,6],
"steps":[{"op":"unshuffle","inputs":[0],"output":3,"factor":2},{"op":"scale","inputs":[3,1],"output":4},
{"op":"conv","inputs":[4,2],"output":5,"scaled":0,"weights":[64,288],"bias":[384,16],"kernel":0},
{"op":"shuffle","inputs":[5],"output":6,"factor":2,"clamped":1}]}]})";

std::filesystem::path write_pack(const std::string& header, std::size_t data_bytes = 512, char first = 'N') {
    const auto path = std::filesystem::temp_directory_path() / "nvcr_fp16_pack_test.fp16";
    std::ofstream file(path, std::ios::binary);
    const std::uint64_t size = header.size();
    file << first << "VCRF16\n";
    file.write(reinterpret_cast<const char*>(&size), sizeof(size));
    file << header << std::string((64U - (16U + header.size()) % 64U) % 64U, '\0') << std::string(data_bytes, '\0');
    return path;
}

void rejects(const std::string& from, const std::string& to, const std::string& why) {
    auto changed = valid;
    const auto at = changed.find(from);
    require(at != std::string::npos, "test case '" + why + "' changes nothing");
    changed.replace(at, from.size(), to);
    require(!Fp16Pack::load(write_pack(changed)), "accepted " + why);
}

}  // namespace

int main() {
    auto loaded = Fp16Pack::load(write_pack(valid));
    require(static_cast<bool>(loaded), loaded ? "" : loaded.error().describe());
    const auto& program = loaded.value().programs.at(0);
    require(program.steps.size() == 4U && program.steps[2].inputs.size() == 2U, "steps are read");

    require(!Fp16Pack::load("/nonexistent/pack.fp16"), "accepted a missing file");
    require(!Fp16Pack::load(write_pack(valid, 512, 'X')), "accepted a file that is not a pack");
    require(!Fp16Pack::load(write_pack(valid, 448)), "accepted a truncated file");
    rejects("fp16-pack.v3", "fp16-pack.v5", "another format version");
    for (const std::string other : {"pack.v1", "pack.v2", "pack.v4"}) {
        auto changed = valid;
        require(static_cast<bool>(Fp16Pack::load(write_pack(changed.replace(changed.find("pack.v3"), 7, other)))), other + " is read");
    }
    rejects("[0,4]", "[0,4096]", "kernel code outside the file");
    rejects("[64,288]", "[400,288]", "weights that run past the file");
    rejects("[64,288]", "[72,288]", "misaligned weights");
    rejects("[64,288]", "[64,256]", "too few weights");
    rejects("\"kernel\":0", "\"kernel\":1", "an unknown kernel");
    rejects("\"output\":3", "\"output\":9", "a tensor that does not exist");
    const auto tables = valid.find("\"tensors\"");
    rejects(valid.substr(tables, valid.find("\"steps\"") - tables), R"("tensors":[],"inputs":[],"outputs":[],)", "steps without tensors");
    rejects("\"inputs\":[3,1],\"output\":4", "\"inputs\":[5,1],\"output\":4", "a step that reads ahead");
    rejects("\"output\":6", "\"output\":5", "two steps writing one tensor");
    rejects("\"inputs\":[3,1]", "\"inputs\":[1,3]", "a scale that is not an input");
    rejects("\"op\":\"scale\"", "\"op\":\"divide\"", "an unknown step");
    rejects("\"factor\":2,\"clamped\"", "\"factor\":4,\"clamped\"", "a factor without a kernel");
    rejects("\"name\":\"b\",\"channels\":2", "\"name\":\"b\",\"channels\":3", "a layer that does not match its inputs");
    rejects("\"inputs\":[4,2]", "\"inputs\":[4,2,2]", "a convolution of three tensors");
    rejects("\"name\":\"b\",\"channels\":2", "\"name\":\"b\",\"channels\":2,\"type\":\"int32\"", "a convolution of integers");
    rejects("\"name\":\"b\",\"channels\":2", "\"name\":\"b\",\"channels\":2,\"type\":\"int64\"", "an unknown type");
    rejects("{\"op\":\"unshuffle\",\"inputs\":[0],\"output\":3,\"factor\":2}", "{\"op\":\"real\",\"inputs\":[0],\"output\":3,\"shift\":14}",
            "a conversion from integers that reads halves");

    // An encoder's choices: of 8 values the 2 in the active group, or an update of all of them.
    const std::string choices = R"({"format":"nvcr.fp16-pack.v3","data_bytes":0,"kernels":[],"programs":[{"name":"choices",
"tensors":[{"name":"y","channels":8},{"name":"step","channels":1,"type":"int32"},{"name":"means","channels":2,"type":"int32"},
{"name":"indexes","channels":2,"type":"int32"},{"name":"all","channels":8,"type":"int32"},{"name":"some","channels":2,"type":"int32"},
{"name":"first","channels":8,"type":"int32"},{"name":"second","channels":8,"type":"int32"},{"name":"frame","channels":3,"type":"int32"},
{"name":"luma","channels":1,"type":"uint8"}],
"inputs":[0,1,2,3,4,8],"outputs":[5,6,7,9],
"steps":[{"op":"choose","inputs":[0,1,2,3],"output":5,"shift":14,"groups":[0,1,2,3],"skipped":255},
{"op":"update","inputs":[0,1,4,4],"output":6,"shift":14,"groups":[0,1,2,3],"skipped":255},
{"op":"update","inputs":[0,4,4,4,6],"output":7,"shift":14,"groups":[3,2,1,0],"skipped":255},
{"op":"bytes","inputs":[8],"output":9,"first":0,"factor":1,"centered":1,"nearest":1,"shift":14}]}]})";
    const auto accepts = [&](const std::string& from, const std::string& to) {
        auto changed = choices;
        const auto at = changed.find(from);
        require(at != std::string::npos, "a choice test changes nothing");
        return static_cast<bool>(Fp16Pack::load(write_pack(changed.replace(at, from.size(), to), 0)));
    };
    require(accepts("choices", "choices"), "choices are read");
    require(!accepts("\"inputs\":[0,1,2,3],", "\"inputs\":[0,2,2,3],"), "accepted steps of a part of the channels");
    require(!accepts("\"inputs\":[0,1,2,3],", "\"inputs\":[0,1,4,3],"), "accepted means for more channels than are chosen");
    require(!accepts("\"inputs\":[0,1,2,3],", "\"inputs\":[0,1,2,3,3],"), "accepted a choice that starts from another one");
    require(!accepts("\"groups\":[0,1,2,3]", "\"groups\":[0,1,2,4]"), "accepted a group that does not exist");
    require(!accepts("\"inputs\":[0,1,4,4]", "\"inputs\":[0,1,4]"), "accepted an update without indexes");
    require(!accepts("\"inputs\":[8]", "\"inputs\":[4]"), "accepted a picture of eight channels");
    require(!accepts(",\"shift\":14}]", "}]"), "accepted a picture of integers without their unit");

    // A native stage: a latent from its symbols, cropped, and what the next step codes with.
    const std::string native = R"({"format":"nvcr.fp16-pack.v4","data_bytes":64,"kernels":[],"programs":[{"name":"native",
"tensors":[{"name":"symbols","channels":2,"type":"int32"},{"name":"means","channels":2,"type":"int32"},
{"name":"before","channels":8,"type":"int32"},{"name":"steps","channels":8,"type":"int32"},{"name":"like","channels":1,"type":"int32"},
{"name":"next","channels":8,"type":"int32"},{"name":"latent","channels":8},{"name":"small","channels":8},
{"name":"mean","channels":2,"type":"int32"},{"name":"index","channels":4,"type":"int32"}],
"inputs":[0,1,2,3,4],"outputs":[5,7,8,9],
"steps":[{"op":"restore","inputs":[0,1],"output":5,"shift":14,"groups":[0,1,2,3]},
{"op":"restore","inputs":[0,1,2,3],"output":6,"shift":14,"groups":[3,2,1,0]},
{"op":"crop","inputs":[6,4],"output":7},
{"op":"fixed","inputs":[7],"output":8,"shift":14,"first":0,"groups":[0,1,2,3],"least":-8},
{"op":"index","inputs":[7],"output":9,"shift":14,"first":4,"edges":[0,16],"threshold":0,"skipped":255}]}]})";
    const auto reads = [&](const std::string& from, const std::string& to) {
        auto changed = native;
        const auto at = changed.find(from);
        require(at != std::string::npos, "a native test changes nothing");
        return Fp16Pack::load(write_pack(changed.replace(at, from.size(), to), 64));
    };
    const auto stage = reads("native", "native");
    require(static_cast<bool>(stage), stage ? "" : stage.error().describe());
    require(!reads("\"inputs\":[0,1],\"output\":5", "\"inputs\":[0,2],\"output\":5"), "accepted means for other channels than the symbols");
    require(!reads("\"inputs\":[0,1,2,3],\"output\":6", "\"inputs\":[0,1,0,3],\"output\":6"), "accepted a part of a latent as the one before");
    require(!reads("\"groups\":[3,2,1,0]", "\"groups\":[3,2,1,4]"), "accepted a group beyond the fourth");
    require(!reads("\"inputs\":[7],\"output\":8", "\"inputs\":[5],\"output\":8"), "accepted integers to round");
    require(!reads("\"first\":4", "\"first\":5"), "accepted scales that do not exist");
    require(!reads("\"first\":0,\"groups\":[0,1,2,3]", "\"first\":2,\"groups\":[0,1,2,3]"), "accepted a group that does not exist");
    require(!reads("\"edges\":[0,16]", "\"edges\":[0,128]"), "accepted edges outside the file");
    require(!reads("\"edges\":[0,16]", "\"edges\":[0,15]"), "accepted a part of an edge");
    require(!reads("\"inputs\":[6,4]", "\"inputs\":[6,6]"), "accepted halves for a size");
    {
        const auto& crops = stage.value().programs.at(0);
        const std::vector<std::size_t> cropped{2};
        const auto to = [&](Extent like) {
            return infer_extents(crops, cropped, std::vector<GivenExtent>{{6, {8, 12}}, {4, like}});
        };
        require(to({7, 9}) && to({7, 9}).value()[7] == Extent{7, 9}, "a crop takes the other tensor's size");
        require(!to({9, 9}), "accepted a crop to a larger size");
    }

    // Running a part: from the start to `middle`, and from there on.
    const auto id = [&](const char* name) { return program.find(name); };
    require(id("nothing") == program.tensor_names.size(), "unknown names are reported");
    const std::vector<std::size_t> given{id("a"), id("q"), id("b")}, half{id("middle")}, all{id("out")};
    auto steps = needed_steps(program, given, half);
    require(steps && steps.value() == std::vector<std::size_t>{0, 1, 2}, "the first part stops at the wanted tensor");
    steps = needed_steps(program, half, all);
    require(steps && steps.value() == std::vector<std::size_t>{3}, "the second part starts from the given tensor");
    require(!needed_steps(program, std::vector<std::size_t>{id("a")}, half), "accepted a missing input");

    steps = needed_steps(program, given, all);
    auto sizes = [&](Extent a, Extent q, Extent b) {
        const std::vector<GivenExtent> extents{{id("a"), a}, {id("q"), q}, {id("b"), b}};
        return infer_extents(program, steps.value(), extents);
    };
    auto extents = sizes({6, 10}, {1, 1}, {3, 5});
    require(extents && extents.value()[id("middle")] == Extent{3, 5} && extents.value()[id("out")] == Extent{6, 10},
            "sizes follow the steps");
    require(!sizes({6, 9}, {1, 1}, {3, 4}), "accepted a size the unshuffle cannot divide");
    require(!sizes({6, 10}, {3, 5}, {3, 5}), "accepted factors with positions");
    require(!sizes({6, 10}, {1, 1}, {3, 4}), "accepted two inputs of different sizes");
    std::filesystem::remove(std::filesystem::temp_directory_path() / "nvcr_fp16_pack_test.fp16");
    std::cout << "FP16 pack tests passed\n";
}
