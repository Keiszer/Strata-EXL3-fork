#include "strata/core/native_head.hpp"
#include "strata/core/weights.hpp"
#include "strata/core/on_device.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/safetensors.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/platform/memory.hpp"

#include <cuda_runtime.h>
#include <climits>
#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>

namespace strata::core {

NativeHead::~NativeHead() {
    unload();
}

void NativeHead::unload() {
    const OnDevice on(device_);
    if (weights_ && owns_weights_) strata::kernels::native_q6_k_unpack(weights_);
    if (scratch_) cudaFree(scratch_);
    if (weights_ && owns_weights_) cudaFree(weights_);
    scratch_ = nullptr;
    weights_ = nullptr;
    bytes_ = 0; n_in_ = n_out_ = 0; type_ = device_ = -1; owns_weights_ = true;
}

bool NativeHead::bind(const WeightRef& w, std::string& err) {
    if (loaded() || !w.native_data || !strata::kernels::native_mmvq_supported(w.native_type) ||
        w.ne0 <= 0 || w.ne0 > INT_MAX || w.ne0 % 256 || w.ne1 <= 0 || w.ne1 > INT_MAX) {
        err = "native head: cannot bind the loaded output projection";
        return false;
    }
    if (cudaGetDevice(&device_) != cudaSuccess ||
        cudaMalloc(&scratch_, strata::kernels::native_q8_1_bytes((int) w.ne0, 1)) != cudaSuccess) {
        err = "native head: activation scratch allocation failed";
        return false;
    }
    weights_ = const_cast<void*>(w.native_data);
    type_ = w.native_type; n_in_ = (int) w.ne0; n_out_ = (int) w.ne1;
    bytes_ = strata::kernels::native_mmvq_weight_bytes(type_, n_in_, n_out_);
    owns_weights_ = false;
    return true;
}

bool NativeHead::load(const std::vector<std::string>& shards, int64_t n_in, int64_t n_out, std::string& err) {
    if (loaded()) { err = "native head is already loaded"; return false; }
    if (n_in <= 0 || n_out <= 0 || n_in > INT_MAX || n_out > INT_MAX || n_in % 256) {
        err = "native head requires positive int32 dimensions and whole 256-value rows";
        return false;
    }
    try {
        // The architecture is the metadata shard's; output.weight comes from whichever shard holds it (shard 2
        // of Unsloth's UD-Q4_K_XL, whose shard 1 holds no tensor).  GgufModel refuses a duplicate across shards.
        const strata::GgufModel model(shards);
        err = strata::check_engine_architecture(model.meta());
        if (!err.empty()) return false;
        size_t at = 0;
        const strata::TensorInfo* tensor = model.find("output.weight", &at);
        const strata::GgufFile& gguf = model.shard(at);
        if (!tensor || !strata::kernels::native_mmvq_supported((int) tensor->type) || tensor->shape.size() != 2 ||
            tensor->shape[0] != (uint64_t) n_in || tensor->shape[1] != (uint64_t) n_out) {
            err = "native head: expected a natively supported output.weight with the canonical head dimensions";
            return false;
        }
        const uint64_t bytes = strata::kernels::native_mmvq_weight_bytes((int) tensor->type, (int) n_in, (int) n_out);
        const uint64_t payload = gguf.file_size() - gguf.data_start();
        if (tensor->offset > payload || bytes > payload - tensor->offset) {
            err = "native head: truncated output.weight payload";
            return false;
        }
        void* weights = nullptr;
        void* scratch = nullptr;
        cudaError_t status = cudaMalloc(&weights, bytes);
        if (status == cudaSuccess)
            status = cudaMalloc(&scratch, strata::kernels::native_q8_1_bytes((int) n_in, 1));
        strata::platform::advise_willneed(gguf.tensor_data(*tensor), bytes);
        if (status == cudaSuccess)
            status = cudaMemcpy(weights, gguf.tensor_data(*tensor), bytes, cudaMemcpyHostToDevice);
        if (status != cudaSuccess) {
            if (scratch) cudaFree(scratch);
            if (weights) cudaFree(weights);
            err = std::string("native head upload: ") + cudaGetErrorString(status);
            return false;
        }
        weights_ = weights;
        { int d = -1; if (cudaGetDevice(&d) == cudaSuccess) device_ = d; }
        scratch_ = scratch;
        bytes_ = bytes;
        n_in_ = (int) n_in;
        n_out_ = (int) n_out;
        type_ = (int) tensor->type;
        if (type_ == 14 && strata::kernels::native_q6_k_packed_enabled())   // STRATA_Q6_PACKED=1
            strata::kernels::native_q6_k_pack(weights_, n_in_, n_out_, "output head");
        return true;
    } catch (const std::exception& error) {
        err = std::string("native head: ") + error.what();
        return false;
    }
}

bool NativeHead::run(const float* mixed, float* logits, void* stream, std::string& err) const {
    if (!loaded() || !mixed || !logits || !stream) {
        err = "native head requires loaded weights, device buffers and an explicit stream";
        return false;
    }
    try {
        if (type_ == 13) {
            strata::kernels::native_q5_k_f32(weights_, mixed, scratch_, logits, n_in_, n_out_, 1, stream);
        } else {
            strata::kernels::native_quantize_q8_1(mixed, scratch_, n_in_, 1, stream);
            strata::kernels::native_mmvq(type_, weights_, scratch_, logits, n_in_, n_out_, 1, stream);
        }
    } catch (const std::exception& error) {
        err = std::string("native head launch: ") + error.what();
        return false;
    }
    const cudaError_t status = cudaPeekAtLastError();
    if (status != cudaSuccess) {
        err = std::string("native head launch: ") + cudaGetErrorString(status);
        return false;
    }
    return true;
}

// ================================ plan v0.3 P6: THE NATIVE EMBEDDING ================================

namespace {
const NativeEmbed* g_embed = nullptr;
}
void set_native_embed(const NativeEmbed* e) { g_embed = e; }
const NativeEmbed* native_embed() { return g_embed; }

NativeEmbed::~NativeEmbed() {
    if (host_) cudaFreeHost(host_);
    else if (dev_) cudaFree(const_cast<void*>(dev_));   // the VRAM fallback below
}

bool NativeEmbed::load(const std::vector<std::string>& shards, int64_t n_embd, int64_t n_vocab, std::string& err) {
    try {
        const strata::GgufModel model(shards);
        // --embd-gguf's one-tensor file (tools/embd_bf16_pack.py) says "strata-embd": only its tensor is checked
        const strata::MetaValue* arch = model.meta().get("general.architecture");
        err = arch != nullptr && arch->s == "strata-embd" ? std::string() : strata::check_engine_architecture(model.meta());
        if (!err.empty()) { err = "native embedding: " + err; return false; }
        size_t at = 0;
        const strata::TensorInfo* t = model.find("token_embd.weight", &at);
        const strata::GgufFile& gguf = model.shard(at);
        if (!t || t->shape.size() != 2 || t->shape[0] != (uint64_t) n_embd || t->shape[1] != (uint64_t) n_vocab ||
            !strata::kernels::embed_type_supported((int) t->type) || n_embd % 256) {
            err = "native embedding: token_embd.weight is absent, of another shape, or of a type without a GPU "
                  "dequantizer";
            return false;
        }
        row_ = strata::kernels::iq_row_bytes((int) t->type, n_embd);
        bytes_ = (uint64_t) row_ * (uint64_t) n_vocab;
        // the table is copied out of the mapping below: a truncated shard must be an error, not a read past EOF
        if (!model.in_bounds(*t, at) || strata::tensor_payload_bytes(*t) != bytes_) {
            err = "native embedding: token_embd.weight's payload is truncated or not " + std::to_string(bytes_) +
                  " B (" + gguf.path() + ")";
            bytes_ = 0;
            return false;
        }
        strata::platform::advise_willneed(gguf.tensor_data(*t), bytes_);   // copied out of the mapping below
        cudaError_t host_err = cudaHostAlloc(&host_, bytes_, cudaHostAllocMapped | cudaHostAllocPortable);
        if (host_err != cudaSuccess) {
            // Under WSL2 the driver's pinned/mapped host budget (~1 GiB) can be spent by the GPU contexts
            // themselves (three cards). The table is only gathered from, so keep it in the current device's VRAM
            // instead: it costs its size there and reads faster than over PCIe.
            cudaGetLastError();
            host_ = nullptr;
            void* d = nullptr;
            if (cudaMalloc(&d, bytes_) != cudaSuccess ||
                cudaMemcpy(d, gguf.tensor_data(*t), bytes_, cudaMemcpyHostToDevice) != cudaSuccess) {
                if (d) cudaFree(d);
                cudaGetLastError();
                err = "native embedding: cannot pin " + std::to_string(bytes_ >> 20) + " MiB: " +
                      cudaGetErrorString(host_err) + ", nor place it in VRAM";
                return false;
            }
            std::fprintf(stderr, "strata: native embedding: cannot pin %llu MiB, kept in VRAM instead\n",
                         (unsigned long long) (bytes_ >> 20));
            dev_ = d;
        } else {
            std::memcpy(host_, gguf.tensor_data(*t), bytes_);
            void* d = nullptr;
#if defined(STRATA_USE_HIP)
            // #325: the Windows HIP stack can refuse the device alias of a mapped allocation (and, when it gives
            // one, it is the host address itself - unified addressing; kernels read it correctly there, a
            // device-to-device copy into it does not land: tests/hip/mapped_alias). The table is only gathered from,
            // so without an alias it goes into VRAM like the unpinnable case above, instead of failing the start.
            if (cudaHostGetDevicePointer(&d, host_, 0) != cudaSuccess || d == nullptr) {
                cudaGetLastError();
                d = nullptr;
                if (cudaMalloc(&d, bytes_) != cudaSuccess ||
                    cudaMemcpy(d, gguf.tensor_data(*t), bytes_, cudaMemcpyHostToDevice) != cudaSuccess) {
                    if (d) cudaFree(d);
                    cudaGetLastError();
                    err = "native embedding: no device alias for the mapped table, and no VRAM to copy it into";
                    return false;
                }
                cudaFreeHost(host_);   // the destructor frees dev_ when host_ is null
                host_ = nullptr;
                std::fprintf(stderr, "strata: native embedding: no device alias for the mapped table, kept in VRAM\n");
            }
#else
            if (cudaHostGetDevicePointer(&d, host_, 0) != cudaSuccess) {
                err = "native embedding: no device alias for the mapped table";
                return false;
            }
#endif
            dev_ = d;
        }
        type_ = (int) t->type;
        n_embd_ = n_embd;
        n_vocab_ = n_vocab;
        return true;
    } catch (const std::exception& e) {
        err = std::string("native embedding: ") + e.what();
        return false;
    }
}

// The EXL3 checkpoint's token embedding (opt-in: STRATA_EXL3_EMB=host|auto / --embd-host in generate).
// HF stores it [n_vocab, n_embd] BF16 row-major; that is already the engine's memory image (ggml spells
// the same shape [n_embd, n_vocab] - load() above validates that order; the bytes are identical), so the
// rows are copied out unchanged and read with type 30 (BF16). Measured on the 2.5 bpw Coder-pruned
// model: 248320 x 2560 BF16 = 1184 MiB pinned, about 16.8 expert slots/layer at 1.50 MiB per slot freed.
bool NativeEmbed::load_safetensors(const std::vector<std::string>& shards, int64_t n_embd, int64_t n_vocab,
                                   std::string& err) {
    if (n_embd <= 0 || n_vocab <= 0 || n_embd % 256) {
        err = "native embedding: safetensors embedding requires positive dimensions and whole 256-value rows";
        return false;
    }
    try {
        const uint64_t want = (uint64_t) n_vocab * (uint64_t) n_embd * 2;
        for (const std::string& path : shards) {
            // A shard that cannot be opened or parsed (a stray *.safetensors beside the checkpoint) must
            // not abort a load whose tensor sits in a good shard: fail only when it is in none of them.
            std::unique_ptr<strata::SafetensorsFile> sf;
            try {
                sf = std::make_unique<strata::SafetensorsFile>(path);
            } catch (const std::exception&) {
                continue;
            }
            const strata::StTensor* t = sf->find("model.language_model.embed_tokens.weight");
            if (t == nullptr) continue;
            if (t->shape.size() != 2 || t->shape[0] != n_vocab || t->shape[1] != n_embd || t->dtype != "BF16" ||
                t->nbytes() != want) {
                err = "native embedding: model.language_model.embed_tokens.weight is not BF16 [n_vocab, n_embd]";
                return false;
            }
            row_ = (size_t) n_embd * 2;
            bytes_ = want;
            const uint8_t* src = sf->data(*t);   // copied out of the mapping below, before sf closes
            strata::platform::advise_willneed(src, bytes_);   // copied out of the mapping below
            cudaError_t host_err = cudaHostAlloc(&host_, bytes_, cudaHostAllocMapped | cudaHostAllocPortable);
            if (host_err != cudaSuccess) {
                // Under WSL2 the driver's pinned/mapped host budget (~1 GiB) can be spent by the GPU contexts
                // themselves (three cards). The table is only gathered from, so keep it in the current device's VRAM
                // instead: it costs its size there and reads faster than over PCIe.
                cudaGetLastError();
                host_ = nullptr;
                void* d = nullptr;
                if (cudaMalloc(&d, bytes_) != cudaSuccess ||
                    cudaMemcpy(d, src, bytes_, cudaMemcpyHostToDevice) != cudaSuccess) {
                    if (d) cudaFree(d);
                    cudaGetLastError();
                    err = "native embedding: cannot pin " + std::to_string(bytes_ >> 20) + " MiB: " +
                          cudaGetErrorString(host_err) + ", nor place it in VRAM";
                    return false;
                }
                std::fprintf(stderr, "strata: native embedding: cannot pin %llu MiB, kept in VRAM instead\n",
                             (unsigned long long) (bytes_ >> 20));
                dev_ = d;
            } else {
                std::memcpy(host_, src, bytes_);
                void* d = nullptr;
#if defined(STRATA_USE_HIP)
                // #325: the Windows HIP stack can refuse the device alias of a mapped allocation (and, when it gives
                // one, it is the host address itself - unified addressing; kernels read it correctly there, a
                // device-to-device copy into it does not land: tests/hip/mapped_alias). The table is only gathered from,
                // so without an alias it goes into VRAM like the unpinnable case above, instead of failing the start.
                if (cudaHostGetDevicePointer(&d, host_, 0) != cudaSuccess || d == nullptr) {
                    cudaGetLastError();
                    d = nullptr;
                    if (cudaMalloc(&d, bytes_) != cudaSuccess ||
                        cudaMemcpy(d, src, bytes_, cudaMemcpyHostToDevice) != cudaSuccess) {
                        if (d) cudaFree(d);
                        cudaGetLastError();
                        err = "native embedding: no device alias for the mapped table, and no VRAM to copy it into";
                        // The auto caller continues with the VRAM table: do not hold the pinned table (~1.2 GiB).
                        cudaFreeHost(host_); host_ = nullptr; dev_ = nullptr; bytes_ = 0;
                        return false;
                    }
                    cudaFreeHost(host_);   // the destructor frees dev_ when host_ is null
                    host_ = nullptr;
                    std::fprintf(stderr, "strata: native embedding: no device alias for the mapped table, kept in VRAM\n");
                }
#else
                if (cudaHostGetDevicePointer(&d, host_, 0) != cudaSuccess) {
                    cudaGetLastError();
                    err = "native embedding: no device alias for the mapped table";
                    // The auto caller continues with the VRAM table: do not hold the pinned table (~1.2 GiB).
                    cudaFreeHost(host_); host_ = nullptr; dev_ = nullptr; bytes_ = 0;
                    return false;
                }
#endif
                dev_ = d;
            }
            type_ = 30;   // BF16 (the ggml type id iq_embed_rows / iq_dequant_f32 read)
            n_embd_ = n_embd;
            n_vocab_ = n_vocab;
            return true;
        }
        err = "native embedding: model.language_model.embed_tokens.weight absent from the safetensors shards";
        return false;
    } catch (const std::exception& e) {
        err = std::string("native embedding: ") + e.what();
        return false;
    }
}

void NativeEmbed::gather_dev(const int32_t* tokens, int64_t n_tok, float* out, void* stream) const {
    strata::kernels::iq_embed_rows(type_, dev_, row_, tokens, n_tok, n_embd_, out, stream);
}

void NativeEmbed::gather_one(int64_t token, float* out, void* stream) const {
    strata::kernels::iq_dequant_f32(type_, (const uint8_t*) dev_ + (size_t) token * row_, n_embd_, out, stream);
}

}  // namespace strata::core
