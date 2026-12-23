// Registers a codec with delayed output for the C interface tests.

#include "test_codec/test_codec.hpp"
#include "test_provider/test_provider.hpp"

#include <nvcr/nvcr.hpp>

namespace {

class DelayedCodecAdapter final : public nvcr::codec::ICodecAdapter {
public:
    [[nodiscard]] nvcr::codec::CodecDescriptor descriptor() const override {
        return {"delayed-test-codec", "Delayed Test Codec", 1};
    }
    [[nodiscard]] nvcr::codec::CodecCapabilities capabilities() const override {
        return nvcr::test_support::make_test_codec_adapter()->capabilities();
    }
    [[nodiscard]] nvcr::codec::OptionSchema encoder_options() const override { return {}; }
    [[nodiscard]] nvcr::codec::OptionSchema decoder_options() const override { return {}; }
    [[nodiscard]] nvcr::Result<nvcr::codec::Sessions> create_sessions(
        const nvcr::RuntimeConfiguration&,
        std::shared_ptr<nvcr::provider::experimental::IProviderSession>) override {
        nvcr::codec::Sessions sessions;
        sessions.encoder = nvcr::test_support::make_test_encoder_session(2U);
        sessions.decoder = nvcr::test_support::make_test_decoder_session();
        return sessions;
    }
};

}  // namespace

extern "C" void register_delayed_test_codec(void) {
    nvcr::test_support::register_test_provider();
    const DelayedCodecAdapter adapter;
    nvcr::runtime::Registry::instance().register_codec(
        {adapter.descriptor(), adapter.capabilities(), {}, {},
         [] { return std::make_unique<DelayedCodecAdapter>(); }});
}
