#ifndef AURORA_TEXTURE_HPP
#define AURORA_TEXTURE_HPP

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string_view>
#include <variant>
#include <vector>

namespace aurora::texture {

/// Wildcard hash values used by the replacement filename convention ("$" fields).
inline constexpr uint64_t kWildcardTextureHash = 0xFFFFFFFFFFFFFFFFull;
inline constexpr uint64_t kWildcardTlutHash = 0xFFFFFFFFFFFFFFFEull;

struct TextureSourceKey {
  uint64_t textureHash = 0;
  uint64_t tlutHash = 0;
  uint32_t width = 0;
  uint32_t height = 0;
  uint32_t format = 0;
  bool hasTlut = false;

  bool operator==(const TextureSourceKey&) const = default;
};

struct TexturePointerKey {
  const void* data = nullptr;

  bool operator==(const TexturePointerKey&) const = default;
};

using ReplacementKey = std::variant<TexturePointerKey, TextureSourceKey>;

struct RawTextureReplacement {
  std::span<const uint8_t> bytes;
  uint32_t width = 0;
  uint32_t height = 0;
  uint32_t mipCount = 1;
  uint32_t gxFormat = 0;
  std::string_view label = {};
};

struct ReplacementOptions {
  int32_t priority = 0;
};

struct ReplacementRegistration {
  uint64_t id = 0;
  ReplacementKey key;
};

struct ReplacementGroup {
  std::vector<ReplacementRegistration> registrations;
};

/// Parses a replacement filename of the form "tex1_{w}x{h}[_m]_{texhash}[_{tluthash}]_{fmt}[_arb].dds|.png"
/// into the source key it addresses. Hash fields may be "$" (see the wildcard constants above).
/// Returns nullopt if the filename is invalid.
std::optional<TextureSourceKey> parse_replacement_filename(std::string_view filename) noexcept;

/// Callback source for replacement files that do not live on the filesystem.
///
/// read() loads the entire encoded file at `path` into outBytes, returning false if the file is
/// unavailable. It must be thread safe: it is invoked lazily from Aurora worker threads without
/// internal registry locks held. `userData` must remain valid until unregistration returns;
/// unregistration may wait for one in-flight read callback to finish.
///
/// The callback must not call back into aurora::texture.
struct VirtualFileSource {
  bool (*read)(void* userData, const char* path, std::vector<uint8_t>& outBytes) = nullptr;
  void* userData = nullptr;
};

/// Registers an encoded (.dds/.png) replacement served through callbacks instead of the filesystem.
/// `path` is a relative '/'-separated virtual path whose final component follows the replacement
/// filename convention and determines the key. Mip sidecars are probed lazily by deriving
/// "{stem}_mipN{ext}" from `path` and calling source.read for each level until it returns false.
///
/// Returns ID 0 (invalid) if the filename does not parse or source.read is null.
ReplacementRegistration register_virtual_replacement(std::string_view path, VirtualFileSource source,
                                                     ReplacementOptions options = {});

ReplacementRegistration register_replacement(ReplacementKey key, RawTextureReplacement replacement,
                                             ReplacementOptions options = {});
void unregister_replacement(const ReplacementRegistration& registration);
void unregister_replacements(std::span<const ReplacementRegistration> registrations);
void unregister_replacements(const ReplacementGroup& group);
void unregister_replacements(const ReplacementKey& key);
void clear_replacements();

ReplacementGroup load_replacement_directory(const std::filesystem::path& root, ReplacementOptions options = {});
void reload_replacement_directory(const std::filesystem::path& root, ReplacementGroup& group,
                                  ReplacementOptions options = {});

bool has_replacement(const GXTexObj* obj, const GXTlutObj* tlut = nullptr);

/// Watches textures as they are resolved, so a program can make replacements from the texture's own picture
/// (e.g. repaint part of it). While an observer is set, source keys are built for every texture resolved and
/// `wants` is asked with each; for a key it wants, `decoded` gets the base level as RGBA8 (width * height * 4
/// bytes) and may register a replacement for that key right away: the lookup that follows finds it. Both run on
/// whichever thread resolves textures, without Aurora's registry lock held: they must be thread safe and may only
/// call register_replacement / unregister_replacement(s) of aurora::texture. A null `wants` removes the observer.
struct SourceObserver {
  bool (*wants)(void* userData, const TextureSourceKey& key) = nullptr;
  void (*decoded)(void* userData, const TextureSourceKey& key, const uint8_t* rgba, uint32_t width,
                  uint32_t height) = nullptr;
  void* userData = nullptr;
  /// Optional, used instead of `decoded` when set: the same, and says whether the texture's mipmap filter is not
  /// "none" (Dolphin writes such a texture's name with "_m"). Added last so older initialisers stay valid.
  void (*decodedInfo)(void* userData, const TextureSourceKey& key, const uint8_t* rgba, uint32_t width,
                      uint32_t height, bool mipmapped) = nullptr;
};
void set_source_observer(SourceObserver observer);

/// (patch 0072) A live source: a picture the program makes from a game texture's bytes and that is drawn in its place,
/// made again whenever those bytes change (e.g. a sharper copy of a picture the game composes while it runs). Keyed by
/// the texture's address in game memory. `make` runs on the thread that resolves textures, without Aurora's locks
/// held; it gets the game texture's bytes (as the GameCube stores them), size and GX format, and fills `out` with the
/// picture to draw: GX_TF_R8_PC (sampled as intensity, like I4 / I8) or GX_TF_RGBA8_PC, of any size (texture
/// coordinates are fractions). Returning false draws the game's own texture. A few pictures are kept per source by the
/// bytes' content hash, so a texture that comes back to an earlier state is not made again. A null `make` removes it.
struct LiveSource {
  bool (*make)(void* userData, const void* data, uint32_t width, uint32_t height, uint32_t gxFormat,
               std::vector<uint8_t>& out, uint32_t& outWidth, uint32_t& outHeight, uint32_t& outFormat) = nullptr;
  void* userData = nullptr;
};
void set_live_source(const void* data, LiveSource source);
void clear_live_sources();

} // namespace aurora::texture

#endif
