#pragma once

// NVIDIA NGX, the driver interface behind DLSS Super Resolution and DLSS Frame Generation.
//
// Everything here is found at run time: the entry points come from the driver's own _nvngx.dll, and the driver loads
// the two feature libraries (nvngx_dlss.dll and nvngx_dlssg.dll) from the folder it is given. This project holds
// neither code nor binaries of NVIDIA's SDK.

#include <cstdint>
#include <filesystem>
#include <string>

struct ID3D12Device;
struct ID3D12GraphicsCommandList;
struct ID3D12Resource;

namespace aurora::webgpu::ngx {
using Result = uint32_t;
constexpr bool succeeded(Result result) noexcept { return (result & 0xFFF00000u) != 0xBAD00000u; }
constexpr Result Success = 1;
constexpr Result Failed = 0xBAD00000u;
// Not on this card or system.
constexpr Result NotSupported = 0xBAD00001u;
// The driver does not know this version of the interface.
constexpr Result OutOfDate = 0xBAD0000Cu;

enum class Feature : int {
  SuperResolution = 1,
  FrameGeneration = 11,
};

enum class Quality : int {
  Performance = 0,
  Balanced = 1,
  Quality = 2,
  UltraPerformance = 3,
  DLAA = 5,
};

struct Parameter;
struct Handle;

// A map of named values. Copies refer to the same map, which Library::free_parameters releases.
class Parameters {
public:
  Parameters() = default;
  explicit Parameters(Parameter* map) noexcept : m_map{map} {}
  explicit operator bool() const noexcept { return m_map != nullptr; }
  [[nodiscard]] Parameter* get() const noexcept { return m_map; }

  void set(const char* name, int value) const noexcept;
  void set(const char* name, uint32_t value) const noexcept;
  void set(const char* name, float value) const noexcept;
  void set(const char* name, unsigned long long value) const noexcept;
  void set(const char* name, ID3D12Resource* value) const noexcept;
  void set(const char* name, const void* value) const noexcept;
  [[nodiscard]] int read(const char* name, int fallback) const noexcept;

private:
  Parameter* m_map = nullptr;
};

struct Availability {
  bool available = false;
  bool needsNewerDriver = false;
  Result initResult = 0;
};

// The driver's entry points for one device. Not thread-safe, as NGX itself is not.
class Library {
public:
  Library() = default;
  Library(const Library&) = delete;
  Library& operator=(const Library&) = delete;
  ~Library();

  // `featureFolder` holds the feature libraries, which NGX looks for only now; it may write its logs to `dataFolder`.
  Result open(ID3D12Device* device, const std::filesystem::path& featureFolder, const std::filesystem::path& dataFolder,
              std::string& error);
  // Every feature and parameter map must have been released, and the GPU must be done with them.
  void close() noexcept;
  // Whether the driver's library is in the process. It stays there, with threads of its own.
  static bool loaded() noexcept;

  [[nodiscard]] const Availability& super_resolution() const noexcept { return m_superResolution; }
  [[nodiscard]] const Availability& frame_generation() const noexcept { return m_frameGeneration; }
  // Pictures the card can generate between two rendered ones.
  [[nodiscard]] uint32_t max_generated_frames() const noexcept { return m_maxGeneratedFrames; }

  Parameters new_parameters() const noexcept;
  void free_parameters(Parameters& parameters) const noexcept;
  Result create(ID3D12GraphicsCommandList* list, Feature feature, const Parameters& parameters,
                Handle*& handle) const noexcept;
  Result evaluate(ID3D12GraphicsCommandList* list, const Handle* handle, const Parameters& parameters) const noexcept;
  void release(Handle*& handle) const noexcept;

private:
  struct EntryPoints;
  ID3D12Device* m_device = nullptr;
  Availability m_superResolution;
  Availability m_frameGeneration;
  uint32_t m_maxGeneratedFrames = 0;
};
} // namespace aurora::webgpu::ngx
