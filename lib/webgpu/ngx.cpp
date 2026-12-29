#include "ngx.hpp"

#include "../internal.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <string_view>
#include <type_traits>
#include <utility>

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

namespace aurora::webgpu::ngx {
namespace {
constexpr Module Log{"aurora::ngx"};

// Version of the interface below.
constexpr uint32_t ApiVersion = 0x15;
// Names this renderer to the driver; any fixed GUID does.
constexpr const char* ProjectId = "7f0c2f0e-5b7d-4d8c-9c39-3f5a6a1d4be2";
constexpr int CustomEngine = 0;
constexpr const char* EngineVersion = "1.0";
constexpr int LogLevelOn = 1;

struct PathList {
  const wchar_t* const* paths;
  uint32_t count;
};
struct Logging {
  void (*callback)(const char* message, int level, int feature);
  int level;
  bool callbackOnly;
};
struct CommonInfo {
  PathList featurePaths;
  void* internal;
  Logging logging;
};
static_assert(sizeof(CommonInfo) == 40);
} // namespace

// The parameter map is a C++ interface built by Microsoft's compiler, which lays overloads out in the reverse order of
// their declaration. Its table is spelled out, as other compilers order it differently.
struct Parameter {
  struct Table {
    void (*setPointer)(Parameter*, const char*, void*);
    void (*setD3D12)(Parameter*, const char*, ID3D12Resource*);
    void (*setD3D11)(Parameter*, const char*, void*);
    void (*setInt)(Parameter*, const char*, int);
    void (*setUInt)(Parameter*, const char*, uint32_t);
    void (*setDouble)(Parameter*, const char*, double);
    void (*setFloat)(Parameter*, const char*, float);
    void (*setUInt64)(Parameter*, const char*, unsigned long long);
    Result (*getPointer)(const Parameter*, const char*, void**);
    Result (*getD3D12)(const Parameter*, const char*, ID3D12Resource**);
    Result (*getD3D11)(const Parameter*, const char*, void**);
    Result (*getInt)(const Parameter*, const char*, int*);
    Result (*getUInt)(const Parameter*, const char*, uint32_t*);
    Result (*getDouble)(const Parameter*, const char*, double*);
    Result (*getFloat)(const Parameter*, const char*, float*);
    Result (*getUInt64)(const Parameter*, const char*, unsigned long long*);
    void (*reset)(Parameter*);
  };
  const Table* table;
};

void Parameters::set(const char* name, int value) const noexcept { m_map->table->setInt(m_map, name, value); }
void Parameters::set(const char* name, uint32_t value) const noexcept { m_map->table->setUInt(m_map, name, value); }
void Parameters::set(const char* name, float value) const noexcept { m_map->table->setFloat(m_map, name, value); }
void Parameters::set(const char* name, unsigned long long value) const noexcept {
  m_map->table->setUInt64(m_map, name, value);
}
void Parameters::set(const char* name, ID3D12Resource* value) const noexcept {
  m_map->table->setD3D12(m_map, name, value);
}
void Parameters::set(const char* name, const void* value) const noexcept {
  m_map->table->setPointer(m_map, name, const_cast<void*>(value));
}
int Parameters::read(const char* name, int fallback) const noexcept {
  int value = 0;
  return succeeded(m_map->table->getInt(m_map, name, &value)) ? value : fallback;
}

struct Library::EntryPoints {
  Result (*init)(const char* projectId, int engine, const char* engineVersion, const wchar_t* dataPath, ID3D12Device*,
                 uint32_t apiVersion, const CommonInfo*) = nullptr;
  Result (*shutdown)(ID3D12Device*, uint32_t& devicesLeft) = nullptr;
  Result (*allocateParameters)(Parameter**) = nullptr;
  Result (*getCapabilityParameters)(Parameter**) = nullptr;
  Result (*destroyParameters)(Parameter*) = nullptr;
  Result (*createFeature)(ID3D12GraphicsCommandList*, int feature, Parameter*, Handle**) = nullptr;
  Result (*evaluateFeature)(ID3D12GraphicsCommandList*, const Handle*, const Parameter*, void* progress) = nullptr;
  Result (*releaseFeature)(Handle*) = nullptr;

  // The driver's library stays loaded for the life of the process: it keeps threads of its own.
  static EntryPoints& instance() noexcept {
    static EntryPoints entryPoints;
    return entryPoints;
  }

  Result load(std::string& error);
  // Set as soon as the library is in the process, also if it turns out to be of no use.
  bool inProcess = false;
};

namespace {
std::wstring driver_library() {
  // In the order NVIDIA's own loader looks. An entry can be left over from a driver that is gone.
  constexpr std::array places{
      std::pair{L"SYSTEM\\CurrentControlSet\\Services\\nvlddmkm\\Parameters\\NGXCore", L"NGXPath"},
      std::pair{L"SYSTEM\\CurrentControlSet\\Services\\nvlddmkm\\NGXCore", L"NGXPath"},
      std::pair{L"SOFTWARE\\NVIDIA Corporation\\Global\\NGXCore", L"FullPath"},
  };
  for (const auto& [key, value] : places) {
    std::array<wchar_t, MAX_PATH> path{};
    DWORD size = sizeof(path);
    if (RegGetValueW(HKEY_LOCAL_MACHINE, key, value, RRF_RT_REG_SZ, nullptr, path.data(), &size) != ERROR_SUCCESS) {
      continue;
    }
    std::wstring file = std::wstring{path.data()} + L"\\_nvngx.dll";
    if (GetFileAttributesW(file.c_str()) != INVALID_FILE_ATTRIBUTES) {
      return file;
    }
  }
  return {};
}

// Set while messages may be written. NGX logs from threads of its own, also while the program ends.
std::atomic_bool s_logging{false};

void log_message(const char* message, int, int) {
  if (message == nullptr || !s_logging.load(std::memory_order_acquire)) {
    return;
  }
  std::string_view text{message};
  while (!text.empty() && (text.back() == '\n' || text.back() == '\r')) {
    text.remove_suffix(1);
  }
  Log.info("NGX: {}", text);
}

bool logging_requested() noexcept {
  const char* value = std::getenv("AURORA_NGX_LOG");
  return value != nullptr && *value != '\0' && *value != '0';
}
} // namespace

Result Library::EntryPoints::load(std::string& error) {
  if (releaseFeature != nullptr) {
    return Success;
  }
  const auto file = driver_library();
  if (file.empty()) {
    // An old driver, or a card that has no use for it.
    error = "the graphics driver has no NGX";
    return Failed;
  }
  const HMODULE module = LoadLibraryExW(file.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
  if (module == nullptr) {
    error = fmt::format("the driver's _nvngx.dll could not be loaded (error {})", GetLastError());
    return Failed;
  }
  inProcess = true;
  const auto find = [&](auto& function, const char* name) {
    using Function = std::remove_reference_t<decltype(function)>;
    function = reinterpret_cast<Function>(reinterpret_cast<void*>(GetProcAddress(module, name)));
    if (function == nullptr && error.empty()) {
      error = fmt::format("the driver's _nvngx.dll has no {}", name);
    }
  };
  find(init, "NVSDK_NGX_D3D12_Init_ProjectID");
  find(shutdown, "NVSDK_NGX_D3D12_Shutdown1");
  find(allocateParameters, "NVSDK_NGX_D3D12_AllocateParameters");
  find(getCapabilityParameters, "NVSDK_NGX_D3D12_GetCapabilityParameters");
  find(destroyParameters, "NVSDK_NGX_D3D12_DestroyParameters");
  find(createFeature, "NVSDK_NGX_D3D12_CreateFeature");
  find(evaluateFeature, "NVSDK_NGX_D3D12_EvaluateFeature");
  // Last: load() takes it as the sign that everything was found.
  Result (*release)(Handle*) = nullptr;
  find(release, "NVSDK_NGX_D3D12_ReleaseFeature");
  if (!error.empty()) {
    return OutOfDate;
  }
  releaseFeature = release;
  return Success;
}

Library::~Library() { close(); }

bool Library::loaded() noexcept { return EntryPoints::instance().inProcess; }

Result Library::open(ID3D12Device* device, const std::filesystem::path& featureFolder,
                     const std::filesystem::path& dataFolder, std::string& error) {
  close();
  auto& api = EntryPoints::instance();
  if (const Result loaded = api.load(error); !succeeded(loaded)) {
    return loaded;
  }
  const std::wstring features = featureFolder.wstring();
  const std::wstring data = dataFolder.wstring();
  const wchar_t* const paths[]{features.c_str()};
  CommonInfo info{.featurePaths = {.paths = paths, .count = 1}};
  if (logging_requested()) {
    s_logging.store(true, std::memory_order_release);
    info.logging = {.callback = &log_message, .level = LogLevelOn, .callbackOnly = true};
  }
  const Result result = api.init(ProjectId, CustomEngine, EngineVersion, data.c_str(), device, ApiVersion, &info);
  if (!succeeded(result)) {
    error = fmt::format("NGX did not start ({:#010x})", result);
    return result;
  }
  m_device = device;

  Parameter* map = nullptr;
  if (const Result status = api.getCapabilityParameters(&map); !succeeded(status) || map == nullptr) {
    error = fmt::format("NGX did not report the card's capabilities ({:#010x})", status);
    close();
    return Failed;
  }
  Parameters capabilities{map};
  m_superResolution = {
      .available = capabilities.read("SuperSampling.Available", 0) != 0,
      .needsNewerDriver = capabilities.read("SuperSampling.NeedsUpdatedDriver", 0) != 0,
      .initResult = static_cast<Result>(capabilities.read("SuperSampling.FeatureInitResult", 0)),
  };
  m_frameGeneration = {
      .available = capabilities.read("FrameGeneration.Available", 0) != 0,
      .needsNewerDriver = capabilities.read("FrameGeneration.NeedsUpdatedDriver", 0) != 0,
      .initResult = static_cast<Result>(capabilities.read("FrameGeneration.FeatureInitResult", 0)),
  };
  // Cards and drivers without multi frame generation do not know the value.
  m_maxGeneratedFrames = m_frameGeneration.available
                             ? static_cast<uint32_t>(std::max(capabilities.read("DLSSG.MultiFrameCountMax", 1), 1))
                             : 0;
  free_parameters(capabilities);
  return Success;
}

void Library::close() noexcept {
  if (m_device != nullptr) {
    uint32_t devicesLeft = 0;
    EntryPoints::instance().shutdown(m_device, devicesLeft);
  }
  s_logging.store(false, std::memory_order_release);
  m_device = nullptr;
  m_superResolution = {};
  m_frameGeneration = {};
  m_maxGeneratedFrames = 0;
}

Parameters Library::new_parameters() const noexcept {
  Parameter* map = nullptr;
  return succeeded(EntryPoints::instance().allocateParameters(&map)) ? Parameters{map} : Parameters{};
}

void Library::free_parameters(Parameters& parameters) const noexcept {
  if (parameters) {
    EntryPoints::instance().destroyParameters(parameters.get());
    parameters = {};
  }
}

Result Library::create(ID3D12GraphicsCommandList* list, Feature feature, const Parameters& parameters,
                       Handle*& handle) const noexcept {
  return EntryPoints::instance().createFeature(list, static_cast<int>(feature), parameters.get(), &handle);
}

Result Library::evaluate(ID3D12GraphicsCommandList* list, const Handle* handle,
                         const Parameters& parameters) const noexcept {
  return EntryPoints::instance().evaluateFeature(list, handle, parameters.get(), nullptr);
}

void Library::release(Handle*& handle) const noexcept {
  if (handle != nullptr) {
    EntryPoints::instance().releaseFeature(handle);
    handle = nullptr;
  }
}
} // namespace aurora::webgpu::ngx
