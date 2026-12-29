#include "dlss.hpp"

#include "gpu.hpp"
#include "ngx.hpp"
#include "../internal.hpp"
#include "../io.hpp"

#include <algorithm>
#include <cstddef>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <d3d12.h>
#include <wrl/client.h>

namespace aurora::webgpu::dlss {
using Microsoft::WRL::ComPtr;

namespace {
constexpr Module Log{"aurora::dlss"};
constexpr uint32_t NvidiaVendorId = 0x10DE;
constexpr auto TextureCount = static_cast<size_t>(Texture::Count);
constexpr const wchar_t* SuperResolutionLibrary = L"nvngx_dlss.dll";
constexpr const wchar_t* FrameGenerationLibrary = L"nvngx_dlssg.dll";

// Creation flags of Super Resolution. Colors are display values (no HDR), motion has the render size.
constexpr int MotionAtRenderSize = 1 << 1;
constexpr int DepthInverted = 1 << 3;

struct SharedTexture {
  ComPtr<ID3D12Resource> resource;
  wgpu::SharedTextureMemory memory;
  wgpu::Texture texture;
  wgpu::TextureView view;
};

// Dawn's device and queue. Its exported functions are C++ built by Microsoft's compiler: they return a ComPtr through a
// hidden first argument, which a compiler with another C++ ABI has to pass itself.
template <typename Interface>
ComPtr<Interface> dawn_interface(const char* exportedName) {
  using Getter = void* (*)(Interface * *result, WGPUDevice device);
  ComPtr<Interface> result;
  const HMODULE dawn = GetModuleHandleW(L"webgpu_dawn.dll");
  const auto getter =
      dawn != nullptr ? reinterpret_cast<Getter>(reinterpret_cast<void*>(GetProcAddress(dawn, exportedName))) : nullptr;
  if (getter != nullptr) {
    getter(result.ReleaseAndGetAddressOf(), g_device.Get());
  }
  return result;
}
constexpr const char* GetDeviceExport =
    "?GetD3D12Device@d3d12@native@dawn@@YA?AV?$ComPtr@UID3D12Device@@@WRL@Microsoft@@PEAUWGPUDeviceImpl@@@Z";
constexpr const char* GetQueueExport =
    "?GetD3D12CommandQueue@d3d12@native@dawn@@YA?AV?$ComPtr@UID3D12CommandQueue@@@WRL@Microsoft@@PEAUWGPUDeviceImpl@@@"
    "Z";

// Command lists for the evaluations, reused once the GPU has finished with them.
class CommandLists {
public:
  bool open(ID3D12Device* device, ID3D12CommandQueue* queue) {
    m_device = device;
    m_queue = queue;
    m_event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    return m_event != nullptr &&
           SUCCEEDED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(m_fence.ReleaseAndGetAddressOf())));
  }

  ~CommandLists() {
    if (m_event != nullptr) {
      CloseHandle(m_event);
    }
  }

  ID3D12GraphicsCommandList* begin() {
    auto& slot = m_slots[m_next];
    if (!slot.allocator) {
      if (FAILED(m_device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&slot.allocator))) ||
          FAILED(m_device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, slot.allocator.Get(), nullptr,
                                             IID_PPV_ARGS(&slot.list)))) {
        slot = {};
        return nullptr;
      }
      return slot.list.Get();
    }
    if (!wait(slot.lastUse, INFINITE) || FAILED(slot.allocator->Reset()) ||
        FAILED(slot.list->Reset(slot.allocator.Get(), nullptr))) {
      return nullptr;
    }
    return slot.list.Get();
  }

  // Drops what was recorded since begin().
  void abandon() {
    auto& slot = m_slots[m_next];
    if (FAILED(slot.list->Close())) {
      slot = {};
    }
  }

  bool submit() {
    auto& slot = m_slots[m_next];
    if (FAILED(slot.list->Close())) {
      // The list cannot be used again.
      slot = {};
      return false;
    }
    ID3D12CommandList* const lists[]{slot.list.Get()};
    m_queue->ExecuteCommandLists(1, lists);
    slot.lastUse = ++m_lastValue;
    m_next = (m_next + 1) % m_slots.size();
    return SUCCEEDED(m_queue->Signal(m_fence.Get(), m_lastValue));
  }

  // What was submitted last, to ask later whether the GPU has finished it.
  [[nodiscard]] uint64_t last_submission() const noexcept { return m_lastValue; }
  [[nodiscard]] bool finished(uint64_t submission) const noexcept { return m_fence->GetCompletedValue() >= submission; }

  // Waits until the GPU has finished everything submitted to the queue so far, Dawn's work included.
  bool wait_idle(DWORD milliseconds) {
    return SUCCEEDED(m_queue->Signal(m_fence.Get(), ++m_lastValue)) && wait(m_lastValue, milliseconds);
  }

private:
  struct Slot {
    ComPtr<ID3D12CommandAllocator> allocator;
    ComPtr<ID3D12GraphicsCommandList> list;
    uint64_t lastUse = 0;
  };

  bool wait(uint64_t value, DWORD milliseconds) {
    if (m_fence->GetCompletedValue() >= value) {
      return true;
    }
    return SUCCEEDED(m_fence->SetEventOnCompletion(value, m_event)) &&
           WaitForSingleObject(m_event, milliseconds) == WAIT_OBJECT_0;
  }

  ID3D12Device* m_device = nullptr;
  ID3D12CommandQueue* m_queue = nullptr;
  ComPtr<ID3D12Fence> m_fence;
  HANDLE m_event = nullptr;
  uint64_t m_lastValue = 0;
  // More than the evaluations of all frames the GPU can have in flight.
  std::array<Slot, 24> m_slots;
  size_t m_next = 0;
};

// An instance of Frame Generation. It remembers what it saw, so every view needs its own.
struct Generator {
  ngx::Parameters parameters;
  ngx::Handle* handle = nullptr;
  Rect picture;
  Rect guides;
  // The last rendered picture it was given.
  std::optional<uint64_t> lastFrame;
};

struct Context {
  ComPtr<ID3D12Device> device;
  ComPtr<ID3D12CommandQueue> queue;
  CommandLists commands;
  ngx::Library library;
  // The feature libraries that were there when NGX started. It does not look for others later.
  bool foundSuperResolution = false;
  bool foundFrameGeneration = false;
  ngx::Parameters superResolutionParameters;
  ngx::Handle* superResolution = nullptr;
  // The first one is for the whole picture and stays, as games go back and forth between it and split screen.
  std::vector<Generator> generators;
  uint64_t lastGeneration = 0;
  std::array<SharedTexture, TextureCount> textures;
};

// Guards everything below: the render worker evaluates, the frame producer configures, the main thread ends the game.
std::mutex s_mutex;
std::unique_ptr<Context> s_context;
Setup s_active;
uint32_t s_maxGeneratedFrames = 0;
bool s_closed = false;

std::filesystem::path program_folder() {
  std::wstring path(MAX_PATH, L'\0');
  while (true) {
    const DWORD length = GetModuleFileNameW(nullptr, path.data(), static_cast<DWORD>(path.size()));
    if (length == 0) {
      return {};
    }
    if (length < path.size()) {
      path.resize(length);
      return std::filesystem::path{path}.parent_path();
    }
    path.resize(path.size() * 2);
  }
}

bool is_file(const std::filesystem::path& file) {
  std::error_code error;
  return std::filesystem::is_regular_file(file, error);
}

// The configured folder, or the program's own if none of the libraries is there.
std::filesystem::path library_folder() {
  if (g_config.dlssPath != nullptr) {
    auto folder = io::fs_path_from_string(g_config.dlssPath);
    if (is_file(folder / SuperResolutionLibrary) || is_file(folder / FrameGenerationLibrary)) {
      return folder;
    }
  }
  return program_folder();
}

bool exists(const wchar_t* library) { return is_file(library_folder() / library); }

SharedTexture& shared(Texture texture) { return s_context->textures[static_cast<size_t>(texture)]; }
ID3D12Resource* resource(Texture texture) { return shared(texture).resource.Get(); }

struct TextureKind {
  const char* label;
  DXGI_FORMAT dxgiFormat;
  wgpu::TextureFormat format;
  // Written by NGX and read by Dawn, or the other way around.
  bool output;
};
constexpr std::array<TextureKind, TextureCount> TextureKinds{{
    {"DLSS scene color", DXGI_FORMAT_R8G8B8A8_UNORM, wgpu::TextureFormat::RGBA8Unorm, false},
    {"DLSS depth", DXGI_FORMAT_R32_FLOAT, wgpu::TextureFormat::R32Float, false},
    {"DLSS motion", DXGI_FORMAT_R16G16_FLOAT, wgpu::TextureFormat::RG16Float, false},
    {"DLSS upscaled scene", DXGI_FORMAT_R8G8B8A8_UNORM, wgpu::TextureFormat::RGBA8Unorm, true},
    {"DLSS picture", DXGI_FORMAT_R8G8B8A8_UNORM, wgpu::TextureFormat::RGBA8Unorm, false},
    {"DLSS generated picture", DXGI_FORMAT_R8G8B8A8_UNORM, wgpu::TextureFormat::RGBA8Unorm, true},
}};

// Dawn's descriptor for importing a resource (D3D12Backend.h), whose C++ version other compilers cannot use.
struct ResourceDescriptor {
  WGPUChainedStruct chain;
  ID3D12Resource* resource;
};
static_assert(offsetof(ResourceDescriptor, resource) == 16);

bool import_texture(Texture which, Size size);

bool create_texture(Texture which, Size size) {
  push_error_scopes();
  const bool created = import_texture(which, size);
  const bool good = pop_error_scopes("Sharing a texture") && created;
  if (!good) {
    shared(which) = {};
  }
  return good;
}

bool import_texture(Texture which, Size size) {
  const auto& kind = TextureKinds[static_cast<size_t>(which)];
  auto& out = shared(which);
  out = {};
  const D3D12_HEAP_PROPERTIES heap{.Type = D3D12_HEAP_TYPE_DEFAULT};
  const D3D12_RESOURCE_DESC desc{
      .Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D,
      .Width = size.width,
      .Height = size.height,
      .DepthOrArraySize = 1,
      .MipLevels = 1,
      .Format = kind.dxgiFormat,
      .SampleDesc = {.Count = 1},
      // Dawn imports only textures of this kind: they return to the common state after every submission.
      .Flags = D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS | D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET |
               (kind.output ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE),
  };
  if (FAILED(s_context->device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON,
                                                        nullptr, IID_PPV_ARGS(out.resource.GetAddressOf())))) {
    return false;
  }
  const ResourceDescriptor resourceDescriptor{
      .chain = {.next = nullptr, .sType = WGPUSType_SharedTextureMemoryD3D12ResourceDescriptor},
      .resource = out.resource.Get(),
  };
  wgpu::SharedTextureMemoryDescriptor memoryDescriptor{};
  memoryDescriptor.nextInChain = reinterpret_cast<const wgpu::ChainedStruct*>(&resourceDescriptor.chain);
  memoryDescriptor.label = kind.label;
  out.memory = g_device.ImportSharedTextureMemory(&memoryDescriptor);
  if (!out.memory) {
    return false;
  }
  const wgpu::TextureDescriptor textureDescriptor{
      .label = kind.label,
      .usage = wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::RenderAttachment,
      .dimension = wgpu::TextureDimension::e2D,
      .size = {size.width, size.height, 1},
      .format = kind.format,
      .mipLevelCount = 1,
      .sampleCount = 1,
  };
  out.texture = out.memory.CreateTexture(&textureDescriptor);
  out.view = out.texture ? out.texture.CreateView() : wgpu::TextureView{};
  return static_cast<bool>(out.view);
}

constexpr std::array SuperResolutionInputs{Texture::SceneColor, Texture::Depth, Texture::Motion};
constexpr std::array FrameGenerationInputs{Texture::Picture, Texture::Depth, Texture::Motion};

// NGX wants its textures in certain states and leaves them there; Dawn takes them for common again.
void transition(ID3D12GraphicsCommandList* list, std::span<const Texture> inputs, Texture output, bool toUse) {
  std::array<D3D12_RESOURCE_BARRIER, TextureCount> barriers{};
  uint32_t count = 0;
  const auto add = [&](Texture texture, D3D12_RESOURCE_STATES state) {
    auto& barrier = barriers[count++];
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier.Transition.pResource = resource(texture);
    barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    barrier.Transition.StateBefore = toUse ? D3D12_RESOURCE_STATE_COMMON : state;
    barrier.Transition.StateAfter = toUse ? state : D3D12_RESOURCE_STATE_COMMON;
  };
  for (const auto texture : inputs) {
    add(texture, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  }
  add(output, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  list->ResourceBarrier(count, barriers.data());
}

ngx::Quality quality(Mode mode) noexcept {
  switch (mode) {
  case Mode::Quality:
    return ngx::Quality::Quality;
  case Mode::Balanced:
    return ngx::Quality::Balanced;
  case Mode::Performance:
    return ngx::Quality::Performance;
  case Mode::UltraPerformance:
    return ngx::Quality::UltraPerformance;
  case Mode::Off:
  case Mode::DLAA:
    break;
  }
  return ngx::Quality::DLAA;
}

// Keeps the first `count`. The GPU must be done with the others.
void release_generators(size_t count) noexcept {
  auto& generators = s_context->generators;
  while (generators.size() > count) {
    s_context->library.release(generators.back().handle);
    s_context->library.free_parameters(generators.back().parameters);
    generators.pop_back();
  }
}

void release_features() noexcept {
  if (!s_context) {
    return;
  }
  auto& context = *s_context;
  context.library.release(context.superResolution);
  // The maps still name the textures, and NGX holds no reference to those.
  context.library.free_parameters(context.superResolutionParameters);
  release_generators(0);
  context.textures = {};
  s_active = {};
}

// Windows' setting "Hardware-accelerated GPU scheduling". The query is in no header of the Windows SDK's usual part.
bool gpu_scheduling_enabled(ID3D12Device* device) {
  struct OpenAdapter {
    LUID luid;
    UINT adapter;
  } open{.luid = device->GetAdapterLuid()};
  struct QueryAdapter {
    UINT adapter;
    UINT type;
    void* data;
    UINT size;
  };
  using Call = LONG(WINAPI*)(void*);
  const HMODULE gdi = LoadLibraryW(L"gdi32.dll");
  const auto entry = [&](const char* name) {
    return gdi != nullptr ? reinterpret_cast<Call>(reinterpret_cast<void*>(GetProcAddress(gdi, name))) : nullptr;
  };
  const auto openAdapter = entry("D3DKMTOpenAdapterFromLuid");
  const auto queryAdapter = entry("D3DKMTQueryAdapterInfo");
  const auto closeAdapter = entry("D3DKMTCloseAdapter");
  if (openAdapter == nullptr || queryAdapter == nullptr || closeAdapter == nullptr || openAdapter(&open) != 0) {
    return true;
  }
  constexpr UINT Wddm27Capabilities = 70;
  constexpr UINT SchedulingEnabled = 1u << 1;
  UINT capabilities = 0;
  QueryAdapter query{
      .adapter = open.adapter, .type = Wddm27Capabilities, .data = &capabilities, .size = sizeof(capabilities)};
  const bool known = queryAdapter(&query) == 0;
  closeAdapter(&open.adapter);
  return !known || (capabilities & SchedulingEnabled) != 0;
}

Problem open_context(std::string& detail) {
  if (s_context) {
    return Problem::None;
  }
  auto context = std::make_unique<Context>();
  context->device = dawn_interface<ID3D12Device>(GetDeviceExport);
  context->queue = dawn_interface<ID3D12CommandQueue>(GetQueueExport);
  if (!context->device || !context->queue || !context->commands.open(context->device.Get(), context->queue.Get())) {
    detail = "the renderer's Direct3D 12 device is not available";
    return Problem::Failed;
  }
  const auto dataFolder = io::fs_path_from_string(g_config.cachePath) / "ngx";
  std::error_code error;
  std::filesystem::create_directories(dataFolder, error);
  context->foundSuperResolution = exists(SuperResolutionLibrary);
  context->foundFrameGeneration = exists(FrameGenerationLibrary);
  if (const auto result = context->library.open(context->device.Get(), library_folder(), dataFolder, detail);
      !ngx::succeeded(result)) {
    return result == ngx::NotSupported ? Problem::NotSupported
           : result == ngx::OutOfDate  ? Problem::DriverTooOld
                                       : Problem::Failed;
  }
  s_maxGeneratedFrames = context->library.max_generated_frames();
  Log.info("NGX started: Super Resolution {}, Frame Generation {} (up to {} pictures between two), GPU scheduling {}",
           context->library.super_resolution().available, context->library.frame_generation().available,
           s_maxGeneratedFrames, gpu_scheduling_enabled(context->device.Get()) ? "on" : "off");
  s_context = std::move(context);
  return Problem::None;
}

// Frame Generation starts with the RTX 40. On a card before it Windows' setting would not help.
bool is_too_old_for_frame_generation() {
  constexpr std::array<std::string_view, 7> before{"fermi", "kepler", "maxwell", "pascal", "volta", "turing", "ampere"};
  return std::ranges::find(before, std::string_view{g_adapterInfo.architecture}) != before.end();
}

Problem availability_problem(const ngx::Availability& availability, std::string& detail, const char* name) {
  if (availability.available) {
    return Problem::None;
  }
  detail = fmt::format("{} is not available ({:#010x})", name, availability.initResult);
  return availability.needsNewerDriver ? Problem::DriverTooOld : Problem::NotSupported;
}

// Runs one feature creation and waits for it, so that a failure shows before anything is drawn for the feature.
bool create_feature(ngx::Feature feature, const ngx::Parameters& parameters, ngx::Handle*& handle, std::string& detail,
                    const char* name) {
  auto& context = *s_context;
  auto* list = context.commands.begin();
  if (list == nullptr) {
    detail = "no command list";
    return false;
  }
  const ngx::Result result = context.library.create(list, feature, parameters, handle);
  const bool submitted = context.commands.submit() && context.commands.wait_idle(INFINITE);
  if (!ngx::succeeded(result) || !submitted || handle == nullptr) {
    detail = fmt::format("{} could not be created ({:#010x})", name, result);
    context.library.release(handle);
    return false;
  }
  return true;
}

// Log which copy of a feature library the driver took: it may prefer one of its own.
void log_library(const wchar_t* library) {
  std::array<wchar_t, 1024> path{};
  if (const HMODULE module = GetModuleHandleW(library);
      module != nullptr && GetModuleFileNameW(module, path.data(), static_cast<DWORD>(path.size())) != 0) {
    Log.info("Using {}", io::fs_path_to_string(path.data()));
  }
}

bool create_super_resolution(const Setup& setup, std::string& detail) {
  auto& parameters = s_context->superResolutionParameters;
  parameters = s_context->library.new_parameters();
  if (!parameters) {
    detail = "NGX gave no parameter map";
    return false;
  }
  parameters.set("FreeMemOnReleaseFeature", 1);
  parameters.set("CreationNodeMask", 1u);
  parameters.set("VisibilityNodeMask", 1u);
  parameters.set("Width", setup.render.width);
  parameters.set("Height", setup.render.height);
  parameters.set("OutWidth", setup.output.width);
  parameters.set("OutHeight", setup.output.height);
  parameters.set("PerfQualityValue", static_cast<int>(quality(setup.mode)));
  parameters.set("DLSS.Feature.Create.Flags", MotionAtRenderSize | DepthInverted);
  parameters.set("DLSS.Enable.Output.Subrects", 0);
  // DLSS uses its newer network ("preset M") only where few pixels are rendered. In these modes too it comes clearly
  // closer to a supersampled picture (1.5 dB at Quality), at little more cost from the RTX 40 on, which is where Frame
  // Generation starts as well. Older cards take two to three times as long with it and keep the defaults.
  if (s_context->library.frame_generation().available) {
    constexpr uint32_t PresetM = 13;
    for (const char* mode :
         {"DLSS.Hint.Render.Preset.DLAA", "DLSS.Hint.Render.Preset.Quality", "DLSS.Hint.Render.Preset.Balanced"}) {
      parameters.set(mode, PresetM);
    }
  }
  if (!create_texture(Texture::SceneColor, setup.render) || !create_texture(Texture::Upscaled, setup.output)) {
    detail = "no memory for the pictures";
    return false;
  }
  return create_feature(ngx::Feature::SuperResolution, parameters, s_context->superResolution, detail,
                        "DLSS Super Resolution");
}

bool add_generator(const Rect& picture, const Rect& guides, std::string& detail) {
  auto& generator = s_context->generators.emplace_back(Generator{.picture = picture, .guides = guides});
  auto& parameters = generator.parameters;
  parameters = s_context->library.new_parameters();
  if (!parameters) {
    detail = "NGX gave no parameter map";
    release_generators(s_context->generators.size() - 1);
    return false;
  }
  parameters.set("FreeMemOnReleaseFeature", 1);
  parameters.set("CreationNodeMask", 1u);
  parameters.set("VisibilityNodeMask", 1u);
  parameters.set("DLSSG.Width", picture.width);
  parameters.set("DLSSG.Height", picture.height);
  parameters.set("DLSSG.BackbufferFormat", static_cast<uint32_t>(DXGI_FORMAT_R8G8B8A8_UNORM));
  parameters.set("DLSSG.InternalWidth", guides.width);
  parameters.set("DLSSG.InternalHeight", guides.height);
  parameters.set("DLSSG.DynamicResolution", 0u);
  if (!create_feature(ngx::Feature::FrameGeneration, parameters, generator.handle, detail, "DLSS Frame Generation")) {
    release_generators(s_context->generators.size() - 1);
    return false;
  }
  return true;
}

bool create_frame_generation(const Setup& setup, std::string& detail) {
  if (!create_texture(Texture::Picture, setup.picture) || !create_texture(Texture::Generated, setup.picture)) {
    detail = "no memory for the pictures";
    return false;
  }
  return add_generator({.width = setup.picture.width, .height = setup.picture.height},
                       {.width = setup.guides.width, .height = setup.guides.height}, detail);
}

Generator* find_generator(const View& view) noexcept {
  const auto it = std::ranges::find_if(s_context->generators, [&](const Generator& generator) {
    return generator.picture == view.picture && generator.guides == view.guides;
  });
  return it != s_context->generators.end() ? &*it : nullptr;
}

// Makes sure that every view has its instance.
bool prepare_generators(std::span<const View> views) {
  if (std::ranges::all_of(views, [](const View& view) { return find_generator(view) != nullptr; })) {
    return true;
  }
  // Another split of the picture than before.
  s_context->commands.wait_idle(INFINITE);
  release_generators(1);
  for (const auto& view : views) {
    std::string detail;
    if (find_generator(view) == nullptr && !add_generator(view.picture, view.guides, detail)) {
      Log.warn("{}", detail);
      return false;
    }
  }
  Log.info("DLSS Frame Generation: {} views", views.size());
  return true;
}

void drop(std::initializer_list<Texture> textures) {
  for (const auto texture : textures) {
    shared(texture) = {};
  }
}
} // namespace

bool possible() noexcept {
  return g_backendType == wgpu::BackendType::D3D12 && g_adapterInfo.vendorID == NvidiaVendorId;
}

bool installed(wgpu::BackendType backend, uint32_t vendorId) {
  return backend == wgpu::BackendType::D3D12 && vendorId == NvidiaVendorId &&
         (exists(SuperResolutionLibrary) || exists(FrameGenerationLibrary));
}

namespace {
bool usable(bool wanted, Problem problem) noexcept { return wanted && problem == Problem::None; }

Outcome check_locked(bool superResolution, bool frameGeneration) {
  Outcome outcome;
  const auto fail = [&](Problem problem) {
    outcome.superResolution = superResolution ? problem : Problem::None;
    outcome.frameGeneration = frameGeneration ? problem : Problem::None;
    return outcome;
  };
  if (!possible()) {
    return fail(Problem::NotSupported);
  }
  if (superResolution && !exists(SuperResolutionLibrary)) {
    outcome.superResolution = Problem::LibraryMissing;
  }
  if (frameGeneration && !exists(FrameGenerationLibrary)) {
    outcome.frameGeneration = Problem::LibraryMissing;
  }
  if (!usable(superResolution, outcome.superResolution) && !usable(frameGeneration, outcome.frameGeneration)) {
    return outcome;
  }
  constexpr const char* AddedLate = "NVIDIA's libraries were added after the start; restart the game to use them";
  if (!g_device.HasFeature(wgpu::FeatureName::SharedTextureMemoryD3D12Resource)) {
    outcome.detail = AddedLate;
    return fail(Problem::Failed);
  }
  if (const auto problem = open_context(outcome.detail); problem != Problem::None) {
    return fail(problem);
  }
  const auto& library = s_context->library;
  if (usable(superResolution, outcome.superResolution)) {
    if (s_context->foundSuperResolution) {
      const auto& availability = library.super_resolution();
      outcome.superResolution = availability_problem(availability, outcome.detail, "DLSS Super Resolution");
      if (outcome.superResolution == Problem::NotSupported && availability.initResult != ngx::NotSupported) {
        // NGX has started, so it is not the card: the file cannot be used.
        outcome.superResolution = Problem::Failed;
      }
    } else {
      outcome.superResolution = Problem::Failed;
      outcome.detail = AddedLate;
    }
  }
  if (usable(frameGeneration, outcome.frameGeneration)) {
    if (s_context->foundFrameGeneration) {
      outcome.frameGeneration =
          availability_problem(library.frame_generation(), outcome.detail, "DLSS Frame Generation");
      if (outcome.frameGeneration == Problem::NotSupported && !is_too_old_for_frame_generation() &&
          !gpu_scheduling_enabled(s_context->device.Get())) {
        outcome.frameGeneration = Problem::GpuSchedulingOff;
      }
    } else {
      outcome.frameGeneration = Problem::Failed;
      outcome.detail = AddedLate;
    }
  }
  return outcome;
}
} // namespace

Outcome check(bool superResolution, bool frameGeneration) {
  std::lock_guard lock{s_mutex};
  return s_closed ? Outcome{} : check_locked(superResolution, frameGeneration);
}

Outcome configure(const Setup& setup) {
  std::lock_guard lock{s_mutex};
  if (s_closed || setup == s_active) {
    return {};
  }
  if (s_context) {
    // The GPU may still read what is about to go.
    s_context->commands.wait_idle(INFINITE);
    release_features();
  }
  if (!setup.any()) {
    return {};
  }
  const bool wantsSuperResolution = setup.mode != Mode::Off;
  const bool wantsFrameGeneration = setup.generatedFrames != 0;
  Outcome outcome = check_locked(wantsSuperResolution, wantsFrameGeneration);

  Setup ready{.guides = setup.guides};
  if (usable(wantsSuperResolution, outcome.superResolution) || usable(wantsFrameGeneration, outcome.frameGeneration)) {
    if (!create_texture(Texture::Depth, setup.guides) || !create_texture(Texture::Motion, setup.guides)) {
      outcome.detail = "no memory for the depth and motion textures";
      release_features();
      outcome.superResolution = wantsSuperResolution ? Problem::Failed : Problem::None;
      outcome.frameGeneration = wantsFrameGeneration ? Problem::Failed : Problem::None;
      return outcome;
    }
  }
  if (usable(wantsSuperResolution, outcome.superResolution)) {
    if (create_super_resolution(setup, outcome.detail)) {
      ready.mode = setup.mode;
      ready.render = setup.render;
      ready.output = setup.output;
    } else {
      outcome.superResolution = Problem::Failed;
      drop({Texture::SceneColor, Texture::Upscaled});
    }
  }
  if (usable(wantsFrameGeneration, outcome.frameGeneration)) {
    if (create_frame_generation(setup, outcome.detail)) {
      ready.generatedFrames = std::min(setup.generatedFrames, s_maxGeneratedFrames);
      ready.picture = setup.picture;
    } else {
      outcome.frameGeneration = Problem::Failed;
      drop({Texture::Picture, Texture::Generated});
    }
  }
  if (!ready.any()) {
    release_features();
    return outcome;
  }
  s_active = ready;
  if (ready.mode != Mode::Off) {
    Log.info("DLSS Super Resolution: {}x{} -> {}x{}", ready.render.width, ready.render.height, ready.output.width,
             ready.output.height);
    log_library(SuperResolutionLibrary);
  }
  if (ready.generatedFrames != 0) {
    Log.info("DLSS Frame Generation: {} between two at {}x{}, depth and motion {}x{}", ready.generatedFrames,
             ready.picture.width, ready.picture.height, ready.guides.width, ready.guides.height);
    log_library(FrameGenerationLibrary);
  }
  return outcome;
}

const Setup& active() noexcept { return s_active; }

uint32_t max_generated_frames() noexcept { return s_maxGeneratedFrames; }

const wgpu::TextureView& view(Texture texture) noexcept {
  static const wgpu::TextureView none;
  return s_context ? shared(texture).view : none;
}

void begin_access(uint32_t textures) {
  for (size_t i = 0; i < TextureCount; ++i) {
    if ((textures & (1u << i)) == 0 || !s_context || !s_context->textures[i].texture) {
      continue;
    }
    // No fences: all users share one queue, which runs them in the order they were submitted.
    const wgpu::SharedTextureMemoryBeginAccessDescriptor descriptor{
        .concurrentRead = false,
        .initialized = true,
        .fenceCount = 0,
    };
    auto& texture = s_context->textures[i];
    if (!texture.memory.BeginAccess(texture.texture, &descriptor)) {
      Log.warn("BeginAccess failed for the {}", TextureKinds[i].label);
    }
  }
}

void end_access(uint32_t textures) {
  for (size_t i = 0; i < TextureCount; ++i) {
    if ((textures & (1u << i)) == 0 || !s_context || !s_context->textures[i].texture) {
      continue;
    }
    wgpu::SharedTextureMemoryEndAccessState state{};
    auto& texture = s_context->textures[i];
    if (!texture.memory.EndAccess(texture.texture, &state)) {
      Log.warn("EndAccess failed for the {}", TextureKinds[i].label);
    }
  }
}

namespace {
bool finish_evaluation(ngx::Result result, const char* name) {
  auto& commands = s_context->commands;
  bool good = ngx::succeeded(result);
  if (good) {
    good = commands.submit();
  } else {
    commands.abandon();
  }
  if (!good) {
    Log.warn("{} failed ({:#010x})", name, result);
  }
  return good;
}
} // namespace

bool upscale(const SceneInfo& info) {
  std::lock_guard lock{s_mutex};
  if (s_closed || !s_context || s_context->superResolution == nullptr) {
    return false;
  }
  auto& context = *s_context;
  auto* list = context.commands.begin();
  if (list == nullptr) {
    return false;
  }
  transition(list, SuperResolutionInputs, Texture::Upscaled, true);
  const auto& parameters = context.superResolutionParameters;
  parameters.set("Color", resource(Texture::SceneColor));
  parameters.set("Depth", resource(Texture::Depth));
  parameters.set("MotionVectors", resource(Texture::Motion));
  parameters.set("Output", resource(Texture::Upscaled));
  parameters.set("Jitter.Offset.X", info.jitterX);
  parameters.set("Jitter.Offset.Y", info.jitterY);
  parameters.set("MV.Scale.X", 1.f);
  parameters.set("MV.Scale.Y", 1.f);
  parameters.set("Reset", info.reset ? 1 : 0);
  parameters.set("DLSS.Render.Subrect.Dimensions.Width", s_active.render.width);
  parameters.set("DLSS.Render.Subrect.Dimensions.Height", s_active.render.height);
  parameters.set("DLSS.Pre.Exposure", 1.f);
  parameters.set("DLSS.Exposure.Scale", 1.f);
  const ngx::Result result = context.library.evaluate(list, context.superResolution, parameters);
  transition(list, SuperResolutionInputs, Texture::Upscaled, false);
  return finish_evaluation(result, "DLSS Super Resolution");
}

namespace {
ngx::Result generate_view(ID3D12GraphicsCommandList* list, uint32_t index, uint32_t count, const View& view,
                          bool onlyInside, bool reset, uint64_t frame) {
  constexpr std::array<float, 16> Identity{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
  const auto& camera = view.camera;
  auto& generator = *find_generator(view);
  const auto& parameters = generator.parameters;
  if (index == 1) {
    // The series before this one went to other instances, or to none.
    const bool gap = !generator.lastFrame || *generator.lastFrame + 1 != frame;
    parameters.set("DLSSG.Reset", reset || view.reset || gap ? 1u : 0u);
    generator.lastFrame = frame;
  } else {
    parameters.set("DLSSG.Reset", 0u);
  }
  const auto set_area = [&](const char* x, const char* y, const char* width, const char* height, const Rect& area) {
    parameters.set(x, area.x);
    parameters.set(y, area.y);
    parameters.set(width, area.width);
    parameters.set(height, area.height);
  };
  set_area("DLSSG.InputBackbufferSubrectBaseX", "DLSSG.InputBackbufferSubrectBaseY",
           "DLSSG.InputBackbufferSubrectWidth", "DLSSG.InputBackbufferSubrectHeight", view.picture);
  set_area("DLSSG.OutputInterpolatedSubrectBaseX", "DLSSG.OutputInterpolatedSubrectBaseY",
           "DLSSG.OutputInterpolatedSubrectWidth", "DLSSG.OutputInterpolatedSubrectHeight", view.picture);
  // The one name for both that libraries before version 310.6 know.
  set_area("DLSSG.BackbufferSubrectBaseX", "DLSSG.BackbufferSubrectBaseY", "DLSSG.BackbufferSubrectWidth",
           "DLSSG.BackbufferSubrectHeight", view.picture);
  set_area("DLSSG.DepthSubrectBaseX", "DLSSG.DepthSubrectBaseY", "DLSSG.DepthSubrectWidth", "DLSSG.DepthSubrectHeight",
           view.guides);
  set_area("DLSSG.MVecsSubrectBaseX", "DLSSG.MVecsSubrectBaseY", "DLSSG.MVecsSubrectWidth", "DLSSG.MVecsSubrectHeight",
           view.guides);
  constexpr uint32_t UpdateOnlyInsideExtents = 1u << 0;
  parameters.set("DLSSG.EvalFlags", onlyInside ? UpdateOnlyInsideExtents : 0u);
  parameters.set("DLSSG.Backbuffer", resource(Texture::Picture));
  parameters.set("DLSSG.Depth", resource(Texture::Depth));
  parameters.set("DLSSG.MVecs", resource(Texture::Motion));
  parameters.set("DLSSG.OutputInterpolated", resource(Texture::Generated));
  parameters.set("DLSSG.MultiFrameCount", count);
  parameters.set("DLSSG.MultiFrameIndex", index);
  parameters.set("DLSSG.BackbufferFrameID", static_cast<unsigned long long>(frame));
  parameters.set("DLSSG.CameraViewToClip", static_cast<const void*>(camera.viewToClip.data()));
  parameters.set("DLSSG.ClipToCameraView", static_cast<const void*>(camera.clipToView.data()));
  parameters.set("DLSSG.ClipToLensClip", static_cast<const void*>(Identity.data()));
  parameters.set("DLSSG.ClipToPrevClip", static_cast<const void*>(camera.clipToPreviousClip.data()));
  parameters.set("DLSSG.PrevClipToClip", static_cast<const void*>(camera.previousClipToClip.data()));
  // Motion is free of jitter, so there is none to report.
  parameters.set("DLSSG.JitterOffsetX", 0.f);
  parameters.set("DLSSG.JitterOffsetY", 0.f);
  parameters.set("DLSSG.MvecScaleX", 1.f);
  parameters.set("DLSSG.MvecScaleY", 1.f);
  // Every vector is meant. Left to itself, a vector of zero may count as an unknown one.
  parameters.set("DLSSG.MvecInvalidValue", std::numeric_limits<float>::max());
  // The current camera is the origin: only its movement since the previous picture is known.
  parameters.set("DLSSG.CameraPosX", 0.f);
  parameters.set("DLSSG.CameraPosY", 0.f);
  parameters.set("DLSSG.CameraPosZ", 0.f);
  parameters.set("DLSSG.CameraUpX", 0.f);
  parameters.set("DLSSG.CameraUpY", 1.f);
  parameters.set("DLSSG.CameraUpZ", 0.f);
  parameters.set("DLSSG.CameraRightX", 1.f);
  parameters.set("DLSSG.CameraRightY", 0.f);
  parameters.set("DLSSG.CameraRightZ", 0.f);
  parameters.set("DLSSG.CameraFwdX", 0.f);
  parameters.set("DLSSG.CameraFwdY", 0.f);
  parameters.set("DLSSG.CameraFwdZ", -1.f);
  parameters.set("DLSSG.CameraNear", camera.nearPlane);
  parameters.set("DLSSG.CameraFar", camera.farPlane);
  parameters.set("DLSSG.CameraFOV", camera.fieldOfView);
  parameters.set("DLSSG.CameraAspectRatio", camera.aspectRatio);
  parameters.set("DLSSG.ColorBuffersHDR", 0u);
  parameters.set("DLSSG.DepthInverted", 1u);
  parameters.set("DLSSG.LinearizedDepth_Scale", camera.depthScale);
  parameters.set("DLSSG.CameraMotionIncluded", 1u);
  return s_context->library.evaluate(list, generator.handle, parameters);
}
} // namespace

bool generate(uint32_t index, uint32_t count, std::span<const View> views, bool reset, uint64_t frame) {
  std::lock_guard lock{s_mutex};
  if (s_closed || !s_context || s_context->generators.empty() || views.empty() || views.size() > MaxViews ||
      !prepare_generators(views)) {
    return false;
  }
  auto* list = s_context->commands.begin();
  if (list == nullptr) {
    return false;
  }
  transition(list, FrameGenerationInputs, Texture::Generated, true);
  ngx::Result result{};
  for (size_t i = 0; i < views.size(); ++i) {
    if (i != 0) {
      const D3D12_RESOURCE_BARRIER written{.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV,
                                           .UAV = {.pResource = resource(Texture::Generated)}};
      list->ResourceBarrier(1, &written);
    }
    // The first one also fills in what no view covers.
    result = generate_view(list, index, count, views[i], i != 0, reset, frame);
    if (!ngx::succeeded(result)) {
      break;
    }
  }
  transition(list, FrameGenerationInputs, Texture::Generated, false);
  if (!finish_evaluation(result, "DLSS Frame Generation")) {
    return false;
  }
  s_context->lastGeneration = s_context->commands.last_submission();
  return true;
}

bool generated_all() noexcept {
  std::lock_guard lock{s_mutex};
  return !s_context || s_context->commands.finished(s_context->lastGeneration);
}

void shutdown() noexcept {
  std::lock_guard lock{s_mutex};
  s_closed = true;
  if (!s_context) {
    return;
  }
  auto& context = *s_context;
  // Bounded: a hung GPU must not keep the game from ending.
  if (!context.commands.wait_idle(2000)) {
    Log.warn("The GPU did not finish in time; leaving DLSS as it is");
    static_cast<void>(s_context.release());
    return;
  }
  release_features();
  context.library.close();
  s_context.reset();
}

bool in_process() noexcept { return ngx::Library::loaded(); }
} // namespace aurora::webgpu::dlss
