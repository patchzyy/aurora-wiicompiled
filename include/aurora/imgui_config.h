#pragma once

#define IMGUI_DISABLE_DEFAULT_FILE_FUNCTIONS 1
// frozen draw lists can be freed by the renderer while the window starts a new frame.
// imgui's debug allocation hooks update the live context on both threads.
#define IMGUI_DISABLE_DEBUG_TOOLS 1

typedef struct SDL_IOStream SDL_IOStream;
typedef SDL_IOStream* ImFileHandle;
typedef unsigned long long ImU64;

ImFileHandle ImFileOpen(const char* filename, const char* mode);
bool ImFileClose(ImFileHandle file);
ImU64 ImFileGetSize(ImFileHandle file);
ImU64 ImFileRead(void* data, ImU64 size, ImU64 count, ImFileHandle file);
ImU64 ImFileWrite(const void* data, ImU64 size, ImU64 count, ImFileHandle file);
