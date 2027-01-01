#pragma once

#include "../internal.hpp"

#include "dolphin/gx/GXAurora.h"

#include <cstdint>
#include <unordered_map> // (command_processor.cpp's upload cache)

namespace aurora::gx::fifo {

struct ProcessResult {
  uint32_t bytesProcessed;
  bool drawDone;
  bool displayCopy = false; // (only while a command tap is set: fifo.hpp set_command_tap)
};

// Process GX FIFO commands until the next draw done event or end of buffer
ProcessResult process(const uint8_t* data, uint32_t size) noexcept;
// keepArrays: the vertex arrays uploaded in this frame stay known (they are found by address, size and content).
void clear_draw_cache(bool keepArrays = false) noexcept;
// Command taps (photo modes): whether a display copy was made since the last call (and clears it).
bool take_display_copy_flag() noexcept;
// AuroraSetCalledListTap / AuroraSetCalledListReplay (GXAurora.h): called lists kept with a picture's commands.
void set_called_list_tap(AuroraCalledListTap tap) noexcept;
void set_called_list_replay(const AuroraCalledList* lists, uint32_t count) noexcept;
bool has_command_tap() noexcept; // fifo.cpp
// (patch 0060) A number that changes at every new batch of commands (one top-level process() call; the game's
// memory cannot change while one is decoded), 0 when no batch is being decoded.
uint64_t batch_epoch() noexcept;

} // namespace aurora::gx::fifo
