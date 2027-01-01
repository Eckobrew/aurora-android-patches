#pragma once

#include <string>

namespace aurora::gfx::device_watch {
// Empty while the GPU device works; else why it doesn't (lost, removed by the driver...). Safe from any
// thread, also while another thread is blocked inside Dawn.
std::string lost_reason() noexcept;

// For a thread that waits for the worker or the GPU, called now and then while it waits: ends the program with
// a "Device lost" error (FATAL) when the device is gone and Dawn's own device-lost callback (which does the
// same) hasn't, or can't: at once when only the driver knows (Dawn never noticed, e.g. its thread is stuck
// in the driver), after 10 s when Dawn knows (its callback is then reporting it; one report, not two).
class Watch {
public:
  void check(const char* waitingFor, double waitedSeconds);

private:
  double m_lostSince = -1.0;
};
} // namespace aurora::gfx::device_watch
