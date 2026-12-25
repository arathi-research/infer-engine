#pragma once

namespace strata::core { struct SavedConversation; }

namespace replay31 {

// Only the immutable, synchronized Checkpoint::get image admitted by native_split.
// Publication of R on the normal path follows its successful native comparison.
void write_capture(const strata::core::SavedConversation& image);

} // namespace replay31
