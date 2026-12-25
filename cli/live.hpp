#pragma once

namespace nvcr::cli {

// nvcr send and nvcr receive: a live stream over UDP. argv[1] is the command.
int live(int argc, char* argv[]);

}  // namespace nvcr::cli
