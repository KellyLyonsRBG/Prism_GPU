#include "TMAEncoder.h"

#include <cstdlib>
#include <iostream>
#include <type_traits>

static void require(bool value, const char* message)
{
  if (!value) {
    std::cerr << message << '\n';
    std::exit(1);
  }
}

int main()
{
  using Encoder = TMAEncode::TMAEncoder;

  static_assert(std::is_same_v<decltype(&Encoder::allFramesRetrieved), bool (Encoder::*)() const>);
  static_assert(std::is_same_v<decltype(&Encoder::restart), bool (Encoder::*)()>);

  TMAEncode::Direct_Output_File output("");
  require(!output, "empty direct output file should not be open");

  return 0;
}
