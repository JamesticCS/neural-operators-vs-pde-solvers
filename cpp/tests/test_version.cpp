#include <catch2/catch_test_macros.hpp>

#include "common/version.hpp"

TEST_CASE("version string is non-empty") {
  REQUIRE_FALSE(pde::version().empty());
}
