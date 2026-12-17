// common.hpp — Standard includes and the two helpers every part uses.
//
// Part of PQL; include "pql/pql.hpp", which brings in every part in order.
#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace pql {

inline std::string ToUpper(const std::string &s) {
	std::string o(s);
	for (auto &c : o) {
		c = char(std::toupper((unsigned char)c));
	}
	return o;
}

// Called between units of work (a minibatch, a scoring block); it throws to
// abort. The DuckDB binding uses it for Ctrl-C and max_execution_time.
using CancelCheck = std::function<void()>; // empty means never cancelled

struct StatementHooks {
	CancelCheck checkpoint;
	std::function<void(size_t bytes, const char *what, bool on_disk)> will_allocate;
};

inline const StatementHooks *&CurrentHooks() {
	static thread_local const StatementHooks *hooks = nullptr;
	return hooks;
}

inline void Checkpoint() {
	const StatementHooks *h = CurrentHooks();
	if (h && h->checkpoint) {
		h->checkpoint();
	}
}

inline void WillAllocate(size_t bytes, const char *what, bool on_disk = false) {
	const StatementHooks *h = CurrentHooks();
	if (h && h->will_allocate) {
		h->will_allocate(bytes, what, on_disk);
	}
}

class ScopedHooks {
public:
	explicit ScopedHooks(const StatementHooks &hooks) : saved_(CurrentHooks()) {
		CurrentHooks() = &hooks;
	}
	~ScopedHooks() {
		CurrentHooks() = saved_;
	}
	ScopedHooks(const ScopedHooks &) = delete;
	ScopedHooks &operator=(const ScopedHooks &) = delete;

private:
	const StatementHooks *saved_;
};

} // namespace pql
