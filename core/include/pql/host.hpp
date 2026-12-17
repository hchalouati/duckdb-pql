#pragma once

#include <functional>
#include "pql/pql.hpp"

namespace pql {

struct InputError : std::runtime_error {
	explicit InputError(const std::string &m) : std::runtime_error(m) {
	}
};

namespace host {

struct TableInfo {
	std::string schema;
	std::string name;
	std::vector<std::string> columns;
	std::vector<ColType> types;
	std::vector<std::string> primary_key;
};

struct FkInfo {
	std::string child_table;
	std::vector<std::string> child_columns;
	std::string parent_table;
	std::vector<std::string> parent_columns;
};

enum class KeyedRead : uint8_t { INDEXED, FULL_SCAN, UNSUPPORTED };

struct Catalog {
	virtual ~Catalog() = default;
	virtual std::vector<TableInfo> Tables() = 0;
	virtual std::vector<FkInfo> ForeignKeys() = 0;
	virtual std::vector<std::string> SearchPath() = 0;
	virtual KeyedRead KeyedReadCost(const TableInfo &table, const std::string &column) {
		(void)table;
		(void)column;
		return KeyedRead::INDEXED;
	}
};

struct RowFilter {
	bool by_keys = false;
	size_t column = 0;
	bool text = false;
	std::vector<double> numbers;
	std::vector<std::string> texts;
	std::string sql;
};

struct Reader {
	virtual ~Reader() = default;
	virtual Frame Load(const TableInfo &table, const std::vector<size_t> &keep) = 0;
	// Rows must keep the relative order Load gives them: ties in time are broken by row position.
	virtual Frame LoadWhere(const TableInfo &table, const std::vector<size_t> &keep, const RowFilter &filter) {
		(void)filter;
		return Load(table, keep);
	}
	// Same rows in the same order as Load, handed over in batches so a table need not fit in memory.
	virtual void Scan(const TableInfo &table, const std::vector<size_t> &keep, const std::function<void(Frame &)> &batch) {
		Frame f = Load(table, keep);
		batch(f);
	}
};

struct ModelStore {
	virtual ~ModelStore() = default;
	virtual bool ExistsForTrain(const std::string &name) = 0;
	virtual std::shared_ptr<const Model> Get(const std::string &name) = 0;
	virtual void Put(Model &&model, const TrainReport &report) = 0;
	virtual bool Drop(const std::string &name) = 0;
	virtual std::vector<std::shared_ptr<const Model>> List() = 0;
};

struct Host {
	virtual ~Host() = default;
	virtual Catalog &catalog() = 0;
	virtual Reader &reader() = 0;
	virtual ModelStore &models() = 0;
	virtual void CheckInterrupt() {
	}
	virtual int Threads() {
		return 0;
	}
	virtual void WillAllocate(size_t, const char *, bool) {
	}
	virtual bool ParseTimestamp(const std::string &text, double &unix_micros) = 0;
};

enum class OutType : uint8_t { BOOL, BIGINT, DOUBLE, TIMESTAMP, VARCHAR };

struct OutColumn {
	std::string name;
	OutType type;
};

struct OutValue {
	OutType type = OutType::BIGINT;
	bool null = true;
	int64_t i = 0;
	double d = 0;
	std::string s;

	static OutValue Null(OutType t) {
		OutValue v;
		v.type = t;
		return v;
	}
	static OutValue Bool(bool b) {
		OutValue v;
		v.type = OutType::BOOL;
		v.null = false;
		v.i = b ? 1 : 0;
		return v;
	}
	static OutValue BigInt(int64_t x) {
		OutValue v;
		v.type = OutType::BIGINT;
		v.null = false;
		v.i = x;
		return v;
	}
	static OutValue Double(double x) {
		OutValue v;
		v.type = OutType::DOUBLE;
		v.null = false;
		v.d = x;
		return v;
	}
	static OutValue Timestamp(int64_t unix_micros) {
		OutValue v;
		v.type = OutType::TIMESTAMP;
		v.null = false;
		v.i = unix_micros;
		return v;
	}
	static OutValue Text(std::string x) {
		OutValue v;
		v.type = OutType::VARCHAR;
		v.null = false;
		v.s = std::move(x);
		return v;
	}
};

struct ResultSink {
	virtual ~ResultSink() = default;
	virtual void Begin(const std::vector<OutColumn> &columns) = 0;
	virtual void Row(const std::vector<OutValue> &row) = 0;
	virtual void End() {
	}
};

inline bool FiniteTimestamp(int64_t micros) {
	return micros < INT64_MAX - 1024 && micros > -(INT64_MAX - 1024);
}

} // namespace host
} // namespace pql
